/**
 * fetch.ts
 *
 * Fetches tokenizer.json from HuggingFace for each model in the MODELS list,
 * converts to CodecTokenizerMap, and writes to maps/<org>/<model>.json.
 *
 * Usage:
 *   node --import tsx/esm scripts/fetch.ts
 *   node --import tsx/esm scripts/fetch.ts mistralai/Mistral-7B-v0.3
 */

import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import { convert } from './convert.ts';

// ── Model list ordered by popularity ────────────────────────────────────────
// Models that share a tokenizer are noted — only one fetch needed.
// Aliases are handled in aliases.json.

const MODELS: Array<{
  hfId: string;          // HuggingFace model ID (org/name)
  mapId: string;         // Canonical Codec map ID
  aliases?: string[];    // Other model IDs that share this exact tokenizer
}> = [
  // ── Llama 3 family — tiktoken BPE, 128,256 tokens ───────────────────────
  {
    hfId: 'meta-llama/Meta-Llama-3.1-8B',
    mapId: 'meta-llama/llama-3',
    aliases: [
      'meta-llama/Meta-Llama-3.1-8B-Instruct',
      'meta-llama/Meta-Llama-3.1-70B',
      'meta-llama/Meta-Llama-3.1-70B-Instruct',
      'meta-llama/Meta-Llama-3.1-405B',
      'meta-llama/Meta-Llama-3.1-405B-Instruct',
      'meta-llama/Meta-Llama-3-8B',
      'meta-llama/Meta-Llama-3-8B-Instruct',
      'meta-llama/Meta-Llama-3-70B',
      'meta-llama/Meta-Llama-3-70B-Instruct',
      'meta-llama/Llama-3.2-1B',
      'meta-llama/Llama-3.2-3B',
      'meta-llama/Llama-3.2-11B-Vision-Instruct',
      'meta-llama/Llama-3.3-70B-Instruct',
    ],
  },

  // ── Qwen 2.5 family — BPE, 151,936 tokens ───────────────────────────────
  // NOTE: despite the mapId, this is a Qwen 2.5 tokenizer, not a real
  // Qwen 2 one. It carries 19 vision/object-ref tokens plain Qwen 2 never
  // had. Do NOT add plain-Qwen-2 model ids (Qwen2-7B, Qwen2-7B-Instruct,
  // Qwen2-72B-Instruct, ...) to this entry's aliases — they diverge from
  // this map (scripts/check-aliases.mjs --all, 2026-09-01) and belong
  // under the qwen/qwen2-original entry below instead. QwQ-32B is also
  // NOT an alias here: its tokenizer.json adds four specials
  // (<think>, </think>, <tool_response>, </tool_response>) this map
  // lacks; it is byte-identical to qwen/qwen3 instead.
  {
    hfId: 'Qwen/Qwen2.5-7B-Instruct',
    mapId: 'qwen/qwen2',
    aliases: [
      'Qwen/Qwen2.5-0.5B',
      'Qwen/Qwen2.5-0.5B-Instruct',
      'Qwen/Qwen2.5-1.5B',
      'Qwen/Qwen2.5-1.5B-Instruct',
      'Qwen/Qwen2.5-3B',
      'Qwen/Qwen2.5-3B-Instruct',
      'Qwen/Qwen2.5-7B',
      'Qwen/Qwen2.5-14B',
      'Qwen/Qwen2.5-14B-Instruct',
      'Qwen/Qwen2.5-32B',
      'Qwen/Qwen2.5-32B-Instruct',
      'Qwen/Qwen2.5-72B',
      'Qwen/Qwen2.5-72B-Instruct',
      'Qwen/Qwen2.5-Coder-7B-Instruct',
      'Qwen/Qwen2.5-Coder-32B-Instruct',
    ],
  },

  // ── Qwen 2 (real) — BPE, 151,646 tokens, no vision specials ─────────────
  {
    hfId: 'Qwen/Qwen2-7B-Instruct',
    mapId: 'qwen/qwen2-original',
    aliases: [
      'Qwen/Qwen2-7B',
      'Qwen/Qwen2-72B-Instruct',
    ],
  },

  // ── Mistral v0.3 / v3 function-calling tokenizer — 32,768 tokens ────────
  // NOTE: Mistral-7B-v0.1 / Instruct-v0.1 / Instruct-v0.2 do NOT belong
  // here. They predate the v3 function-calling vocab ([TOOL_CALLS],
  // [AVAILABLE_TOOLS], ...) and diverge from this map on those 768 tokens
  // (scripts/check-aliases.mjs --all, 2026-09-01). Mixtral-8x22B-Instruct
  // DOES belong here: it shipped with this same v3 tokenizer, byte-
  // identical, despite being a Mixtral release.
  {
    hfId: 'mistralai/Mistral-7B-v0.3',
    mapId: 'mistralai/mistral-v3',
    aliases: [
      'mistralai/Mistral-7B-Instruct-v0.3',
      'mistralai/Mixtral-8x22B-Instruct-v0.1',
    ],
  },

  // ── Mistral Nemo — BPE, 131,072 tokens (tekken tokenizer) ───────────────
  {
    hfId: 'mistralai/Mistral-Nemo-Instruct-2407',
    mapId: 'mistralai/mistral-nemo',
    aliases: [
      'mistralai/Mistral-Nemo-Base-2407',
    ],
  },

  // ── Mixtral / plain Mistral v0.1 — 32,000 tokens, no control tokens ─────
  // Mistral-7B-v0.1 / Instruct-v0.1 / Instruct-v0.2 alias here (not to
  // mistral-v3 above): verified byte-identical to Mixtral-8x7B-v0.1's
  // vocab, merges, and specials (2026-09-01).
  {
    hfId: 'mistralai/Mixtral-8x7B-v0.1',
    mapId: 'mistralai/mixtral',
    aliases: [
      'mistralai/Mixtral-8x7B-Instruct-v0.1',
      'mistralai/Mixtral-8x22B-v0.1',
      'mistralai/Mistral-7B-v0.1',
      'mistralai/Mistral-7B-Instruct-v0.1',
      'mistralai/Mistral-7B-Instruct-v0.2',
    ],
  },

  // ── Gemma 2 — SentencePiece, 256,000 tokens ─────────────────────────────
  {
    hfId: 'google/gemma-2-9b',
    mapId: 'google/gemma-2',
    aliases: [
      'google/gemma-2-2b',
      'google/gemma-2-2b-it',
      'google/gemma-2-9b-it',
      'google/gemma-2-27b',
      'google/gemma-2-27b-it',
    ],
  },

  // ── Gemma 1 — SentencePiece, 256,000 tokens ─────────────────────────────
  {
    hfId: 'google/gemma-7b',
    mapId: 'google/gemma-1',
    aliases: [
      'google/gemma-2b',
      'google/gemma-7b-it',
      'google/gemma-2b-it',
    ],
  },

  // ── Phi-3.5 — tiktoken BPE, 32,064 tokens ───────────────────────────────
  // NOTE: 'microsoft/Phi-3-small-8k-instruct' was removed from aliases.json
  // on 2026-09-01 — its HF repo now 404s and no verifiable ungated mirror
  // was found. Do not re-add it without a working source. Also: this map's
  // special_tokens gained '</s>' by hand that day (HF marks the added_token
  // special:false, so convert()'s promotion filter skips it); if this
  // family is ever re-fetched through this script, re-check that '</s>'
  // is still present in special_tokens afterward.
  {
    hfId: 'microsoft/Phi-3.5-mini-instruct',
    mapId: 'microsoft/phi-3',
    aliases: [
      'microsoft/Phi-3-mini-4k-instruct',
      'microsoft/Phi-3-mini-128k-instruct',
      'microsoft/Phi-3-medium-4k-instruct',
      'microsoft/Phi-3.5-MoE-instruct',
    ],
  },

  // ── Phi-4 — BPE, 100,352 tokens ─────────────────────────────────────────
  // NOTE: phi-4-mini-instruct is NOT an alias here. It is a different
  // model with an entirely different 200,029-token tokenizer and merge
  // list (scripts/check-aliases.mjs --all, 2026-09-01); see the
  // microsoft/phi-4-mini entry below.
  {
    hfId: 'microsoft/phi-4',
    mapId: 'microsoft/phi-4',
  },

  // ── Phi-4-mini — BPE, 200,029 tokens (unrelated tokenizer to Phi-4) ─────
  {
    hfId: 'microsoft/phi-4-mini-instruct',
    mapId: 'microsoft/phi-4-mini',
  },

  // ── DeepSeek-V3 — BPE, 128,815 tokens ───────────────────────────────────
  // NOTE: DeepSeek-R1 / R1-Zero are NOT aliases here. Their tokenizer.json
  // renames two of this map's reserved placeholder ids to <think> /
  // </think>; they resolve to deepseek-ai/deepseek-r1 instead (see
  // maps/deepseek-ai/ALIASES.r1.json). This map's special_tokens gained 12
  // FIM/user/assistant/tool-call entries by hand on 2026-09-01 (same
  // special:false gap as Phi-3's '</s>' above); re-check they survive any
  // future re-fetch through this script.
  {
    hfId: 'deepseek-ai/DeepSeek-V3',
    mapId: 'deepseek-ai/deepseek-v3',
    aliases: [
      'deepseek-ai/DeepSeek-V3-Base',
    ],
  },

  // ── Llama 2 family — SentencePiece BPE, 32,000 tokens ───────────────────
  {
    hfId: 'meta-llama/Llama-2-7b-hf',
    mapId: 'meta-llama/llama-2',
    aliases: [
      'meta-llama/Llama-2-7b-chat-hf',
      'meta-llama/Llama-2-13b-hf',
      'meta-llama/Llama-2-13b-chat-hf',
      'meta-llama/Llama-2-70b-hf',
      'meta-llama/Llama-2-70b-chat-hf',
    ],
  },

  // ── Falcon — BPE, 65,024 tokens ─────────────────────────────────────────
  {
    hfId: 'tiiuae/falcon-7b',
    mapId: 'tiiuae/falcon',
    aliases: [
      'tiiuae/falcon-7b-instruct',
      'tiiuae/falcon-40b',
      'tiiuae/falcon-180B',
    ],
  },

  // ── Codestral / Mistral Codestral ────────────────────────────────────────
  {
    hfId: 'mistralai/Codestral-22B-v0.1',
    mapId: 'mistralai/codestral',
    aliases: [
      'mistralai/Codestral-Mamba-7B-v0.1',
    ],
  },

  // ── SmolLM2 — BPE, 49,152 tokens ────────────────────────────────────────
  {
    hfId: 'HuggingFaceTB/SmolLM2-1.7B-Instruct',
    mapId: 'huggingfacetb/smollm2',
    aliases: [
      'HuggingFaceTB/SmolLM2-135M',
      'HuggingFaceTB/SmolLM2-360M',
    ],
  },
];

// ── Fetch helpers ────────────────────────────────────────────────────────────

const HF_BASE = 'https://huggingface.co';

async function fetchTokenizerJson(hfId: string): Promise<unknown> {
  const url = `${HF_BASE}/${hfId}/resolve/main/tokenizer.json`;
  console.log(`  GET ${url}`);
  const resp = await fetch(url, {
    headers: { 'User-Agent': 'codecai-maps/0.1 (+https://github.com/wdunn001/Codec)' },
  });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${hfId}`);
  return resp.json();
}

/**
 * Best-effort fetch of `tokenizer_config.json`. The chat_template lives
 * here (not in tokenizer.json) and we need it to derive the
 * `tool_calling` block. A 404 is not an error — we proceed without
 * and the map simply omits the block.
 */
async function fetchTokenizerConfig(hfId: string): Promise<unknown | undefined> {
  const url = `${HF_BASE}/${hfId}/resolve/main/tokenizer_config.json`;
  try {
    const resp = await fetch(url, {
      headers: { 'User-Agent': 'codecai-maps/0.1 (+https://github.com/wdunn001/Codec)' },
    });
    if (!resp.ok) return undefined;
    return await resp.json();
  } catch {
    return undefined;
  }
}

async function sha256(data: string): Promise<string> {
  const bytes = Buffer.from(data);
  const hash = crypto.createHash('sha256').update(bytes).digest('hex');
  return `sha256:${hash}`;
}

// ── Main ─────────────────────────────────────────────────────────────────────

const MAPS_DIR = new URL('../maps', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');

async function processModel(entry: (typeof MODELS)[number]) {
  const { hfId, mapId, aliases = [] } = entry;
  const outPath = path.join(MAPS_DIR, `${mapId}.json`);

  console.log(`\n▶ ${mapId}  (from ${hfId})`);

  // Create output directory
  await fs.mkdir(path.dirname(outPath), { recursive: true });

  // Fetch tokenizer.json
  let hfJson: unknown;
  try {
    hfJson = await fetchTokenizerJson(hfId);
  } catch (err) {
    console.error(`  ✗ fetch failed: ${err}`);
    return null;
  }

  // Fetch tokenizer_config.json best-effort — needed to derive the
  // tool_calling block from the chat template signature.
  const tokenizerConfig = await fetchTokenizerConfig(hfId);

  // Convert
  let map: ReturnType<typeof convert>;
  try {
    map = convert(
      hfJson as Parameters<typeof convert>[0],
      mapId,
      tokenizerConfig as Parameters<typeof convert>[2],
    );
  } catch (err) {
    console.error(`  ✗ conversion failed: ${err}`);
    return null;
  }

  const json = JSON.stringify(map, null, 2);
  const hash = await sha256(json);

  // Write map file
  await fs.writeFile(outPath, json, 'utf-8');
  console.log(`  ✓ written  ${outPath}`);
  console.log(
    `    vocab_size=${map.vocab_size}  vocab=${Object.keys(map.vocab).length}` +
      `  merges=${map.merges?.length ?? 0}  encoder=${map.encoder ?? 'identity'}` +
      `  hash=${hash}`,
  );
  if (map.byte_fallback_start !== undefined) {
    console.log(`    byte_fallback: ${map.byte_fallback_start}–${map.byte_fallback_end}`);
  }
  console.log(
    `    tool_calling: ${map.tool_calling ? map.tool_calling.convention : 'omitted'}`,
  );

  return { mapId, hash, aliases };
}

async function main() {
  const target = process.argv[2]; // optional: single model to fetch
  const list = target
    ? MODELS.filter((m) => m.hfId === target || m.mapId === target)
    : MODELS;

  if (list.length === 0) {
    console.error(`No model matching: ${target}`);
    process.exit(1);
  }

  const aliasMap: Record<string, string> = {};
  const hashIndex: Record<string, string> = {};

  for (const entry of list) {
    const result = await processModel(entry);
    if (result) {
      hashIndex[result.mapId] = result.hash;
      for (const alias of result.aliases) {
        aliasMap[alias] = result.mapId;
      }
    }
  }

  // Write/update aliases.json, sorted for a stable, readable diff — the
  // same convention scripts/merge-aliases.mjs uses.
  const aliasPath = path.join(MAPS_DIR, '..', 'aliases.json');
  let existing: Record<string, string> = {};
  try {
    existing = JSON.parse(await fs.readFile(aliasPath, 'utf-8'));
  } catch {}
  const merged = { ...existing, ...aliasMap };
  const sortedMerged = Object.fromEntries(
    Object.entries(merged).sort(([a], [b]) => a.localeCompare(b)),
  );
  await fs.writeFile(aliasPath, JSON.stringify(sortedMerged, null, 2) + '\n', 'utf-8');
  console.log(`\n✓ aliases.json updated (${Object.keys(sortedMerged).length} aliases)`);

  // index.json is NOT written here. It used to be, in the shape
  // Record<mapId, hashString> — a shape no client or doc in this repo
  // actually expects (see scripts/build-index.mjs's header comment for
  // the incident that shape caused: a zero-byte index.json shipped on
  // main). scripts/build-index.mjs is the single source of truth for
  // index.json now, derived from the map files on disk. Run it after this
  // script:
  console.log(
    `\n${Object.keys(hashIndex).length} map(s) written above. ` +
      'Run `node scripts/build-index.mjs` to regenerate index.json.',
  );

  console.log('\nDone.');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
