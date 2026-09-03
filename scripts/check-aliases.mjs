#!/usr/bin/env node
// =============================================================================
// codec-maps / scripts/check-aliases.mjs
//
// Fail an alias when the model it names does not actually share the
// special-token block of the family map it points at. This check runs even
// when the base BPE vocabulary and merges match exactly, and it can fail an
// alias on that basis alone.
//
// Why this exists: aliases.json routes about 90 concrete HuggingFace model
// IDs onto 13 family maps (openai/* is excluded; see SKIP_ORGS below) on
// the claim that every model in a group shares one tokenizer. That claim
// holds for same-size checkpoints trained together in one release. It can
// fail for a named variant that gets a follow-up fine-tune adding new
// capabilities. This script found three such failures in the table on
// 2026-09-01, described below as they stood at discovery. All three, and
// every other divergence a full `--all` sweep turned up that same day,
// were resolved before this comment was last edited: see "Resolution,
// 2026-09-01" further down for the final disposition of each.
//
// 1. Qwen/QwQ-32B aliased to qwen/qwen2. Its base vocab (151,643 tokens)
//    and all 151,387 merges are byte-identical to Qwen2.5-7B-Instruct.
//    QwQ's own tokenizer.json carries four more added_tokens the map does
//    not: <think>, </think>, <tool_response>, </tool_response>, at ids
//    151665-151668. A client using the qwen2 map to watch for QwQ's
//    reasoning or tool-result boundaries never sees them. The vocab
//    decodes ordinary text fine. The events the client is watching for
//    are simply absent from this map's special_tokens.
//
// 2. deepseek-ai/DeepSeek-R1 aliased to deepseek-ai/deepseek-v3. Its base
//    vocab (128,000 tokens) and all 127,741 merges are byte-identical to
//    DeepSeek-V3-Base. Ids 128798 and 128799 are two of DeepSeek's
//    reserved placeholder slots in the V3 map, named
//    `<|place_holder_no_798|>` and `..._799`. R1 renamed those same two
//    ids to <think> and </think>. The vocab size, the vocab content, and
//    the merge list all match. Only the two names that a reasoning-aware
//    client cares about most are wrong.
//
// 3. mistralai/Mixtral-8x22B-Instruct-v0.1 aliased to mistralai/mixtral.
//    Here the base vocab itself differs: 32,768 real tokens against the
//    map's 32,000. The extra 768 belong to Mistral's v3 function-calling
//    tokenizer, and they include `[AVAILABLE_TOOLS]` and `[TOOL_CALLS]`.
//    Every other Mixtral alias in the table, the 8x7B-Instruct release and
//    the 8x22B base checkpoint, matches the map exactly. The 8x22B
//    Instruct release alone shipped with the newer tokenizer.
//
// A full run against the entire table (`--all`) found more than the
// three above. Of the aliases that resolve without a HF token, 16 came
// back divergent (DIVERGENT or ERROR) that same day.
//
// `microsoft/phi-4-mini-instruct` aliased to `microsoft/phi-4`. That map
// carries a 100,352-token tokenizer. The real model's tokenizer.json
// carries 200,029 tokens with an entirely different merge list. This was
// the wrong tokenizer, a different family, well past the range where
// "special tokens differ" is the right description.
//
// `deepseek-ai/DeepSeek-V3-Base` is the exact model
// deepseek-ai/deepseek-v3 was built from. It carried 12 added_tokens on
// HuggingFace that the map did not. A HuggingFace repo can be edited
// after a map is cut from it. This alias showed a map going stale against
// its own named source, with no variant or alias involved at all.
//
// ── Resolution, 2026-09-01 ──────────────────────────────────────────────
//
// Every one of the 16 divergent aliases found by `--all` that day was
// resolved the same day, following the "remove over ship-wrong" rule
// below: repoint to an existing byte-identical map where one already
// existed on disk, refresh a map from its own live source where the map
// itself had drifted, add a genuinely missing special_tokens entry where
// the real HF added_token was simply marked `special:false` and skipped
// by convert.ts's promotion filter, build a brand-new map (with a golden
// fixture generated from the live tokenizer, same standard as
// maps/qwen/golden/qwen3.json) only where no existing map matched, and
// remove the two aliases that could not be verified at all (one 404 whose
// HF repo no longer exists; no ungated mirror was found either).
//
//   Qwen/QwQ-32B                       repointed -> qwen/qwen3 (byte-identical)
//   Qwen/Qwen2-7B, -7B-Instruct,
//     Qwen2-72B-Instruct               repointed -> new qwen/qwen2-original (built + golden fixture)
//   deepseek-ai/DeepSeek-R1(-Zero)     already repointed -> deepseek-ai/deepseek-r1 (verified)
//   deepseek-ai/DeepSeek-V3-Base       deepseek-ai/deepseek-v3 refreshed from live upstream + '</s>'-class specials added by hand
//   mistralai/Mixtral-8x22B-Instruct   repointed -> mistralai/mistral-v3 (byte-identical)
//   mistralai/Mistral-7B-v0.1,
//     -Instruct-v0.1, -Instruct-v0.2   repointed -> mistralai/mixtral (byte-identical)
//   microsoft/Phi-3-mini-4k-instruct,
//     -mini-128k, -medium-4k,
//     Phi-3.5-MoE-instruct             microsoft/phi-3 gained '</s>' in special_tokens (was in vocab, HF marks it special:false)
//   microsoft/phi-4-mini-instruct      new microsoft/phi-4-mini map built + golden fixture (wrong-family alias)
//   microsoft/Phi-3-small-8k-instruct  alias REMOVED (HF repo 404s; no verifiable ungated mirror found)
//
// PINNED_ALIASES below now pins the resolved, passing state of the
// highest-risk entries from that list, so a future regression on any of
// them fails CI instead of drifting silently again.
//
// Two checks run independently per alias. Either one can fail it on its
// own.
//
//   specials  real tokenizer.json's `added_tokens` (name -> id) against the
//             map's `special_tokens` object. A name missing from the map,
//             or present with a different id, fails the alias. An id the
//             map declares that the real model does not have is reported.
//             It does not fail the alias by itself; it is a harmless
//             superset.
//   base      real tokenizer.json's `model.vocab` plus `model.merges`
//             against the map's `vocab` (minus its own special_tokens
//             keys) and `merges`. Any difference fails the alias.
//
// `specials` is checked and reported even when `base` passes outright.
// That asymmetry is the point of this script. Base-vocab equality is
// evidence the model can round-trip ordinary text through this map. It is
// separate evidence from whether the map's declared tool-call and
// reasoning markers are the ones this specific model actually emits.
//
// ── Network shape ────────────────────────────────────────────────────────
//
// Every alias needs one `tokenizer.json` fetch, 5 to 10 MB apiece, from
// huggingface.co. Checking the full table of about 90 aliases is a genuine
// bulk job. It is slow run serially, and HuggingFace rate-limits anonymous
// traffic before it finishes. Two things keep it tractable.
//
// First, a flat-file cache, default `.cache/tokenizer-json/`, override
// with --cache-dir, keyed by the HF model id. A tokenizer.json for a
// released model does not change after the fact in practice. The cache
// therefore carries no TTL. Pass --refresh to force a re-fetch.
//
// Second, gated orgs (meta-llama, google's Gemma repos) return 401 without
// a token. Set HF_TOKEN (or HUGGINGFACE_TOKEN) to check them. Without one
// they report SKIPPED. An auth wall says nothing about whether the alias
// is correct. It must therefore stay distinct from an actual failure. A
// hard FAIL there would make the exit code depend on whether a token
// happens to be configured in the calling environment.
//
// CI runs `--check`. That flag only checks PINNED_ALIASES below. It skips
// the full table for three reasons.
//
// The divergence risk concentrates in named variants: a reasoning
// fine-tune, a MoE branch, a tool-calling point release. Same-release size
// siblings such as the 7B/14B/32B/72B checkpoints of one training run
// share one tokenizer_config.json by construction and carry far less
// risk. PINNED_ALIASES is exactly that named-variant subset, drawn from
// aliases already present in this table.
//
// Every pinned alias resolves without a HF token. CI therefore carries no
// credential dependency for a check that has to stay green on every push.
//
// Re-running the full table on every push would multiply the rate-limit
// exposure across every PR and every push to main for little marginal
// coverage. The size-sibling aliases this skips have not been the source
// of a real divergence in this audit.
//
// A full sweep, `node scripts/check-aliases.mjs --all`, is for a periodic
// manual audit. CI does not run it. It is slow, and without a token it
// skips every gated-org alias.
//
// Usage:
//   node scripts/check-aliases.mjs                 check PINNED_ALIASES
//   node scripts/check-aliases.mjs --check          same, CI-friendly framing
//   node scripts/check-aliases.mjs --all            check every alias in aliases.json
//   node scripts/check-aliases.mjs <hf-id> [<hf-id> ...]   check only these
//   node scripts/check-aliases.mjs --cache-dir DIR  override the cache location
//   node scripts/check-aliases.mjs --refresh        bypass the cache, re-fetch
//
// Env:
//   HF_TOKEN / HUGGINGFACE_TOKEN   sent as `Authorization: Bearer` for gated repos
//
// Zero dependencies so CI can run it without an install step.
// =============================================================================
import { readFile, writeFile, mkdir, readdir } from 'node:fs/promises';
import { join, dirname, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const ALIASES_PATH = join(ROOT, 'aliases.json');
const MAPS_DIR = join(ROOT, 'maps');
const HF_BASE = 'https://huggingface.co';
const USER_AGENT = 'codec-maps-check-aliases/1.0 (+https://github.com/wdunn001/codec-maps)';

// Map families that are not derived from a HuggingFace tokenizer.json at
// all. openai/* comes from tiktoken encoding names via
// scripts/convert-tiktoken.ts. This script's method does not apply to it.
// Add a family here so it reports a clear skip. Without an entry here it
// would fail with a confusing 404.
const SKIP_ORGS = new Set(['openai']);

// The named-variant aliases this script is wired into CI to protect.
// Each entry is an alias key already present in aliases.json. Keep this
// list short and reachable without a HF token. See the header comment for
// the reasoning behind this pinned subset. CI does not run the full
// table.
const PINNED_ALIASES = [
  'Qwen/QwQ-32B', // repointed 2026-09-01: qwen/qwen2 (a Qwen2.5 map) lacked think/tool_response; now resolves to qwen/qwen3, verified byte-identical
  'Qwen/Qwen2-7B', // repointed 2026-09-01: qwen/qwen2 is actually converted from Qwen2.5 and carries 19 vision tokens real Qwen2 lacks; now resolves to the new qwen/qwen2-original
  'Qwen/Qwen2.5-Coder-32B-Instruct', // coder fine-tune, different training run than the base map
  'deepseek-ai/DeepSeek-R1', // repointed 2026-09-01: reserved ids renamed to think tags; now resolves to deepseek-ai/deepseek-r1
  'deepseek-ai/DeepSeek-R1-Zero', // same risk class as DeepSeek-R1
  'deepseek-ai/DeepSeek-V3-Base', // refreshed 2026-09-01: the map's own source model had drifted 12 added_tokens upstream; map regenerated from live tokenizer.json
  'mistralai/Mixtral-8x22B-Instruct-v0.1', // repointed 2026-09-01: needs the 32,768-token v3 function-calling vocab; now resolves to mistralai/mistral-v3
  'mistralai/Mistral-7B-v0.1', // repointed 2026-09-01: needs the plain 32,000-token vocab, not v3's 32,768; now resolves to mistralai/mixtral
  'microsoft/Phi-3.5-MoE-instruct', // fixed 2026-09-01: HF marks the '</s>' added_token special:false, so convert.ts's special-flag filter skipped it; added to microsoft/phi-3's special_tokens by hand
  'microsoft/phi-4-mini-instruct', // fixed 2026-09-01: was aliased to a wholly different tokenizer family (100,352 vs the real 200,029 tokens); now has its own microsoft/phi-4-mini map
  'HuggingFaceTB/SmolLM2-135M', // smallest size variant, cheap same-release sanity check
];

// ── CLI ──────────────────────────────────────────────────────────────────────

function parseArgs(argv) {
  const opts = {
    all: false,
    check: false,
    refresh: false,
    cacheDir: join(ROOT, '.cache', 'tokenizer-json'),
    only: [],
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--all') opts.all = true;
    else if (a === '--check') opts.check = true;
    else if (a === '--refresh') opts.refresh = true;
    else if (a === '--cache-dir') opts.cacheDir = join(process.cwd(), argv[++i]);
    else if (a.startsWith('--')) {
      console.error(`unknown flag: ${a}`);
      process.exit(2);
    } else opts.only.push(a);
  }
  return opts;
}

// ── Local state: aliases.json + the maps on disk, keyed by id ──────────────

async function loadAliases() {
  return JSON.parse(await readFile(ALIASES_PATH, 'utf-8'));
}

async function walk(dir) {
  const out = [];
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const p = join(dir, entry.name);
    if (entry.isDirectory()) out.push(...(await walk(p)));
    else if (entry.isFile() && entry.name.endsWith('.json')) out.push(p);
  }
  return out;
}

async function loadLocalMapsById() {
  const byId = new Map();
  for (const file of await walk(MAPS_DIR)) {
    let map;
    try {
      map = JSON.parse(await readFile(file, 'utf-8'));
    } catch {
      continue; // build-index.mjs already gates malformed maps; not this script's job
    }
    if (typeof map.id === 'string') byId.set(map.id, { map, file: relative(ROOT, file).split(sep).join('/') });
  }
  return byId;
}

// ── HuggingFace fetch, cached ────────────────────────────────────────────────

function cacheFileFor(cacheDir, hfId) {
  return join(cacheDir, hfId.replace(/[\/\\]/g, '__') + '.tokenizer.json');
}

/** @returns {Promise<{ ok: true, json: unknown, from: 'cache'|'network' } | { ok: false, status?: number, error: string }>} */
async function fetchTokenizerJson(hfId, opts) {
  const cacheFile = cacheFileFor(opts.cacheDir, hfId);
  if (!opts.refresh) {
    try {
      const cached = await readFile(cacheFile, 'utf-8');
      return { ok: true, json: JSON.parse(cached), from: 'cache' };
    } catch {
      // not cached, fall through to network
    }
  }

  const token = process.env.HF_TOKEN ?? process.env.HUGGINGFACE_TOKEN;
  const headers = { 'User-Agent': USER_AGENT };
  if (token) headers.Authorization = `Bearer ${token}`;

  const url = `${HF_BASE}/${hfId}/resolve/main/tokenizer.json`;
  let resp;
  try {
    resp = await fetch(url, { headers });
  } catch (err) {
    return { ok: false, error: `network error: ${err.message}` };
  }
  if (!resp.ok) {
    return { ok: false, status: resp.status, error: `HTTP ${resp.status} fetching ${url}` };
  }
  const text = await resp.text();
  let json;
  try {
    json = JSON.parse(text);
  } catch (err) {
    return { ok: false, error: `response was not valid JSON: ${err.message}` };
  }

  await mkdir(opts.cacheDir, { recursive: true });
  await writeFile(cacheFile, text, 'utf-8');
  return { ok: true, json, from: 'network' };
}

// ── Normalization of the HuggingFace tokenizer.json shape ──────────────────

/** HF `model.merges` is an array of either "A B" strings or ["A","B"] pairs. */
function normalizeMerges(merges) {
  if (!Array.isArray(merges)) return [];
  return merges.map((m) => (Array.isArray(m) ? m.join(' ') : m));
}

function addedTokensToMap(addedTokens) {
  const out = new Map();
  for (const t of addedTokens ?? []) {
    if (typeof t?.content === 'string' && typeof t?.id === 'number') out.set(t.content, t.id);
  }
  return out;
}

// ── Diffing ──────────────────────────────────────────────────────────────────

const SAMPLE_LIMIT = 15;

function diffNamedIds(realMap, mapObj) {
  const mapMap = new Map(Object.entries(mapObj ?? {}));
  const missing = []; // in the real model but absent from the map: the failure mode this script exists for
  const mismatched = []; // present in both, with different ids
  const extra = []; // declared in the map but absent from the real model: reported, informational only
  for (const [name, id] of realMap) {
    if (!mapMap.has(name)) missing.push({ name, id });
    else if (mapMap.get(name) !== id) mismatched.push({ name, realId: id, mapId: mapMap.get(name) });
  }
  for (const [name, id] of mapMap) {
    if (!realMap.has(name)) extra.push({ name, id });
  }
  return {
    ok: missing.length === 0 && mismatched.length === 0,
    missing: missing.slice(0, SAMPLE_LIMIT),
    missingTotal: missing.length,
    mismatched: mismatched.slice(0, SAMPLE_LIMIT),
    mismatchedTotal: mismatched.length,
    extra: extra.slice(0, SAMPLE_LIMIT),
    extraTotal: extra.length,
  };
}

function diffVocab(realVocab, mapVocab) {
  const realEntries = Object.entries(realVocab ?? {});
  const mapMap = new Map(Object.entries(mapVocab ?? {}));
  const realMap = new Map(realEntries);
  const onlyInReal = [];
  const onlyInMap = [];
  const mismatched = [];
  for (const [name, id] of realMap) {
    if (!mapMap.has(name)) onlyInReal.push(name);
    else if (mapMap.get(name) !== id) mismatched.push(name);
  }
  for (const name of mapMap.keys()) {
    if (!realMap.has(name)) onlyInMap.push(name);
  }
  return {
    ok: onlyInReal.length === 0 && onlyInMap.length === 0 && mismatched.length === 0,
    realSize: realMap.size,
    mapSize: mapMap.size,
    onlyInRealTotal: onlyInReal.length,
    onlyInMapTotal: onlyInMap.length,
    mismatchedTotal: mismatched.length,
    sample: [...onlyInReal.slice(0, 5), ...onlyInMap.slice(0, 5), ...mismatched.slice(0, 5)],
  };
}

function diffMerges(realMerges, mapMerges) {
  const a = normalizeMerges(realMerges);
  const b = Array.isArray(mapMerges) ? mapMerges : [];
  if (a.length !== b.length) {
    return { ok: false, reason: `length differs: real ${a.length} vs map ${b.length}` };
  }
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) {
      return { ok: false, reason: `first difference at index ${i}: real "${a[i]}" vs map "${b[i]}"` };
    }
  }
  return { ok: true };
}

// ── Per-alias check ──────────────────────────────────────────────────────────

async function checkAlias(hfId, mapId, mapsById, opts) {
  if (SKIP_ORGS.has(mapId.split('/')[0])) {
    return { hfId, mapId, status: 'SKIPPED', reason: `${mapId} is not HF-tokenizer-derived` };
  }
  const entry = mapsById.get(mapId);
  if (!entry) {
    return { hfId, mapId, status: 'ERROR', reason: `no local map file publishes id "${mapId}"` };
  }

  const fetched = await fetchTokenizerJson(hfId, opts);
  if (!fetched.ok) {
    if (fetched.status === 401 || fetched.status === 403) {
      return {
        hfId,
        mapId,
        status: 'SKIPPED',
        reason: `${fetched.error} (gated repo; set HF_TOKEN to check it)`,
      };
    }
    return { hfId, mapId, status: 'ERROR', reason: fetched.reason ?? fetched.error };
  }

  const real = fetched.json;
  const map = entry.map;
  const realAdded = addedTokensToMap(real.added_tokens);
  const mapSpecials = map.special_tokens ?? {};

  // Two different HF `tokenizers` conventions show up in the wild for what
  // `model.vocab` covers. Some releases (Qwen2.5) keep it base-only. Their
  // added_tokens sits in a disjoint id range on top of it. Others
  // (SmolLM2) already fold special tokens into `model.vocab` itself, and
  // their added_tokens is a same-range annotation over a subset of it.
  // Folding added_tokens into model.vocab here produces the same full
  // vocabulary under either convention. In the disjoint case it fills the
  // gap. In the folded case it just restates entries model.vocab already
  // carries, with the same id. The map's own `vocab` field is always the
  // full, folded form; see spec/tokenizer-map.schema.json. This is the
  // correct shape to diff it against.
  const realFullVocab = { ...(real.model?.vocab ?? {}), ...Object.fromEntries(realAdded) };

  const specials = diffNamedIds(realAdded, mapSpecials);
  const vocab = diffVocab(realFullVocab, map.vocab);
  const merges = diffMerges(real.model?.merges, map.merges);

  const ok = specials.ok && vocab.ok && merges.ok;
  return {
    hfId,
    mapId,
    status: ok ? 'OK' : 'DIVERGENT',
    from: fetched.from,
    specials,
    vocab,
    merges,
  };
}

// ── Reporting ────────────────────────────────────────────────────────────────

function printResult(r) {
  if (r.status === 'OK') {
    console.log(`  OK        ${r.hfId} -> ${r.mapId}  (${r.from})`);
    return;
  }
  if (r.status === 'SKIPPED') {
    console.log(`  SKIPPED   ${r.hfId} -> ${r.mapId}  ${r.reason}`);
    return;
  }
  if (r.status === 'ERROR') {
    console.log(`  ERROR     ${r.hfId} -> ${r.mapId}  ${r.reason}`);
    return;
  }
  // DIVERGENT
  console.log(`  DIVERGENT ${r.hfId} -> ${r.mapId}  (${r.from})`);
  if (!r.specials.ok) {
    console.log(
      `    specials: ${r.specials.missingTotal} missing, ${r.specials.mismatchedTotal} id-mismatched` +
        (r.specials.extraTotal ? `, ${r.specials.extraTotal} extra (informational)` : ''),
    );
    for (const m of r.specials.missing) console.log(`      missing in map: ${JSON.stringify(m.name)} (id ${m.id})`);
    for (const m of r.specials.mismatched) {
      console.log(`      id mismatch: ${JSON.stringify(m.name)} real=${m.realId} map=${m.mapId}`);
    }
  } else {
    console.log('    specials: match (this is the case that base-vocab-only checks would miss on the other axis)');
  }
  if (!r.vocab.ok) {
    console.log(
      `    base vocab: real ${r.vocab.realSize} tokens vs map ${r.vocab.mapSize}` +
        ` (${r.vocab.onlyInRealTotal} only in real, ${r.vocab.onlyInMapTotal} only in map, ${r.vocab.mismatchedTotal} id-mismatched)`,
    );
    if (r.vocab.sample.length) console.log(`      sample: ${r.vocab.sample.map((s) => JSON.stringify(s)).join(', ')}`);
  }
  if (!r.merges.ok) {
    console.log(`    merges: ${r.merges.reason}`);
  }
}

// ── Main ─────────────────────────────────────────────────────────────────────

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const aliases = await loadAliases();
  const mapsById = await loadLocalMapsById();

  let targets;
  if (opts.only.length) {
    targets = opts.only.filter((hfId) => {
      if (!Object.hasOwn(aliases, hfId)) {
        console.error(`"${hfId}" is not a key in aliases.json`);
        return false;
      }
      return true;
    });
  } else if (opts.all) {
    targets = Object.keys(aliases);
  } else {
    targets = PINNED_ALIASES.filter((hfId) => {
      if (!Object.hasOwn(aliases, hfId)) {
        console.error(`PINNED_ALIASES entry "${hfId}" is no longer in aliases.json; update the pin list`);
        return false;
      }
      return true;
    });
  }

  console.log(
    `Checking ${targets.length} alias(es) ${opts.all ? '(--all)' : opts.only.length ? '(explicit list)' : '(pinned CI subset)'}, cache: ${opts.cacheDir}\n`,
  );

  const results = [];
  for (const hfId of targets) {
    const result = await checkAlias(hfId, aliases[hfId], mapsById, opts);
    results.push(result);
    printResult(result);
  }

  const counts = { OK: 0, DIVERGENT: 0, SKIPPED: 0, ERROR: 0 };
  for (const r of results) counts[r.status]++;
  console.log(
    `\n${results.length} checked: ${counts.OK} OK, ${counts.DIVERGENT} DIVERGENT, ${counts.SKIPPED} SKIPPED, ${counts.ERROR} ERROR`,
  );

  if (counts.DIVERGENT > 0 || counts.ERROR > 0) {
    console.error(
      '\nA DIVERGENT alias means the model\'s real tokenizer.json disagrees with the family map it ' +
        'points at in aliases.json, in its special tokens and/or its base vocabulary. Fix it by giving ' +
        'the model its own map, or by updating aliases.json to point elsewhere. An ERROR means the check ' +
        'itself could not run (missing local map, unexpected network failure); it is not evidence the ' +
        'alias is fine.',
    );
    process.exit(1);
  }
}

await main();
