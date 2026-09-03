/**
 * One-off builder for maps/microsoft/phi-4-mini.json.
 *
 * microsoft/phi-4-mini-instruct aliased to microsoft/phi-4 in aliases.json.
 * microsoft/phi-4 is a real map (converted from microsoft/phi-4 itself,
 * 100,352 tokens), but phi-4-mini-instruct is a different model with an
 * entirely different tokenizer: 200,029 tokens, a disjoint merge list, and
 * its own set of chat/tool-call specials
 * (<|assistant|>, <|end|>, <|user|>, <|system|>, <|tool|>, <|/tool|>,
 * <|tool_call|>, <|/tool_call|>, <|tool_response|>, <|tag|>). This is not a
 * near-miss variant; it is a wrong-family alias
 * (scripts/check-aliases.mjs --all, 2026-09-01). This script builds the
 * real phi-4-mini map directly from the cached tokenizer.json for
 * microsoft/phi-4-mini-instruct itself.
 *
 * Run once: node --import tsx/esm scripts/build-phi-4-mini.ts
 */
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { convert } from './convert.ts';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const CACHE = join(ROOT, '.cache', 'tokenizer-json', 'microsoft__phi-4-mini-instruct.tokenizer.json');
const CACHE_CFG = join(ROOT, '.cache', 'tokenizer-json', 'microsoft__phi-4-mini-instruct.tokenizer_config.json');
const OUT = join(ROOT, 'maps', 'microsoft', 'phi-4-mini.json');

const hf = JSON.parse(await readFile(CACHE, 'utf-8'));
const cfg = JSON.parse(await readFile(CACHE_CFG, 'utf-8'));

const map = convert(hf, 'microsoft/phi-4-mini', cfg);
map.published_at = new Date().toISOString();

// convert.ts only promotes an HF added_token into special_tokens when its
// own tokenizer.json marks it special:true. Several models mark real
// control tokens (chat/tool delimiters) special:false even though they are
// added_tokens outside the merge-derived vocabulary — the same gap fixed
// by hand in maps/microsoft/phi-3.json and maps/deepseek-ai/deepseek-v3.json
// this session. Promote every added_token here regardless of that flag so
// check-aliases.mjs's stricter definition (every added_tokens entry must
// appear in special_tokens) holds from the start.
map.special_tokens = map.special_tokens ?? {};
for (const t of hf.added_tokens) {
  map.special_tokens[t.content] = t.id;
}
map.special_tokens = Object.fromEntries(
  Object.entries(map.special_tokens).sort((a, b) => a[1] - b[1]),
);

await writeFile(OUT, JSON.stringify(map, null, 2), 'utf-8');
console.log(`wrote ${OUT}`);
console.log(`  vocab_size=${map.vocab_size} merges=${map.merges?.length ?? 0} encoder=${map.encoder}`);
console.log(`  special_tokens count=${Object.keys(map.special_tokens).length}`);
console.log(`  tool_calling=${map.tool_calling ? map.tool_calling.convention : 'omitted'}`);
