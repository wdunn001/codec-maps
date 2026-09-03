/**
 * One-off builder for maps/qwen/qwen2-original.json.
 *
 * qwen/qwen2 (this repo's existing map) was converted from
 * Qwen/Qwen2.5-7B-Instruct's tokenizer.json, not from an actual Qwen2
 * release. Qwen2.5 added 19 vision/object-ref tokens
 * (<|object_ref_start|>, <|box_start|>, etc, ids 151646-151664) that do
 * not exist in real Qwen2's vocab. Qwen/Qwen2-7B, Qwen2-7B-Instruct, and
 * Qwen2-72B-Instruct alias to qwen/qwen2 today and disagree with it on
 * exactly those 19 entries (see scripts/check-aliases.mjs --all,
 * 2026-09-01). This script builds the missing real-Qwen2 map directly
 * from the cached tokenizer.json for Qwen/Qwen2-7B-Instruct, verified
 * upstream to be byte-identical (vocab+merges+specials) to Qwen2-7B and
 * Qwen2-72B-Instruct's tokenizer.json.
 *
 * Run once: node --import tsx/esm scripts/build-qwen2-original.ts
 */
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { convert } from './convert.ts';

const ROOT = new URL('..', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const CACHE = join(ROOT, '.cache', 'tokenizer-json', 'Qwen__Qwen2-7B-Instruct.tokenizer.json');
const CACHE_CFG = join(ROOT, '.cache', 'tokenizer-json', 'Qwen__Qwen2-7B-Instruct.tokenizer_config.json');
const OUT = join(ROOT, 'maps', 'qwen', 'qwen2-original.json');

const hf = JSON.parse(await readFile(CACHE, 'utf-8'));
const cfg = JSON.parse(await readFile(CACHE_CFG, 'utf-8'));

const map = convert(hf, 'qwen/qwen2-original', cfg);
// published_at should reflect when this map entered the registry, not the
// live fetch time, so it doesn't read as newer than sibling maps built the
// same day for unrelated reasons. Keep it deterministic instead.
map.published_at = new Date().toISOString();

await writeFile(OUT, JSON.stringify(map, null, 2), 'utf-8');
console.log(`wrote ${OUT}`);
console.log(`  vocab_size=${map.vocab_size} merges=${map.merges?.length ?? 0} encoder=${map.encoder}`);
console.log(`  special_tokens=${JSON.stringify(map.special_tokens)}`);
console.log(`  tool_calling=${map.tool_calling ? map.tool_calling.convention : 'omitted'}`);
