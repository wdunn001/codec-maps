#!/usr/bin/env node
// =============================================================================
// codec-maps / scripts/merge-aliases.mjs
//
// Fold the per-family `maps/<vendor>/ALIASES.*.json` files into `aliases.json`.
//
// Why these files exist: several agents add maps in parallel, and having each
// of them edit `aliases.json` directly produced a contended file with no way to
// tell whose entry won. Each family writes its own flat
// `{ "HF/model-id": "<map id>" }` file instead, and this script merges them in
// one pass afterwards.
//
// An incoming entry may legitimately OVERWRITE an existing one. That is the
// point in at least one case: `deepseek-ai/DeepSeek-R1` and `DeepSeek-R1-Zero`
// currently resolve to `deepseek-ai/deepseek-v3`, which has no `<think>`
// tokens at all, and must be repointed at the new `deepseek-ai/deepseek-r1`
// map. Overwrites are therefore allowed and reported, never silent.
//
// Every target map id is checked against the maps actually on disk, so a typo
// or a half-landed family fails here instead of shipping a dangling alias.
//
// Usage:
//     node scripts/merge-aliases.mjs            report only
//     node scripts/merge-aliases.mjs --write    apply
//
// Zero dependencies.
// =============================================================================
import { readFile, writeFile, readdir } from 'node:fs/promises';
import { join, dirname, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const MAPS_DIR = join(ROOT, 'maps');
const ALIASES = join(ROOT, 'aliases.json');
const WRITE = process.argv.includes('--write');

async function walk(dir) {
  const out = [];
  for (const e of await readdir(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) out.push(...(await walk(p)));
    else if (e.isFile() && e.name.endsWith('.json')) out.push(p);
  }
  return out;
}

const files = await walk(MAPS_DIR);

// Every map id currently on disk. An alias pointing outside this set is dead.
const known = new Set();
for (const f of files) {
  const rel = relative(ROOT, f).split(sep).join('/');
  const base = rel.split('/').pop();
  if (base.startsWith('ALIASES.') || base.startsWith('GOLDEN.')) continue;
  if (rel.includes('/golden/')) continue;
  try {
    const m = JSON.parse(await readFile(f, 'utf-8'));
    if (typeof m.id === 'string') known.add(m.id);
  } catch {
    /* not a map document */
  }
}

const current = JSON.parse(await readFile(ALIASES, 'utf-8'));
const merged = { ...current };
const added = [];
const overwritten = [];
const problems = [];

for (const f of files) {
  const base = f.split(sep).pop();
  if (!base.startsWith('ALIASES.')) continue;
  const rel = relative(ROOT, f).split(sep).join('/');
  const incoming = JSON.parse(await readFile(f, 'utf-8'));

  for (const [model, mapId] of Object.entries(incoming)) {
    if (!known.has(mapId)) {
      problems.push(`${rel}: "${model}" points at "${mapId}", which is not a map on disk`);
      continue;
    }
    if (!(model in merged)) {
      added.push(`${model} -> ${mapId}   (${rel})`);
    } else if (merged[model] !== mapId) {
      overwritten.push(`${model}: ${merged[model]} -> ${mapId}   (${rel})`);
    } else {
      continue; // already correct
    }
    merged[model] = mapId;
  }
}

if (problems.length) {
  console.error('dangling alias targets:');
  for (const p of problems) console.error(`  ${p}`);
  process.exit(1);
}

console.log(`aliases: ${Object.keys(current).length} -> ${Object.keys(merged).length}`);
if (added.length) {
  console.log(`\nadded (${added.length}):`);
  for (const a of added) console.log(`  ${a}`);
}
if (overwritten.length) {
  console.log(`\nrepointed (${overwritten.length}):`);
  for (const o of overwritten) console.log(`  ${o}`);
}

if (!WRITE) {
  console.log('\nRe-run with --write to apply.');
  process.exit(0);
}

// Sort so the committed file has a stable order and a readable diff.
const sorted = Object.fromEntries(Object.entries(merged).sort(([a], [b]) => a.localeCompare(b)));
await writeFile(ALIASES, JSON.stringify(sorted, null, 2) + '\n', 'utf-8');
console.log('\naliases.json written.');
