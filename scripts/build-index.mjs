#!/usr/bin/env node
// =============================================================================
// codec-maps / scripts/build-index.mjs
//
// Regenerate index.json from the map files actually present under maps/.
//
// Why this exists: index.json shipped as a ZERO-BYTE file on main and was
// served that way from raw.githubusercontent and the jsDelivr CDN, while the
// README told every client to read it for URLs and content hashes. The old
// generators embedded index-writing inside scripts/fetch.ts and
// scripts/fetch-tiktoken.ts, both of which do
//
//     try { existing = JSON.parse(await readFile(indexPath)) } catch {}
//     await writeFile(indexPath, JSON.stringify({ ...existing, ...fresh }))
//
// so an unreadable or empty index parses as {} with the error swallowed, and a
// run that processes no models writes {} back over the file. Index generation
// is now standalone, derived purely from disk, and verifiable in CI.
//
// Output shape is the `MapIndex` contract that @codecai/web's discoverIndex()
// validates against (packages/web/src/discover.ts):
//
//     { codec_version: string, maps: [{ id, url, hash, vocab_size, encoder }] }
//
// The previous on-disk shape was Record<mapId, hashString>, which matched
// neither the README ("the full machine-readable list with URLs and content
// hashes") nor the repo-tree comment ("{id, url, hash, vocab_size, ...}") nor
// any client. No consumer of the old shape was found in this repo, in Codec,
// or in codec-supervisor.
//
// Usage:
//     node scripts/build-index.mjs            rewrite index.json
//     node scripts/build-index.mjs --check    exit 1 if index.json is stale
//
// Zero dependencies so CI can run it without an install step.
// =============================================================================
import { createHash } from 'node:crypto';
import { readFile, writeFile, readdir } from 'node:fs/promises';
import { join, dirname, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const MAPS_DIR = join(ROOT, 'maps');
const INDEX_PATH = join(ROOT, 'index.json');

// Where the published maps are served from. jsDelivr fronts the GitHub repo
// and is the URL form the README, the Codec spec examples, and the engine
// forks' Codec-Tokenizer-Map header all use.
const CDN_BASE = 'https://cdn.jsdelivr.net/gh/wdunn001/codec-maps@main';

// Pinned to the current published protocol version. Bump alongside a spec cut.
const CODEC_VERSION = '0.5';

// Sidecars that live beside the maps and are not maps themselves. Per-family
// alias fragments are merged by scripts/merge-aliases.mjs. Golden fixtures are
// reference encode/decode corpora. Neither carries an `id`, so without this
// they were reported as malformed maps and the build exited non-zero even
// though the index it produced was correct.
function isSidecar(relPath) {
  const base = relPath.split('/').pop();
  return (
    base.startsWith('ALIASES.') ||
    base.startsWith('GOLDEN.') ||
    base.endsWith('.golden.json') ||
    relPath.includes('/golden/')
  );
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

async function buildIndex() {
  const files = (await walk(MAPS_DIR)).sort();
  const maps = [];
  const problems = [];

  for (const file of files) {
    const rel = relative(ROOT, file).split(sep).join('/');
    if (isSidecar(rel)) continue;
    const bytes = await readFile(file);

    let map;
    try {
      map = JSON.parse(bytes.toString('utf-8'));
    } catch (err) {
      problems.push(`${rel}: not valid JSON (${err.message})`);
      continue;
    }

    // The map's own `id` is authoritative. A map whose id disagrees with its
    // path would resolve to the wrong file through the alias table, so that
    // is an error rather than something to paper over.
    const pathId = rel.replace(/^maps\//, '').replace(/\.json$/, '');
    if (typeof map.id !== 'string' || !map.id) {
      problems.push(`${rel}: missing string "id"`);
      continue;
    }
    if (map.id !== pathId) {
      problems.push(`${rel}: id "${map.id}" does not match path id "${pathId}"`);
      continue;
    }
    if (typeof map.vocab_size !== 'number') {
      problems.push(`${rel}: missing numeric "vocab_size"`);
      continue;
    }

    // Hash the exact published bytes. A client that re-serialises the JSON
    // before hashing gets a different digest, so the integrity check has to
    // run over the file as served.
    const hash = 'sha256:' + createHash('sha256').update(bytes).digest('hex');

    maps.push({
      id: map.id,
      url: `${CDN_BASE}/${rel}`,
      hash,
      vocab_size: map.vocab_size,
      ...(map.encoder ? { encoder: map.encoder } : {}),
      ...(map.tool_calling?.convention
        ? { tool_calling: map.tool_calling.convention }
        : {}),
      ...(map.published_at ? { published_at: map.published_at } : {}),
    });
  }

  return { index: { codec_version: CODEC_VERSION, maps }, problems };
}

const { index, problems } = await buildIndex();

if (problems.length) {
  console.error('index build found problems:');
  for (const p of problems) console.error(`  ${p}`);
  process.exitCode = 1;
}

if (index.maps.length === 0) {
  console.error(
    'refusing to write an empty index: no valid maps found under maps/. ' +
      'This is the failure mode that produced the zero-byte index.json on main.',
  );
  process.exit(1);
}

const serialised = JSON.stringify(index, null, 2) + '\n';

if (process.argv.includes('--check')) {
  let current = '';
  try {
    current = await readFile(INDEX_PATH, 'utf-8');
  } catch {
    /* treated as stale below */
  }
  if (current !== serialised) {
    console.error(
      `index.json is stale or empty (${current.length} bytes on disk, ` +
        `${serialised.length} expected). Run: node scripts/build-index.mjs`,
    );
    process.exit(1);
  }
  console.log(`index.json OK: ${index.maps.length} maps, ${serialised.length} bytes.`);
  process.exit(process.exitCode ?? 0);
}

await writeFile(INDEX_PATH, serialised, 'utf-8');
console.log(`index.json written: ${index.maps.length} maps, ${serialised.length} bytes.`);
