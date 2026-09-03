#!/usr/bin/env node
// =============================================================================
// check-doc-hashes.mjs
//
// Fail when a document pins a codec-maps sha256 that no published map has.
//
// The defect this catches: maps/qwen/qwen2.json changed three times after
// 2026-05-06 and maps/meta-llama/llama-3.json twice. The hash pinned in
// codec-maps/README.md, in all four spec/versions/*.md files, and across
// codec-website's quickstart and per-language docs was never updated.
// @codecai/web's loadMap({url, hash}) throws TokenizerMapHashMismatchError on a
// mismatch, so the first example a new user copies has been failing since
// 2026-05-08. Twenty-one files carried twenty-eight stale pins.
//
// Only files that mention `codec-maps` are scanned, and only 64-hex strings
// inside them are considered, so unrelated digests (git object ids, lockfile
// integrity fields) are left alone. Known non-map digests are allowlisted
// below by prefix.
//
// Usage:
//     node scripts/check-doc-hashes.mjs                        scan this repo
//     node scripts/check-doc-hashes.mjs ../Codec ../codec-website
//     CODEC_MAPS_INDEX=../codec-maps/index.json node ... --remote
//
// By default the valid hash set comes from a local index.json. Pass --remote
// to fetch the published index from the CDN, which is what a sibling repo's CI
// wants since it has no local copy of codec-maps.
// =============================================================================
import { readFile } from 'node:fs/promises';
import { execFileSync } from 'node:child_process';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const REMOTE_INDEX =
  'https://cdn.jsdelivr.net/gh/wdunn001/codec-maps@main/index.json';

// Digests that legitimately appear next to a codec-maps mention and are not
// map hashes. Each needs a reason, so the allowlist cannot quietly absorb a
// real regression.
const ALLOW = [
  // NIST sha256 test vectors in the libcodec map tests.
  ['ba7816bf8f01cfea', 'sha256("abc"), test vector in packages/c/test/test_map.c'],
  ['0000000000000000', 'all-zero digest, negative test in packages/c/test/test_map.c'],
  // A zstd dictionary digest, carried by the Codec-Zstd-Dict response header.
  // Dictionary artifacts live at .well-known/codec/dicts/, not in the map
  // index, so this correctly matches no map.
  ['29a810f3fbded045', 'zstd dict digest quoted in docs/releases/v0.5-checklist.md'],
];

const TEXT_EXT = /\.(md|mdx|ts|tsx|py|json|rs|cs|java|c|h|cpp|hpp|ya?ml)$/;
const HEX64 = /[0-9a-f]{64}/g;

// Sidecar files that sit beside the maps and are not documents. The naming has
// three shapes and a filter that catches only some of them has now gone wrong
// in four separate scripts, so keep this one rule and reuse it.
function isGoldenFixture(relPath) {
  const base = relPath.split(/[/\\]/).pop();
  return (
    base.startsWith('GOLDEN.') ||
    base.endsWith('.golden.json') ||
    relPath.includes('/golden/') ||
    relPath.includes('\\golden\\')
  );
}

const args = process.argv.slice(2);
const remote = args.includes('--remote');
const targets = args.filter((a) => !a.startsWith('--'));
const here = dirname(dirname(fileURLToPath(import.meta.url)));
const repos = targets.length ? targets : [here];

async function loadValidHashes() {
  let text;
  if (remote) {
    const resp = await fetch(REMOTE_INDEX);
    if (!resp.ok) {
      throw new Error(`Could not fetch ${REMOTE_INDEX}: HTTP ${resp.status}`);
    }
    text = await resp.text();
  } else {
    text = await readFile(process.env.CODEC_MAPS_INDEX ?? join(here, 'index.json'), 'utf-8');
  }
  if (!text.trim()) {
    throw new Error(
      'The map index is empty. That is the zero-byte-index failure this ' +
        'check exists to prevent; run: node scripts/build-index.mjs',
    );
  }
  const index = JSON.parse(text);
  if (!Array.isArray(index.maps) || index.maps.length === 0) {
    throw new Error('The map index carries no maps.');
  }
  return new Set(index.maps.map((m) => m.hash.split(':')[1]));
}

const valid = await loadValidHashes();
const findings = [];

for (const repo of repos) {
  let files;
  try {
    files = execFileSync('git', ['-C', repo, 'ls-files'], { encoding: 'utf-8' })
      .split('\n')
      .filter(Boolean);
  } catch {
    console.error(`skipping ${repo}: not a git checkout`);
    continue;
  }

  for (const rel of files) {
    if (!TEXT_EXT.test(rel)) continue;
    if (rel.includes('node_modules') || rel.includes('/results/')) continue;
    // Golden fixtures are reference corpora, not documents that pin a digest.
    // They also contain adversarial strings on purpose, and one of them is a
    // 64-character run of the letter a, which matches a hex-digest pattern
    // exactly. Scanning them produces a false failure and teaches the reader
    // to distrust this check.
    if (isGoldenFixture(rel)) continue;

    let text;
    try {
      text = await readFile(join(repo, rel), 'utf-8');
    } catch {
      continue;
    }
    // Prose and code want different rules. A digest written in documentation
    // is a pin, and a reader will copy it, so every one is checked. A digest
    // in source is usually a test fixture, such as the sha256 of the empty
    // string, so only files that name the registry are checked there.
    //
    // The old rule applied the narrow test everywhere and missed six live
    // stale digests across the website docs, because those pages quote a hash
    // without naming the repository it came from. A guard that reports OK
    // while the defect still ships is worse than no guard.
    const isProse = /\.(md|mdx)$/.test(rel);
    if (!isProse && !text.includes('codec-maps')) continue;
    if (isProse && !text.includes('codec-maps') && !/sha256[:-][0-9a-f]{12}/.test(text)) continue;

    for (const line of text.split('\n')) {
      // A container image digest is written `image@sha256:<hex>` and names an
      // image rather than a map. The `@` is what distinguishes it, and no map
      // pin is ever written that way.
      const withoutImageDigests = line.replace(/@sha256:[0-9a-f]{64}/g, '@sha256:IMAGE');
      for (const hex of withoutImageDigests.match(HEX64) ?? []) {
        if (valid.has(hex)) continue;
        if (ALLOW.some(([prefix]) => hex.startsWith(prefix))) continue;
        findings.push({ file: `${repo}/${rel}`, hex, line: line.trim().slice(0, 100) });
      }
    }
  }
}

if (findings.length === 0) {
  console.log(
    `doc-hash guard OK: every pinned digest matches one of ${valid.size} published maps.`,
  );
  process.exit(0);
}

console.error(`doc-hash guard FAILED: ${findings.length} pinned digests match no published map.\n`);
for (const f of findings) {
  console.error(`  ${f.file}`);
  console.error(`    ${f.hex}`);
  console.error(`    ${f.line}\n`);
}
console.error(
  'Each of these will make @codecai/web loadMap() throw ' +
    'TokenizerMapHashMismatchError. Update the pin from index.json, or add a ' +
    'reasoned entry to the ALLOW list if the digest is not a map hash.',
);
process.exit(1);
