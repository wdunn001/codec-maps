#!/usr/bin/env python3
"""Regression tests for prose-lint.py and prose-gate.py.

Four fixes landed in these two tools with no test coverage. Each one is the
kind of defect that is dangerous precisely because wrong output still looks
like output. A finding got reported at the wrong line. A cleaned file grew
by an order of magnitude. A crash only showed up on a Windows console. A
classifier rule could silently stop blocking. This file proves each fix
with a test built to fail against the old behaviour.

It also guards a separate risk that is not a bug in the tool itself.
prose-lint.py exists as eight hand-copied files, one per repository. A fix
applied to the canonical copy can be forgotten in a vendored one. That repo
then keeps linting against the old, broken rules with nothing to say so.
The drift test below hashes every vendored copy against the canonical one
and fails on a mismatch.

Finally it covers one fix from an unrelated project: codec_frame.py's
rejection of a signed array.array typecode. That fix had only been checked
by hand before this file.

Run with:
    python -m pytest scripts/test_prose_tools.py -v
"""

from __future__ import annotations

import array
import hashlib
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
LINT = HERE / "prose-lint.py"
GATE = HERE / "prose-gate.py"

FINDING_RE = re.compile(r"^(?P<path>.+):(?P<line>\d+): (?P<label>[a-z-]+)$")


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# prose-lint.py is safe to import directly. Its side effects at import time
# are limited to reconfiguring stdout/stderr encoding. Its CLI body sits
# behind an `if __name__ == "__main__":` guard.
prose_lint = _load_module(LINT, "prose_lint_under_test")


def run_lint(path: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(LINT), str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def run_gate(*paths: Path) -> subprocess.CompletedProcess:
    # prose-gate.py runs its CLI body at module import time. It has no
    # __main__ guard. It can only be exercised as a subprocess, never
    # imported.
    #
    # The env below forces the exact legacy-Windows condition the fix
    # targets: interpreter UTF-8 mode off, legacy console stdio. Under that
    # condition the gate's own default text encoding falls back to the ANSI
    # codepage (cp1252), unless the fix's own env and encoding overrides
    # take effect. This dev machine already defaults to a UTF-8-capable
    # codepage. Forcing the legacy condition here is what makes the test
    # exercise the actual failure the fix addresses. Without it a
    # regression would go undetected. Forcing it this way did catch a real
    # regression during development; see the red/green proof in the task
    # report.
    env = dict(os.environ)
    env.pop("PYTHONIOENCODING", None)
    env["PYTHONUTF8"] = "0"
    env["PYTHONLEGACYWINDOWSSTDIO"] = "1"
    return subprocess.run(
        [sys.executable, "-X", "utf8=0", str(GATE), *[str(p) for p in paths]],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )


def parse_findings(stdout: str):
    """Pull (path, line, label) triples out of prose-lint.py's output."""
    findings = []
    for line in stdout.splitlines():
        m = FINDING_RE.match(line)
        if m:
            findings.append((m["path"], int(m["line"]), m["label"]))
    return findings


# ---------------------------------------------------------------------------
# Fix 1: a multi-line fence must not collapse the line counter.
# ---------------------------------------------------------------------------


def test_fence_does_not_collapse_line_numbers(tmp_path):
    """strip_uninteresting must blank a fenced block without eating its
    newlines.

    The bug: the blank helper replaced an entire regex match, newlines
    included, with spaces. A multi-line fence then read back as a single
    line. The line counter stopped advancing at that point. Every finding
    after the first fence in a file was reported at the wrong line.
    Measured on a real file: findings at true lines 262, 264, 269 and 270
    were reported as 112, 114, 118 and 119, a flat offset of 150 lines, the
    exact length of the fence that had collapsed ahead of them.

    The fence here is 40 lines long, long enough that an off-by-a-little
    bug could not be mistaken for the fix actually working.
    """
    lines = ["# doc", "```"]
    lines.extend(f"filler code line {i}" for i in range(40))
    lines.append("```")
    lines.append("")
    violation_line = len(lines) + 1
    lines.append("This sentence has a bad em-dash — right here.")
    text = "\n".join(lines) + "\n"

    path = tmp_path / "doc.md"
    path.write_text(text, encoding="utf-8")

    result = run_lint(path)
    findings = parse_findings(result.stdout)

    assert (str(path), violation_line, "dash-glyph") in findings, (
        f"expected dash-glyph at line {violation_line}, got: {findings}\n"
        f"stdout:\n{result.stdout}"
    )


# ---------------------------------------------------------------------------
# Fix 2: blanking a markdown bullet must not use an absolute offset.
# ---------------------------------------------------------------------------


def test_bullet_blanking_preserves_length(tmp_path):
    """strip_uninteresting must blank a list bullet with a length-preserving
    run of spaces.

    The bug: the bullet rule replaced a match with ' ' * m.end(), the
    absolute offset of the match's end in the whole document. The match's
    own length was never used. Each bullet therefore inserted one space per
    character that preceded it in the file. The cleaned text grew without
    bound as bullets appeared deeper into the document. One real file grew
    from 10,084 characters to 105,013.

    Length preservation is the invariant every reported offset in this tool
    depends on. This test asserts that invariant directly. The bullets are
    pushed well into the file, after 50 filler paragraphs. Testing only
    near the top would mask an absolute-offset bug, since m.end() and the
    match length are close together there.
    """
    lines = ["# doc", ""]
    lines.extend(f"Paragraph {i} with some ordinary prose in it." for i in range(50))
    lines.extend(f"- bullet item number {i} with a little text" for i in range(200))
    text = "\n".join(lines) + "\n"

    cleaned = prose_lint.strip_uninteresting(text, True)

    assert len(cleaned) == len(text)


# ---------------------------------------------------------------------------
# Fix 3: the gate must survive non-ASCII on both ends of its subprocess pipe.
# ---------------------------------------------------------------------------


def test_gate_handles_non_ascii_over_the_pipe(tmp_path):
    """prose-gate.py must not crash on non-ASCII findings.

    Two separate bugs, both now fixed. First, the pipe from the linter
    subprocess decoded as cp1252 on a default Windows console. It raised
    UnicodeDecodeError on the first byte outside that range. That left
    proc.stdout unusable. The gate crashed before it could report anything.
    Second, printing a finding that itself contained a non-ASCII character
    crashed the gate's own stdout, separately from the pipe.

    This must run the gate as a real subprocess. An in-process call would
    never route data through the pipe this bug lived in.

    The non-ASCII characters have to land inside a reported finding's
    context snippet. That is the only place they reach prose-lint.py's
    stdout at all. Otherwise the pipe this test exercises never actually
    carries them. They are placed right next to the planted em dash for
    that reason.
    """
    text = (
        "# doc\n\n"
        "This uses an arrow → and curly quotes “right here”, CJK 漢字, "
        "and an emoji \U0001F600, all sitting beside a bad em dash — "
        "right here, so it should trip the linter, too.\n"
    )
    path = tmp_path / "doc.md"
    path.write_text(text, encoding="utf-8")

    result = run_gate(path)

    for bad in ("Traceback", "UnicodeDecodeError", "UnicodeEncodeError", "AttributeError"):
        assert bad not in result.stderr, result.stderr
        assert bad not in result.stdout, result.stdout
    assert result.returncode == 1
    assert "prose gate FAILED" in result.stdout
    assert "dash-glyph" in result.stdout


# ---------------------------------------------------------------------------
# Fix 4: the gate's blocking / advisory classifier.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label, doc",
    [
        ("dash-glyph", "# doc\n\nThis line has a bad em dash — right in it.\n"),
        ("this-not-that", "# doc\n\nThe answer is speed, not perfection, plain and simple.\n"),
        ("count-predicate", "# doc\n\nThree rules apply before you ship.\n"),
        ("clause-join-so", "# doc\n\nThe tests were flaky, so we rewrote every one of them.\n"),
        ("clause-join-which", "# doc\n\nThe service crashed, which nobody expected today.\n"),
        ("clause-join-because", "# doc\n\nThe build failed, because the cache had gone stale.\n"),
    ],
)
def test_gate_blocks_every_no_exception_rule(tmp_path, label, doc):
    """Each rule with no serial-list reading must actually block the gate.

    dash-glyph, this-not-that, and count-predicate block unconditionally.
    clause-join blocks only when joined with ", so", ", which", or
    ", because", the three forms with no serial-list reading.
    """
    path = tmp_path / "doc.md"
    path.write_text(doc, encoding="utf-8")

    result = run_gate(path)

    assert result.returncode == 1, (label, result.stdout, result.stderr)
    assert "prose gate FAILED" in result.stdout, (label, result.stdout)


def test_gate_allows_genuine_serial_list(tmp_path):
    """A serial list of three or more items joined with ", and" is the one
    permitted reading of clause-join. It must pass the gate outright, with
    exit code 0 checked directly. Checking only for the absence of the
    word "FAILED" would not be a strong enough assertion.
    """
    doc = "# doc\n\nThe kit includes a hammer, a wrench, a screwdriver, and a level.\n"
    path = tmp_path / "doc.md"
    path.write_text(doc, encoding="utf-8")

    result = run_gate(path)

    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "prose gate OK" in result.stdout
    assert "1 advisory" in result.stdout
    assert "prose gate FAILED" not in result.stdout


# ---------------------------------------------------------------------------
# Vendored-copy drift.
# ---------------------------------------------------------------------------

CANONICAL_LINT = Path.home() / ".claude" / "bin" / "prose-lint.py"
DEV_ROOT = Path.home() / "dev" / "codecai"

VENDORED_REPOS = [
    "Codec",
    "codec-maps",
    "codec-supervisor",
    "codec-web-example",
    "codec-website",
    "declouder",
    "Legion-server-bridge",
    "Unstable-legion",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.skipif(
    not (CANONICAL_LINT.is_file() and DEV_ROOT.is_dir()),
    reason="canonical ~/.claude/bin/prose-lint.py or the sibling codecai "
    "repos are not present in this environment. Expected in CI: it checks "
    "out only this one repo.",
)
def test_vendored_prose_lint_matches_canonical():
    """Every vendored copy of prose-lint.py must be byte-identical to the
    canonical copy at ~/.claude/bin/prose-lint.py.

    The tool is hand-copied into eight repositories. It is not installed
    from one place. A fix applied to the canonical copy can be forgotten in
    a vendored one. That repo then keeps linting against the old rules with
    nothing to say so.
    """
    canonical_hash = _sha256(CANONICAL_LINT)
    missing = []
    stale = []
    for repo in VENDORED_REPOS:
        vendored = DEV_ROOT / repo / "scripts" / "prose-lint.py"
        if not vendored.is_file():
            missing.append(str(vendored))
            continue
        if _sha256(vendored) != canonical_hash:
            stale.append(str(vendored))
    assert not missing, f"vendored prose-lint.py missing: {missing}"
    assert not stale, f"vendored prose-lint.py drifted from canonical: {stale}"


@pytest.mark.skipif(
    not DEV_ROOT.is_dir(),
    reason="sibling codecai repos are not present in this environment",
)
def test_vendored_prose_gate_copies_match_each_other():
    """prose-gate.py has no canonical copy outside these repos to hash
    against. This checks the eight vendored copies against each other
    instead. The same hand-copy drift risk applies to it as to
    prose-lint.py.
    """
    hashes = {}
    for repo in VENDORED_REPOS:
        vendored = DEV_ROOT / repo / "scripts" / "prose-gate.py"
        if vendored.is_file():
            hashes[repo] = _sha256(vendored)
    if len(hashes) < 2:
        pytest.skip("fewer than two vendored prose-gate.py copies found")
    reference_repo, reference_hash = next(iter(hashes.items()))
    mismatched = {r: h for r, h in hashes.items() if h != reference_hash}
    assert not mismatched, (
        f"prose-gate.py copies drifted from {reference_repo}: {sorted(mismatched)}"
    )


# ---------------------------------------------------------------------------
# codec_frame.py: a signed array.array typecode must be rejected outright.
# ---------------------------------------------------------------------------

CODEC_FRAME = (
    Path.home()
    / "dev"
    / "codecai"
    / "_rebase"
    / "sglang"
    / "python"
    / "sglang"
    / "srt"
    / "entrypoints"
    / "codec_frame.py"
)


@pytest.mark.skipif(
    not CODEC_FRAME.is_file(),
    reason="_rebase/sglang checkout not present in this environment",
)
def test_codec_frame_rejects_signed_array_typecode():
    """encode_protobuf must reject a signed array.array typecode outright.
    It must raise TypeError before it ever inspects the individual
    elements.

    _normalise_ids_to_list checks the typecode first. Anything other than
    B/H/I/L/Q, the unsigned codes, raises TypeError immediately. This is
    consistent with the same function's existing `raise TypeError` for a
    wholly unsupported ids type. Rejection happens at the type and shape
    boundary, before any value is scanned for being negative. Passing a
    signed array whose values are all non-negative must still raise. That
    is the assertion that actually distinguishes this behaviour from a
    value-scanning approach that would let it through.
    """
    mod = _load_module(CODEC_FRAME, "codec_frame_under_test")

    all_positive = array.array("i", [1, 2, 3])  # signed typecode, no negative values
    with pytest.raises(TypeError):
        mod.encode_protobuf(all_positive, done=True)

    with_negative = array.array("i", [1, 2, -3])  # signed typecode, negative value
    with pytest.raises(TypeError):
        mod.encode_protobuf(with_negative, done=True)

    # Positive control: an unsigned typecode must still work.
    unsigned = array.array("I", [1, 2, 3])
    out = mod.encode_protobuf(unsigned, done=True)
    assert isinstance(out, bytes)
    assert len(out) > 4
