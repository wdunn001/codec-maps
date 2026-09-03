#!/usr/bin/env python3
"""
gen-golden-qwen2-original.py: regenerate maps/qwen/golden/qwen2-original.json,
the ground-truth (text, ids) corpus for the qwen/qwen2-original Codec map.
Uses the HuggingFace `tokenizers` library against the live Qwen/Qwen2-7B-Instruct
tokenizer.json, the same reference the map itself was converted from.

Usage:
  pip install tokenizers
  python maps/qwen/gen-golden-qwen2-original.py

Why this map exists, separately from qwen/qwen2: this repo's qwen/qwen2 map
was actually converted from Qwen2.5-7B-Instruct, not from a real Qwen2
release. Qwen2.5 added 19 vision/object-ref tokens (<|object_ref_start|>,
<|box_start|>, <|quad_start|>, etc, ids 151646-151664) that plain Qwen2
never had. Three aliases -- Qwen/Qwen2-7B, Qwen/Qwen2-7B-Instruct, and
Qwen/Qwen2-72B-Instruct -- pointed at qwen/qwen2 and diverged from it on
exactly those 19 entries (scripts/check-aliases.mjs --all, 2026-09-01).
This map and its golden fixture are qwen/qwen2-original: built straight
from Qwen2-7B-Instruct's own tokenizer.json, carrying only the 3 real
added tokens (<|endoftext|>, <|im_start|>, <|im_end|>) and none of the
Qwen2.5 vision vocabulary.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    from tokenizers import Tokenizer
except ImportError:
    sys.stderr.write("error: `tokenizers` not installed. Run: pip install tokenizers\n")
    sys.exit(1)

HF_MODEL = "Qwen/Qwen2-7B-Instruct"
OUT_PATH = Path(__file__).parent / "golden" / "qwen2-original.json"

# Same base corpus used for qwen3's golden fixture (maps/qwen/gen-golden-qwen3.py).
BASE_CORPUS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "1 + 1 = 2",
    "Multiple   spaces   between   words.",
    "Tabs\tand\tnewlines\nlive\nhere",
    "",
    " ",
    "  leading and trailing  ",
    "def add(a, b):\n    return a + b",
    "const x = arr.map((n) => n * 2);",
    "SELECT * FROM users WHERE id = 42;",
    "import { foo } from 'bar';",
    "if __name__ == '__main__':\n    main()",
    "!@#$%^&*()_+-=[]{}|;':\",./<>?`~",
    "...what?!?! \"He said it.\"",
    "Café résumé naïve façade",
    "日本語のテキスト",
    "한국어 텍스트",
    "你好,世界",
    "Привет, мир",
    "مرحبا بالعالم",
    "שלום עולם",
    "🚀 launch",
    "🎉🎊✨ party time",
    "Family: 👨‍👩‍👧‍👦",
    "Skin tones: 👋🏽 hello",
    "Explain the second law of thermodynamics in one sentence.",
    "Write a Python function that returns the nth Fibonacci number.",
    "Translate 'good morning' to Japanese, French, and Arabic.",
    "Summarize this article: ...",
    "AAAAAAAAAA",
    "abcabcabcabcabc",
    "the the the the the",
    "Q: What's 2+2?\nA: 4: easy! 🎯",
    "TODO(user): fix #1234 before 2026-05-06",
]

# Qwen2-specific: the 3 real special tokens, bare and embedded in a
# realistic ChatML turn. Also probe (and expect to fail to round-trip as
# specials) two of the vision markers Qwen2.5 added, so a regression that
# accidentally widens this map back toward Qwen2.5's vocabulary would show
# up as a golden-file diff instead of silently passing.
QWEN2_SPECIAL_CASES = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|im_start|>user\nWhat's 2+2?<|im_end|>\n<|im_start|>assistant\nIt's 4.<|im_end|>",
    "before<|im_start|>middle<|im_end|>after",
    "<|object_ref_start|>",  # Qwen2.5-only; must NOT resolve as a single special here
    "<|box_start|>",  # Qwen2.5-only; must NOT resolve as a single special here
]


def main() -> int:
    print(f"loading tokenizer for {HF_MODEL}...", file=sys.stderr)
    tok = Tokenizer.from_pretrained(HF_MODEL)

    corpus = BASE_CORPUS + QWEN2_SPECIAL_CASES
    samples = []
    for text in corpus:
        ids = tok.encode(text, add_special_tokens=False).ids
        samples.append({"text": text, "ids": ids})

    out = {
        "model": HF_MODEL,
        "tokenizer_lib": "huggingface/tokenizers",
        "add_special_tokens": False,
        "samples": samples,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(samples)} samples to {OUT_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
