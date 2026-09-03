#!/usr/bin/env python3
"""
gen-golden-phi-4-mini.py: regenerate maps/microsoft/golden/phi-4-mini.json,
the ground-truth (text, ids) corpus for the microsoft/phi-4-mini Codec map.
Uses the HuggingFace `tokenizers` library against the live
microsoft/phi-4-mini-instruct tokenizer.json, the same reference the map
itself was converted from.

Usage:
  pip install tokenizers
  python maps/microsoft/gen-golden-phi-4-mini.py

Why this map exists: microsoft/phi-4-mini-instruct used to alias to
microsoft/phi-4 in aliases.json. That map is real but belongs to a
different model: 100,352 tokens against phi-4-mini's actual 200,029, with
an entirely different merge list (scripts/check-aliases.mjs --all,
2026-09-01). This map is converted directly from
microsoft/phi-4-mini-instruct's own tokenizer.json.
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

HF_MODEL = "microsoft/phi-4-mini-instruct"
OUT_PATH = Path(__file__).parent / "golden" / "phi-4-mini.json"

# Same base corpus used for qwen3 / qwen2-original's golden fixtures.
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

# phi-4-mini-specific: every marker named in the map's special_tokens (chat
# roles + the tool-call/tool-response pair), bare and embedded in realistic
# surrounding text. Exercises the special-token pre-scan directly, the same
# way QWEN3_SPECIAL_CASES does for qwen/qwen3.
PHI4_MINI_SPECIAL_CASES = [
    "<|endoftext|>",
    "<|endofprompt|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<|tool|>",
    "<|/tool|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_response|>",
    "<|tag|>",
    "<|system|>You are a helpful assistant.<|end|><|user|>What's 2+2?<|end|><|assistant|>",
    '<|tool_call|>{"name": "get_weather", "arguments": {"location": "NYC"}}<|/tool_call|>',
    "before<|tool_call|>middle<|/tool_call|>after",
]


def main() -> int:
    print(f"loading tokenizer for {HF_MODEL}...", file=sys.stderr)
    tok = Tokenizer.from_pretrained(HF_MODEL)

    corpus = BASE_CORPUS + PHI4_MINI_SPECIAL_CASES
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
