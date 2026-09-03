#!/usr/bin/env python3
"""
gen-golden-qwen3.py: regenerate maps/qwen/golden/qwen3.json, the
ground-truth (text, ids) corpus for the qwen/qwen3 Codec map. Uses the
HuggingFace `tokenizers` library against the live Qwen/Qwen3-8B
tokenizer.json, the same reference the map itself was converted from.

Usage:
  pip install tokenizers
  python maps/qwen/gen-golden-qwen3.py

The corpus is the same base stress-test list used for qwen2's golden
fixture (see Codec/packages/bench/scripts/gen-golden-ids.py). It adds
cases specific to Qwen3: the reasoning markers <think>/</think> and the
tool-result markers <tool_response>/</tool_response>. Qwen3 added these
markers relative to Qwen2.5. Each marker appears bare and embedded in
surrounding text. That exercises the special-token pre-scan directly.
A pass here cannot be a lucky BPE accident.

Empirical finding this fixture exists to protect: Qwen3's base vocab and
BPE merges are byte-identical to Qwen2.5's, verified against the live
tokenizer.json for both. That similarity makes it easy to assume
aliasing Qwen3 to qwen/qwen2 is safe. It is not safe. Qwen3 adds four
special tokens: <tool_response>, </tool_response>, <think>, </think>,
IDs 151665-151668. None of those four IDs exist in qwen/qwen2's vocab.
That vocab tops out at 151664. Decoding those IDs through the qwen2 map
produces U+FFFD replacement characters. The reasoning and tool-result
markers vanish. That is a silent failure in exactly the place a
tool-calling or thinking-aware client needs correctness most.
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

HF_MODEL = "Qwen/Qwen3-8B"
OUT_PATH = Path(__file__).parent / "golden" / "qwen3.json"

# Same base corpus as Codec/packages/bench/scripts/gen-golden-ids.py's
# TEST_CORPUS (that file lives in a different repo/package and is not
# touched here; kept in sync by hand).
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

# Qwen3-specific: every marker named in the map's special_tokens (the
# reasoning pair, the tool-call pair, the tool-result pair, plus the
# chat/FIM delimiters carried over from Qwen2.5), bare and embedded in
# realistic surrounding text.
QWEN3_SPECIAL_CASES = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<think>\nLet me work through this step by step.\n</think>\n\nThe answer is 4.",
    "<|im_start|>user\nWhat's 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n2+2=4\n</think>\n\nIt's 4.<|im_end|>",
    '<tool_call>\n{"name": "get_weather", "arguments": {"location": "NYC"}}\n</tool_call>',
    "<tool_response>\n{\"temperature\": 72, \"unit\": \"F\"}\n</tool_response>",
    "before<think>middle</think>after",
    "<think></think>",
    "<tool_call></tool_call>",
]


def main() -> int:
    print(f"loading tokenizer for {HF_MODEL}...", file=sys.stderr)
    tok = Tokenizer.from_pretrained(HF_MODEL)

    corpus = BASE_CORPUS + QWEN3_SPECIAL_CASES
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
