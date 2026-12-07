# Evaluation setup

## Environment
- Python 3.11 (conda env `dialogue-orch`), packages pinned in `requirements.txt`
- Ollama Python client 0.6.5, server at `http://localhost:11434`
- Hardware: CPU only (Ryzen 5 5500U, 16 GB RAM)

## Models (from `ollama list`, recorded 2026-12-07)

| Role | Name:tag | ID | Size |
|---|---|---|---|
| Model A | `llama3.2:3b` | `a80c4f17acd5` | 2.0 GB |
| Model B | `qwen2.5:3b` | `357c53fb659c` | 1.9 GB |

All solver/eval calls use `temperature=0, seed=42` (`orchestrator/config.py`).

## Data
GSM8K from [`openai/grade-school-math`](https://github.com/openai/grade-school-math) (MIT licence),
pinned to commit `3101c7d5072418e28b9008a6636bde82a006892c`. Rebuild with `python eval/prepare_data.py`. The
script verifies the source checksums and refuses to overwrite a set that differs.

| Set | Source split | Size | Sampling | SHA-256 of output |
|---|---|---|---|---|
| `data/test.jsonl` | test (1,319 rows) | 100 | `random.Random(42).sample` | `1d2de440fcfa756abb1bc37f1eaa0512e87bc20e0963cc6ad74c9ea3e2d12f3b` |
| `data/dev.jsonl` | train (7,473 rows) | 20 | `random.Random(42).sample` | `f4d610df6a65fc3d0c4de5e4351b03ad260ce2b2c11509a0c9b741d7081f115f` |

Source file checksums: test `3730d312…c39d14`, train `17f347dc…813465` (full values in `prepare_data.py`).

Record format: `{"id": "gsm-test-0412", "question": "...", "answer": "1250"}`. The id keeps the original GSM8K row
index, and `answer` is the integer after `####` with commas removed.

**Rules:** prompts are tuned only on `dev.jsonl`. The test set was committed before any model ran on it, and it is run
once on frozen prompts.
