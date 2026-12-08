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

## Running
```
conda activate dialogue-orch
python eval/run_eval.py --set dev                 # parallel (default)
python eval/run_eval.py --set dev --sequential    # one model after the other
python eval/run_eval.py --set dev --limit 3       # smoke run (dev only; results not committed)
python eval/run_eval.py --set test                # once, with prompts and code committed
python eval/run_eval.py --summarize eval/results/<file>.jsonl   # rebuild a summary
```
Output: `results/<date>-<set>[-sequential].jsonl` (a meta line with model digests, prompt version and hash, seed,
git commit and data checksum, then one line per question with every attempt) and `...-summary.md`.
Interrupted runs continue from `.partial.jsonl` when the same command is rerun, but only if the configuration
is unchanged. The test command refuses to run with uncommitted changes, with `--limit`, or a second time
without `--rerun-reason`.

Latency is model compute excluding model-load time. Models are unloaded after every call because Ollama's prompt
cache otherwise makes a reply depend on the previous question (see `orchestrator/config.py`).

## Prompt tuning (dev set only, before the test run)
All numbers are from the 20 dev questions (GSM8K train split, so these models may have seen them, and accuracy is
near the ceiling). Every run used the same models, seed 42, temperature 0 and parallel mode.

| Version | Results file | System | Llama alone | Qwen alone | `Final answer:` line (Llama / Qwen) | Debates fixed / broke vs fallback |
|---|---|---|---|---|---|---|
| **v0 (frozen)** | `2026-12-08-dev.jsonl` | **20/20** | 20/20 | 18/20 | 78.3% / 95.7% | 0 / 0 |
| v1 | `2026-12-08-dev-run2.jsonl` | 17/20 | 17/20 | 19/20 | 100% / 100% | 0 / 0 |
| v2 | `2026-12-08-dev-run3.jsonl` | 19/20 | 20/20 | 18/20 | 78.3% / 95.7% | 0 / 1 |

`2026-12-08-dev-sequential.jsonl` is v0 in sequential mode: identical replies, same accuracy.

- **v1** moved the format rule from the system message to the end of the user message, asked the model to "show
  each calculation", and told debaters "Do not change your answer unless you find a concrete error in your own
  steps." Format following became perfect, but Llama's round-0 accuracy fell.
- **v2** kept v0's solve prompt (round 0 was then identical to v0 on all 20 questions) and changed only debate:
  "First, solve the problem again yourself from the start, step by step, showing every calculation ... A reply
  with only a final answer is not enough," with the format rule last. On gsm-train-1828 Llama dropped its correct
  answer and both models agreed on a wrong one.
- In every version Qwen sometimes answered a debate round with only `Final answer: X` (8-9 tokens) and switched
  to the other model's answer; no prompt wording stopped this.
- **Rule fixed before the v2 run:** freeze the version with the highest dev system accuracy, with format
  following breaking a tie. That is v0. None of these differences is statistically significant at n = 20.
- Missing `Final answer:` lines are handled by the last-number fallback in `orchestrator/extract.py`; all six v0
  cases were checked by hand and extracted the intended number.

## Test run log
- **2026-12-08, attempt 1 (aborted, no results):** on the first test question Llama got stuck repeating itself
  and generated ~20,000 tokens in 49 minutes without finishing, because no reply-length limit was set (Ollama
  keeps generating by discarding the oldest context). The run was stopped before any question was recorded, so
  no test answers were seen. Fix: `num_predict` = 2048 in `MODEL_OPTIONS` (`config.MAX_TOKENS`). That is 3x the
  longest dev reply (681 tokens), so the frozen dev results and prompts are unaffected. Replies that hit the cap are
  flagged (`truncated`), scored on what they contain, and counted in the summary's "Hit token cap" column.
- **2026-12-08, attempt 2 (the reported run):** `python eval/run_eval.py --set test` at commit `9640d3c`. The
  process was stopped three times by the host for low system memory (after 30, 59 and 98 questions) and resumed
  with the same command each time; the runner checks that the configuration is unchanged before resuming. Models
  are unloaded after every call, so a resume does not change any reply. Results:
  `results/2026-12-08-test.jsonl`. Hand audit of extraction: see the main README.
