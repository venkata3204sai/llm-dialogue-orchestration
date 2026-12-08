# LLM Dialogue Orchestration

<p align="left"> <a href="LICENSE"> <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"> </a> <img src="https://img.shields.io/badge/Python-3.11-blue.svg" alt="Python Version"> <img src="https://img.shields.io/badge/LLM-Ollama-orange.svg" alt="Ollama"> <img src="https://img.shields.io/badge/Models-llama3.2%20%7C%20qwen2.5-green.svg" alt="Models"> </p>

Two small local LLMs (`llama3.2:3b` and `qwen2.5:3b`, via Ollama, CPU only) solve GSM8K maths word problems in
parallel. If their final numbers differ, they see each other's solution and debate for up to 2 rounds; if they
still disagree, a fallback model's answer is used. A reproducible evaluation measures whether this beats each
model alone, and at what latency cost.

**Result (100 held-out GSM8K test questions, one run on frozen prompts):** the debate system did **not** beat the
best single model: 81% vs 83% for Llama alone (McNemar p = 0.77, not significant), at about 4.5x the mean
latency. Debate fixed 5 answers and broke 7. The useful signal is **agreement**: when the two models agreed at
the first attempt (72 of 100 questions) they were right 97.2% of the time, so disagreement is a cheap way to flag
answers that need checking.

------------------------------------------------------------------------

## How it works

```
question --> Llama --+                       agree --> answer
                     +--> compare final numbers
question --> Qwen  --+                       disagree --> debate round 1 --> agree? --> answer
                                                          debate round 2 --> agree? --> answer
                                                          still disagree --> fallback model's last answer
```

- **Solve (round 0):** both models answer independently, in two threads. At temperature 0 this is also each
  model's "alone" baseline, so no extra calls are needed to measure it.
- **Answer extraction** (`orchestrator/extract.py`): the number after the last `Final answer:` line; if a model
  leaves that line out, the last number in its reply. Answers are compared as decimals (`7` equals `7.00`).
- **Debate** (`orchestrator/debate.py`): each model gets the problem, its own solution and the other one, with a
  neutral instruction to find the error, "it may be your own". Both rounds are symmetric and run in parallel.
- **Fallback:** Llama, chosen because it was more accurate on the dev set (20/20 vs 18/20), before the test run.
- **Reproducibility:** `temperature 0`, `seed 42`, replies capped at 2048 tokens, and each model is unloaded
  after every call. Ollama's prompt cache otherwise made a reply depend on the previous question; with unloading,
  parallel and sequential runs gave identical replies on all 20 dev questions.

## Results

Test set: 100 questions sampled with seed 42 from the GSM8K test split (pinned commit; see `eval/README.md`),
committed before any model saw them, run once on prompts frozen on a separate 20-question dev set.

Command: `python eval/run_eval.py --set test` at commit `9640d3c`. Results: `eval/results/2026-12-08-test.jsonl`,
summary: `eval/results/2026-12-08-test-summary.md`.

| Setup | Accuracy | 95% CI (Wilson) | Mean latency | p95 latency |
|---|---|---|---|---|
| Llama 3.2 3B alone | 83.0% (83/100) | 74.5-89.1% | 16.8 s | 28.5 s |
| Qwen 2.5 3B alone | 81.0% (81/100) | 72.2-87.5% | 18.6 s | 34.1 s |
| **Debate system** | **81.0% (81/100)** | 72.2-87.5% | 76.3 s | 332.8 s |
| Agreement only (abstain on disagreement) | 97.2% (70/72), answers 72% | 90.4-99.2% | 20.1 s | 36.8 s |
| Oracle: either model right (upper bound) | 94.0% (94/100) | 87.5-97.2% | - | - |

Latency is model compute per question on a Ryzen 5 5500U laptop CPU, excluding model-load time. Both models
share the CPU, so the single-model latencies are higher than a truly solo run. Questions with agreement took 18.7 s
on average; questions that went to debate took 224.6 s.

**Significance:** against Llama alone, the system was right on 5 questions where Llama was wrong, and wrong on 7
where Llama was right. Exact McNemar p = 0.774: no evidence that debate helps or hurts at n = 100.

### What happened in the debates
- **28 of 100** questions had different answers at round 0. In those, Llama was right 13 times and Qwen 11 times,
  so a correct answer was usually on the table. The system ended right on 11 of the 28.
- **Copying instead of checking:** 27 of Qwen's 48 debate replies were 12 tokens or fewer, usually just
  `Final answer: X`, often switching to the other model's number with no working.
- **Runaway loops:** 12 of Llama's 148 replies (8%) hit the 2048-token cap, all in debate rounds, repeating the
  same lines. In 5 of the 13 questions decided by the fallback, Llama's last reply was such a loop, and its
  truncated number became the system's answer. Only 3 of the 13 fallback decisions were correct.
- **Agreeing on a wrong answer:** 7 questions ended with both models agreeing on a wrong answer after debate
  (2 more agreed wrongly at round 0).

Two excerpts (verbatim, shortened with "..."):

> **gsm-test-0563** (correct: 12). Llama said 12, Qwen 1.20. In round 1 they swapped answers. Qwen, now
> defending 12, wrote: "...but incorrectly calculates the total cost as $12 instead of $12. The correct cost is
> $12...". In round 2 Llama looped until the token cap ("...The correct calculation is that James needs 2"), Qwen
> replied only "Final answer: 1.20", and the fallback took **2** from Llama's cut-off text. Llama alone was right.

> **gsm-test-0093** (correct: 36). Qwen was right at round 0, then argued itself out of it in round 1 ("Gerald's
> original time is not 40 seconds ... 36 * 1.1 = 39.6"). Llama's round 2 called a step "incorrect", repeated
> the 39.6 calculation, said "This is correct. The final answer is indeed 36", and Qwen replied "Final answer:
> 36". The system was right, through a self-contradictory argument rather than a check.

### Hand audit of answer extraction
I checked all 26 test replies scored with the last-number fallback (no `Final answer:` line). Two were scoring
errors, not reasoning errors: Llama's round-0 replies to gsm-test-1300 ("...he makes 30 * 4 = $120 in 2 weeks.",
scored as 2) and gsm-test-0505 ("...1600 popsicle sticks with the 2 x 8 lumber.", scored as 8). Debate then
"fixed" both, so **2 of the 5 fixes repaired a formatting failure**. The official numbers above are left exactly
as the frozen run scored them; counted by hand, Llama alone would be 85/100. Of the other 24, 9 were scored
correctly as right, 1 was a genuinely wrong answer, and 14 were cut-off loops with no answer to recover.

### Prompt tuning (dev set only)
Two revisions were tried on the 20 dev questions and both scored lower, so the first version was kept. Details,
the exact wording and all dev results are in `eval/README.md`. Dev questions come from the GSM8K train split, so
these models have probably seen them; dev accuracy was near 100% and much higher than on test.

## Running it

Requirements: Python 3.11, [Ollama](https://ollama.com), about 5 GB of free RAM for both models in parallel.

```
conda create -n dialogue-orch python=3.11
conda activate dialogue-orch
pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
```

```
python solve_cli.py "Tom has 3 apples and buys 4 more. How many?"   # one question, shows any debate
python eval/run_eval.py --set dev                 # 20 dev questions, about 11 minutes
python eval/run_eval.py --set dev --sequential    # same, one model after the other
python eval/run_eval.py --set test                # the 100 test questions (took about 2.5 hours here)
python eval/run_eval.py --summarize eval/results/2026-12-08-test.jsonl   # rebuild a summary
pytest                                            # 100 unit tests, no Ollama needed
```

The runner is resumable: if it stops, the same command continues from the last saved question, but only if the
configuration is unchanged. Every results file starts with a meta line: model names and digests, prompt version
and hash, seed, temperature, git commit and data checksum. The test command refuses to run with uncommitted
changes, with `--limit`, or a second time without `--rerun-reason`.

## Project layout

| Path | Contents |
|---|---|
| `orchestrator/client.py` | `LLMClient` protocol and the Ollama implementation (timing, load time, token-cap flag) |
| `orchestrator/prompts.py`, `config.py` | Frozen prompts, models, seed, token cap, fallback model |
| `orchestrator/extract.py` | Final-answer extraction and numeric comparison |
| `orchestrator/solve.py`, `debate.py` | One model attempt; the solve, debate and fallback logic |
| `orchestrator/evaluation.py`, `report.py`, `stats.py` | Resumable runner core, summary, Wilson CI, McNemar, p95 |
| `eval/prepare_data.py`, `eval/data/` | Download and sample GSM8K at a pinned commit, with checksums |
| `eval/run_eval.py`, `eval/results/` | The evaluation command and every dev and test results file |
| `tests/` | pytest suite using a scripted `FakeClient`, so tests never call a model |
| `chat_cli.py`, `starter_questions.txt` | The original interactive discussion/debate chat (temperature 0.7, unmeasured) |

## Limitations
- **One task type:** short arithmetic word problems with a single numeric answer. Nothing here shows how debate
  behaves on open-ended or multi-step tasks.
- **Small models:** both are 3B, 4-bit quantized. Debate may work very differently with stronger models.
- **n = 100:** each 95% interval is about 15 points wide, so only large differences would be detectable.
- **CPU latency:** measured on one laptop with both models sharing the CPU; the numbers are only comparable
  within this setup.
- **Extraction:** the last-number fallback mis-scored 2 test replies (see the audit above).
- **Run interruptions:** a first test attempt was stopped before recording anything (a reply looped without a
  token cap; fixed). The final run was stopped three times for low system memory and resumed. Models are unloaded after every call, so resuming does not
  change replies. See `eval/README.md`, "Test run log".

## What I would try next
- **Use agreement as a confidence signal** instead of debating: answer when the models agree (97% accurate here)
  and flag or escalate the 28% where they disagree.
- **Choose the fallback answer more carefully:** use the fallback model's round-0 answer, or never accept a reply
  that hit the token cap. This is untested here; it needs a new pre-registered test set.
- **Ask for structured output** (for example JSON with an `answer` field) so a missing final line can't be scored
  as an unrelated number.
- **Stronger or more different models,** and a fresh test set for any changed design.

## License
MIT. See [LICENSE](LICENSE).
