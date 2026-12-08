# Results: test set (n = 100)

- Date: 2026-12-08; mode: parallel; git commit: `9640d3cedcca3685756593ae08f5434fca608596`
- Model A: `llama3.2:3b` (ID `a80c4f17acd5`)
- Model B: `qwen2.5:3b` (ID `357c53fb659c`)
- Prompt version `v0`, temperature 0, seed 42, max debate rounds 2, fallback model `llama3.2:3b`
- Data: `eval/data/test.jsonl` (SHA-256 `1d2de440fcfa756a...`)

| Setup | Accuracy | 95% CI (Wilson) | Mean latency | p95 latency |
|---|---|---|---|---|
| Model A alone (llama3.2:3b) | 83.0% (83/100) | 74.5-89.1% | 16.8 s | 28.5 s |
| Model B alone (qwen2.5:3b) | 81.0% (81/100) | 72.2-87.5% | 18.6 s | 34.1 s |
| Full system | 81.0% (81/100) | 72.2-87.5% | 76.3 s | 332.8 s |
| Agreement only (abstain on disagreement) | 97.2% (70/72), coverage 72.0% | 90.4-99.2% | 20.1 s | 36.8 s |
| Oracle: A or B correct (upper bound, not a real system) | 94.0% (94/100) | 87.5-97.2% | - | - |

Latency is model compute per question, excluding model-load time (models are unloaded after every call for reproducibility). In parallel mode the system's round cost is the slower of the two calls, and the single-model latencies were measured while the other model shared the CPU, so they overstate a truly solo run.
Mean wall-clock per question including loads: 87.4 s (p95 360.7 s).

## Significance
Full system vs the best single model (Model A, llama3.2:3b; ties go to A): the system alone was right on 5 question(s), the baseline alone on 7. Exact McNemar p = 0.774: **not significant** at the 0.05 level; the difference may be chance.

## Debate analysis
- Round-0 disagreements: 28.0% (28/100)
- Of those, debate **fixed** 5 (system right, fallback Model A alone wrong) and **broke** 7 (system wrong, Model A alone right)
- Relative to each model alone: Model A (llama3.2:3b) fixed 5, broke 7; Model B (qwen2.5:3b) fixed 6, broke 6
- Agreed but wrong: 9 (2 at round 0, 7 after debate)
- Rounds used: 0: 72, 1: 8, 2: 20
- Fallback decided: 13 question(s), 3 of them correct

## Format following (all attempts, including debate rounds)
| Model | Attempts | `Final answer:` line | Last-number fallback | No number | Hit token cap |
|---|---|---|---|---|---|
| llama3.2:3b | 148 | 86.5% (128/148) | 13.5% (20/148) | 0.0% (0/148) | 8.1% (12/148) |
| qwen2.5:3b | 148 | 95.9% (142/148) | 4.1% (6/148) | 0.0% (0/148) | 1.4% (2/148) |
