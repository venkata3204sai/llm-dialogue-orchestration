# Results: dev set (n = 20)

- Date: 2026-12-08; mode: parallel; git commit: `826bf00c0dbe37881863184629d1a4e4ea0a9ca6`
- Model A: `llama3.2:3b` (ID `a80c4f17acd5`)
- Model B: `qwen2.5:3b` (ID `357c53fb659c`)
- Prompt version `v0`, temperature 0, seed 42, max debate rounds 2, fallback model `llama3.2:3b`
- Data: `eval/data/dev.jsonl` (SHA-256 `f4d610df6a65fc3d...`)

| Setup | Accuracy | 95% CI (Wilson) | Mean latency | p95 latency |
|---|---|---|---|---|
| Model A alone (llama3.2:3b) | 100.0% (20/20) | 83.9-100.0% | 13.0 s | 21.4 s |
| Model B alone (qwen2.5:3b) | 90.0% (18/20) | 69.9-97.2% | 15.5 s | 24.8 s |
| Full system | 100.0% (20/20) | 83.9-100.0% | 24.7 s | 31.6 s |
| Agreement only (abstain on disagreement) | 100.0% (18/18), coverage 90.0% | 82.4-100.0% | 16.9 s | 24.8 s |
| Oracle: A or B correct (upper bound, not a real system) | 100.0% (20/20) | 83.9-100.0% | - | - |

Latency is model compute per question, excluding model-load time (models are unloaded after every call for reproducibility). In parallel mode the system's round cost is the slower of the two calls, and the single-model latencies were measured while the other model shared the CPU, so they overstate a truly solo run.
Mean wall-clock per question including loads: 32.0 s (p95 42.1 s).

## Significance
Full system vs the best single model (Model A, llama3.2:3b; ties go to A): the system alone was right on 0 question(s), the baseline alone on 0. Exact McNemar p = 1.000: **not significant** at the 0.05 level; the difference may be chance.

## Debate analysis
- Round-0 disagreements: 10.0% (2/20)
- Of those, debate **fixed** 0 (system right, fallback Model A alone wrong) and **broke** 0 (system wrong, Model A alone right)
- Relative to each model alone: Model A (llama3.2:3b) fixed 0, broke 0; Model B (qwen2.5:3b) fixed 2, broke 0
- Agreed but wrong: 0 (0 at round 0, 0 after debate)
- Rounds used: 0: 18, 1: 1, 2: 1
- Fallback decided: 1 question(s), 1 of them correct

## Format following (all attempts, including debate rounds)
| Model | Attempts | `Final answer:` line | Last-number fallback | No number |
|---|---|---|---|---|
| llama3.2:3b | 23 | 78.3% (18/23) | 21.7% (5/23) | 0.0% (0/23) |
| qwen2.5:3b | 23 | 95.7% (22/23) | 4.3% (1/23) | 0.0% (0/23) |
