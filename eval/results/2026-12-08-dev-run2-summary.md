# Results: dev set (n = 20)

- Date: 2026-12-08; mode: parallel; git commit: `826bf00c0dbe37881863184629d1a4e4ea0a9ca6`
- Model A: `llama3.2:3b` (ID `a80c4f17acd5`)
- Model B: `qwen2.5:3b` (ID `357c53fb659c`)
- Prompt version `v1`, temperature 0, seed 42, max debate rounds 2, fallback model `llama3.2:3b`
- Data: `eval/data/dev.jsonl` (SHA-256 `f4d610df6a65fc3d...`)

| Setup | Accuracy | 95% CI (Wilson) | Mean latency | p95 latency |
|---|---|---|---|---|
| Model A alone (llama3.2:3b) | 85.0% (17/20) | 64.0-94.8% | 21.9 s | 36.4 s |
| Model B alone (qwen2.5:3b) | 95.0% (19/20) | 76.4-99.1% | 21.8 s | 33.0 s |
| Full system | 85.0% (17/20) | 64.0-94.8% | 35.9 s | 84.3 s |
| Agreement only (abstain on disagreement) | 100.0% (17/17), coverage 85.0% | 81.6-100.0% | 23.4 s | 36.4 s |
| Oracle: A or B correct (upper bound, not a real system) | 95.0% (19/20) | 76.4-99.1% | - | - |

Latency is model compute per question, excluding model-load time (models are unloaded after every call for reproducibility). In parallel mode the system's round cost is the slower of the two calls, and the single-model latencies were measured while the other model shared the CPU, so they overstate a truly solo run.
Mean wall-clock per question including loads: 43.6 s (p95 94.8 s).

## Significance
Full system vs the best single model (Model B, qwen2.5:3b; ties go to A): the system alone was right on 0 question(s), the baseline alone on 2. Exact McNemar p = 0.500: **not significant** at the 0.05 level; the difference may be chance.

## Debate analysis
- Round-0 disagreements: 15.0% (3/20)
- Of those, debate **fixed** 0 (system right, fallback Model A alone wrong) and **broke** 0 (system wrong, Model A alone right)
- Relative to each model alone: Model A (llama3.2:3b) fixed 0, broke 0; Model B (qwen2.5:3b) fixed 0, broke 2
- Agreed but wrong: 1 (0 at round 0, 1 after debate)
- Rounds used: 0: 17, 1: 1, 2: 2
- Fallback decided: 2 question(s), 0 of them correct

## Format following (all attempts, including debate rounds)
| Model | Attempts | `Final answer:` line | Last-number fallback | No number |
|---|---|---|---|---|
| llama3.2:3b | 25 | 100.0% (25/25) | 0.0% (0/25) | 0.0% (0/25) |
| qwen2.5:3b | 25 | 100.0% (25/25) | 0.0% (0/25) | 0.0% (0/25) |
