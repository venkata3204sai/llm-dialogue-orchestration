"""Experiment configuration. Constants only: importing this module has no side effects."""

OLLAMA_HOST = "http://localhost:11434"

MODEL_A = "llama3.2:3b"
MODEL_B = "qwen2.5:3b"

# Every solver/eval call uses these, so runs are reproducible.
TEMPERATURE = 0
SEED = 42
# Reply-length cap. Without it, Llama looped on the first test question for ~20,000 tokens (Ollama keeps
# generating by discarding old context), so the run could never finish. 2048 is 3x the longest dev reply
# (681 tokens), so no dev reply is affected. A reply that hits the cap is flagged and scored on what it wrote.
MAX_TOKENS = 2048
MODEL_OPTIONS = {"temperature": TEMPERATURE, "seed": SEED, "num_predict": MAX_TOKENS}

# Unload the model after every call. Ollama reuses cached work from the previous prompt (a shared prefix such
# as the system message), which changes the floating-point path, so the same question can get a different
# reply depending on what ran before it, even at temperature 0. Starting every call from a cold load makes each
# reply independent of order, resumes and reruns. Cost: ~2.3 s load per call on this CPU, recorded as load_s
# and excluded from reported latency. Measured on dev questions, 2026-12-07.
KEEP_ALIVE = 0

MAX_DEBATE_ROUNDS = 2

# Bump whenever a prompt in prompts.py changes; logged in every results file.
PROMPT_VERSION = "v0"
# Frozen 2026-12-08 for the test run. v1 and v2 were tried on dev and scored lower (eval/README.md, "Prompt tuning").

# Used when the models still disagree after the last debate round. Fixed from DEV results only and never to be
# changed after looking at test results: with the frozen v0 prompts Llama scored 20/20 alone and Qwen 18/20
# (eval/results/2026-12-08-dev.jsonl; the sequential run and the v2 run, whose round 0 is identical, agree).
FALLBACK_MODEL = MODEL_A
