"""Experiment configuration. Constants only: importing this module has no side effects."""

OLLAMA_HOST = "http://localhost:11434"

MODEL_A = "llama3.2:3b"
MODEL_B = "qwen2.5:3b"

# Every solver/eval call uses these, so runs are reproducible.
TEMPERATURE = 0
SEED = 42
MODEL_OPTIONS = {"temperature": TEMPERATURE, "seed": SEED}

# Unload the model after every call. Ollama reuses cached work from the previous prompt (a shared prefix such
# as the system message), which changes the floating-point path, so the same question can get a different
# reply depending on what ran before it, even at temperature 0. Starting every call from a cold load makes each
# reply independent of order, resumes and reruns. Cost: ~2.3 s load per call on this CPU, recorded as load_s
# and excluded from reported latency. Measured on dev questions, 2026-12-07.
KEEP_ALIVE = 0

MAX_DEBATE_ROUNDS = 2

# Bump whenever a prompt in prompts.py changes; logged in every results file.
PROMPT_VERSION = "v0"

# Provisional. Set to the model that is more accurate on the DEV set after the dev run (Feature 6),
# record why, and never change it after looking at test results.
FALLBACK_MODEL = MODEL_A
