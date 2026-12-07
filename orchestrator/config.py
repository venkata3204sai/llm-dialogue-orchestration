"""Experiment configuration. Constants only: importing this module has no side effects."""

OLLAMA_HOST = "http://localhost:11434"

MODEL_A = "llama3.2:3b"
MODEL_B = "qwen2.5:3b"

# Every solver/eval call uses these, so runs are reproducible.
TEMPERATURE = 0
SEED = 42
MODEL_OPTIONS = {"temperature": TEMPERATURE, "seed": SEED}

MAX_DEBATE_ROUNDS = 2

# Bump whenever a prompt in prompts.py changes; logged in every results file.
PROMPT_VERSION = "v0"

# Provisional. Set to the model that is more accurate on the DEV set after the dev run (Feature 6),
# record why, and never change it after looking at test results.
FALLBACK_MODEL = MODEL_A
