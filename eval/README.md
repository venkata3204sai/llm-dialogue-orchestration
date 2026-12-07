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
GSM8K from `openai/grade-school-math` (MIT licence). Pinned commit: _to be recorded in Feature 2._
