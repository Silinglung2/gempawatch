# GempaWatch

A small local agent that answers questions about recent Indonesian
earthquakes from BMKG's public feeds, traced end to end with Sentry Agent
Tracing. The model is Qwen2.5 1.5B (Q4_K_M) in llama.cpp on CPU, so nothing
here needs an API key or a GPU.

The interesting part isn't the agent. It's what the traces caught it doing:
inventing a magnitude 6.8 earthquake in North Sumatra with a tsunami risk,
without calling a single tool.

## Run it

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
mkdir -p models && curl -L -o models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf

export SENTRY_DSN="..."        # optional; without it, traces go nowhere
python -u -m gempawatch.eval --version v1
python -u -m gempawatch.eval --version v2
python -u -m gempawatch.eval --live --question q1
python -m unittest discover -s tests
```

`data/` holds a frozen BMKG snapshot from 19 December 2026, so v1 and v2
answer the same questions about the same earthquakes. `--live` uses the real
feeds and skips grading.

## Layout

- `gempawatch/tracing.py` — manual Sentry `gen_ai` spans
- `gempawatch/tools.py` — BMKG feeds, raw in v1 and normalised in v2
- `gempawatch/verifier.py` — deterministic check on the numbers in an answer
- `gempawatch/agent.py` — the loop, and the v1/v2 flags
- `results/` — raw run records behind every number in the post

BMKG data is public; attribution belongs to BMKG. This is not an official
alerting system and shouldn't be used as one.

Built with AI assistance, as the Sentry Agent Tracing Challenge allows. The
BMKG snapshot in `data/` is real public data, the model runs locally, and
the numbers in the write-up come from the raw run records in `results/`.

MIT.
