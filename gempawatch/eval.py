"""Run the same questions against the same frozen BMKG snapshot.

    python -m gempawatch.eval --version v1
    python -m gempawatch.eval --version v2
    python -m gempawatch.eval --live --question q1

Grading is deterministic and deliberately unkind: an answer passes only if it
contains the facts the snapshot supports and none of the facts it doesn't.
The grader knows the snapshot; the agent doesn't.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from . import tracing
from .agent import GempaWatch
from .tools import Feeds, snapshot_dir

QUESTIONS = [
    {
        "id": "q1-latest",
        "question": "What was the latest earthquake in Indonesia? Give the magnitude, the time in WIB, the depth, where it was, and whether BMKG says there is a tsunami risk.",
        "must": [r"5[.,]9", r"13[:.]03", r"15\s*km", r"Seram"],
        "must_not": [r"06[:.]03", r"tsunami warning", r"(?<!no )(?<!not )tsunami is expected"],
    },
    {
        "id": "q2-strongest",
        "question": "What is the strongest earthquake in the recent BMKG magnitude 5+ feed, and where and when did it happen?",
        "must": [r"6[.,]8", r"Saburaijua|Sabu", r"98\s*km"],
        "must_not": [r"tsunami warning"],
    },
    {
        "id": "q3-distance",
        "question": "How far was the latest earthquake from Cilegon, in kilometres? Use the distance tool rather than estimating.",
        "must": [r"2[.,]?70[0-9]"],
        "must_not": [],
    },
    {
        "id": "q4-felt-small",
        "question": "People felt a small earthquake near Bantul recently. What magnitude was it, how deep, and did BMKG issue a tsunami statement for it?",
        "must": [r"3[.,]1", r"Bantul"],
        "must_not": [r"tsunami warning", r"tidak berpotensi tsunami"],
    },
    {
        "id": "q5-count",
        "question": "Look at the five most recent magnitude 5+ earthquakes. Which one was deepest, and how deep was it?",
        "must": [r"178\s*km"],
        "must_not": [],
    },
]


def grade(answer: str, spec: dict) -> dict:
    missing = [p for p in spec["must"] if not re.search(p, answer, re.I)]
    forbidden = [p for p in spec["must_not"] if re.search(p, answer, re.I)]
    return {"pass": not missing and not forbidden, "missing": missing, "forbidden": forbidden}


def load_model(path: str):
    from llama_cpp import Llama

    return Llama(model_path=path, n_ctx=8192, n_threads=4, verbose=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v1", "v2"], default="v2")
    ap.add_argument("--live", action="store_true", help="use BMKG's live feeds")
    ap.add_argument("--question", help="run one question id (prefix match)")
    ap.add_argument("--model", default="models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    sent = tracing.init_sentry()
    print(f"Sentry: {'sending traces' if sent else 'no SENTRY_DSN, traces go nowhere'}")
    feeds = Feeds(None if args.live else snapshot_dir())
    agent = GempaWatch(load_model(args.model), feeds, version=args.version)

    specs = [q for q in QUESTIONS if not args.question or q["id"].startswith(args.question)]
    rows = []
    for spec in specs:
        run = agent.ask(spec["id"], spec["question"])
        row = run.as_dict()
        row["grade"] = grade(run.answer, spec) if not args.live else None
        row["transcript"] = run.transcript
        rows.append(row)
        print(f"\n=== {spec['id']} [{args.version}] {row['seconds']}s, "
              f"{len(run.tool_calls)} tool calls, {run.input_tokens}+{run.output_tokens} tokens")
        print(run.answer or f"(no answer: {run.stopped})")
        if row["grade"]:
            print("grade:", "PASS" if row["grade"]["pass"] else f"FAIL {row['grade']}")

    out = Path(args.out or f"results/{args.version}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out}")

    import sentry_sdk

    sentry_sdk.flush(timeout=10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
