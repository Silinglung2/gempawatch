"""GempaWatch: a small local agent over BMKG's earthquake feeds.

One hand-written loop, no framework, because every model call and tool call
should be its own step in the trace. The model is an open-weight Qwen2.5 1.5B
running in llama.cpp on CPU. That choice is the point rather than a
compromise: a model this small is exactly what you'd run on a cheap box in a
district office, and it's exactly the size that sounds confident while
getting a magnitude wrong.

``version="v1"`` is the agent as first written. ``version="v2"`` adds the
three fixes the traces argued for. Both run the same loop, the same questions,
and the same frozen BMKG snapshot, so the comparison means something.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from . import tracing, verifier
from .tools import TOOL_DEFS, TOOL_DESCRIPTIONS, Feeds, Toolbox

MODEL_NAME = "qwen2.5-1.5b-instruct-q4_k_m"

SYSTEM_V1 = """You are GempaWatch, an assistant that answers questions about recent earthquakes in Indonesia using BMKG data.

You have tools. To call one, reply with ONLY a JSON object:
{"tool": "<name>", "args": {...}}

When you have enough information, reply with ONLY:
{"final": "<your answer in English, 2-4 sentences>"}

Tools:
{tools}

Always use the tools for earthquake facts. Include the magnitude, time, depth and place in your answer when they are relevant, and say whether there is a tsunami risk."""

SYSTEM_V2 = """You are GempaWatch, an assistant that answers questions about recent earthquakes in Indonesia using BMKG data.

You have tools. To call one, reply with ONLY a JSON object:
{"tool": "<name>", "args": {...}}

When you have enough information, reply with ONLY:
{"final": "<your answer in English, 2-4 sentences>"}

Tools:
{tools}

Rules that matter more than sounding helpful:
- Every number in your answer must appear in a tool result. Never estimate one.
- Times in tool results are already WIB. Do not convert them.
- "tsunami_statement_bmkg" is the only source for anything you say about tsunamis. If it says BMKG published no statement, say exactly that.
- One call per tool is usually enough. Do not repeat a call that already answered you.
- If the tools don't contain the answer, say so plainly instead of guessing.
- Your FIRST reply is always a tool call. You know nothing about today's earthquakes until a tool tells you.

Choosing the tool:
- "latest" or "most recent" single quake -> latest_quake
- "strongest" -> strongest_recent (latest_quake is NOT the strongest)
- a quake people felt, or a small quake near a town -> felt_quakes
- comparing several recent big quakes (deepest, list, count) -> recent_quakes with a limit
- distance from a city -> FIRST latest_quake, THEN distance_from_city copying its latitude and longitude exactly

Example of the exact shape (different question, invented numbers):
User: Was there a quake near Ambon?
Assistant: {"tool": "felt_quakes", "args": {"limit": 5}}
User: Tool result from felt_quakes: [{"time_wib": "2026-01-01 02:00:00 WIB", "magnitude": 4.2, "depth_km": 20.0, "region": "near Ambon", "tsunami_statement_bmkg": "BMKG has published no tsunami statement for this quake"}]
Assistant: {"final": "Yes. A magnitude 4.2 earthquake 20 km deep near Ambon at 02:00 WIB. BMKG has published no tsunami statement for it."}"""


@dataclass
class Run:
    question_id: str
    question: str
    version: str
    answer: str = ""
    steps: int = 0
    tool_calls: list = field(default_factory=list)
    tool_errors: int = 0
    duplicate_calls_blocked: int = 0
    parse_failures: int = 0
    verifier_rounds: int = 0
    verifier_problems: list = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    model_seconds: float = 0.0
    tool_seconds: float = 0.0
    seconds: float = 0.0
    stopped: str = ""
    transcript: list = field(default_factory=list)

    def as_dict(self):
        return {
            "question_id": self.question_id,
            "question": self.question,
            "version": self.version,
            "answer": self.answer,
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "duplicate_calls_blocked": self.duplicate_calls_blocked,
            "parse_failures": self.parse_failures,
            "verifier_rounds": self.verifier_rounds,
            "verifier_problems": self.verifier_problems,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "model_seconds": round(self.model_seconds, 2),
            "tool_seconds": round(self.tool_seconds, 3),
            "seconds": round(self.seconds, 2),
            "stopped": self.stopped,
        }


def parse_action(text: str) -> dict | None:
    """Small models wrap JSON in prose and fences. Take the first real object."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and ("tool" in obj or "final" in obj):
            return obj
    return None


class GempaWatch:
    def __init__(self, llm, feeds: Feeds, version: str = "v2", max_steps: int = 10):
        self.llm = llm
        self.feeds = feeds
        self.version = version
        self.max_steps = max_steps

    def _system(self) -> str:
        template = SYSTEM_V1 if self.version == "v1" else SYSTEM_V2
        return template.replace("{tools}", json.dumps(TOOL_DEFS, indent=1))

    def _chat(self, messages, step, run: Run):
        started = time.time()
        with tracing.chat_span(MODEL_NAME, messages, step) as span:
            out = self.llm.create_chat_completion(
                messages=messages,
                temperature=0.7 if self.version == "v1" else 0.2,
                max_tokens=320,
            )
            text = out["choices"][0]["message"]["content"] or ""
            usage = out.get("usage") or {}
            tracing.finish_chat(span, text, usage, out["choices"][0].get("finish_reason"))
        run.model_seconds += time.time() - started
        run.input_tokens += int(usage.get("prompt_tokens", 0))
        run.output_tokens += int(usage.get("completion_tokens", 0))
        return text

    def ask(self, question_id: str, question: str) -> Run:
        run = Run(question_id, question, self.version)
        box = Toolbox(self.feeds, version=self.version)
        seen: dict[str, object] = {}
        messages = [
            {"role": "system", "content": self._system()},
            {"role": "user", "content": question},
        ]
        started = time.time()
        conversation = f"gempawatch-{self.version}-{question_id}"

        with tracing.agent_span(conversation, MODEL_NAME, question, TOOL_DEFS) as root:
            for step in range(1, self.max_steps + 1):
                run.steps = step
                text = self._chat(messages, step, run)
                run.transcript.append({"step": step, "model": text})
                action = parse_action(text)

                if action is None:
                    run.parse_failures += 1
                    messages.append({"role": "assistant", "content": text})
                    messages.append(
                        {
                            "role": "user",
                            "content": 'Reply with ONLY one JSON object: {"tool": ...} or {"final": ...}.',
                        }
                    )
                    continue

                if "final" in action:
                    answer = str(action["final"]).strip()
                    if self.version == "v2":
                        problems = verifier.check(answer, box.evidence)
                        if problems and run.verifier_rounds < 3:
                            run.verifier_rounds += 1
                            run.verifier_problems.extend(problems)
                            root.set_attribute("gempawatch.verifier_rejected", True)
                            messages.append({"role": "assistant", "content": text})
                            messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        "A check against the tool results rejected that answer:\n- "
                                        + "\n- ".join(problems)
                                                                                + "\nCall a tool if you do not have the data yet, otherwise rewrite the answer using only numbers from the tool results. Reply with ONLY one JSON object."
                                    ),
                                }
                            )
                            continue
                        run.verifier_problems = problems
                    run.answer = answer
                    run.stopped = "final"
                    break

                name = str(action.get("tool", ""))
                args = action.get("args") or {}
                if not isinstance(args, dict):
                    args = {}
                key = name + json.dumps(args, sort_keys=True)
                messages.append({"role": "assistant", "content": text})

                if self.version == "v2" and key in seen:
                    run.duplicate_calls_blocked += 1
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"You already called {name} with those arguments and the result "
                                "has not changed. Use it, call a different tool, or answer now."
                            ),
                        }
                    )
                    continue

                run.tool_calls.append({"tool": name, "args": args})
                t0 = time.time()
                with tracing.tool_span(name, TOOL_DESCRIPTIONS.get(name, ""), args) as span:
                    try:
                        if name not in TOOL_DESCRIPTIONS:
                            raise ValueError(f"unknown tool {name!r}")
                        result = getattr(box, name)(**args)
                        tracing.finish_tool(span, result)
                    except Exception as exc:  # tool errors go back to the model
                        run.tool_errors += 1
                        tracing.fail_span(span, exc)
                        result = {"error": f"{type(exc).__name__}: {exc}"}
                run.tool_seconds += time.time() - t0
                seen[key] = result
                messages.append(
                    {
                        "role": "user",
                        "content": f"Tool result from {name}:\n"
                        + json.dumps(result, ensure_ascii=False),
                    }
                )
            else:
                run.stopped = "step budget"

            run.seconds = time.time() - started
            root.set_attribute("gempawatch.version", self.version)
            root.set_attribute("gempawatch.steps", run.steps)
            root.set_attribute("gempawatch.tool_calls", len(run.tool_calls))
            root.set_attribute("gempawatch.tool_errors", run.tool_errors)
            root.set_attribute("gempawatch.parse_failures", run.parse_failures)
            root.set_attribute("gempawatch.verifier_rounds", run.verifier_rounds)
            root.set_attribute("gempawatch.stopped", run.stopped)
            root.set_attribute("gen_ai.usage.input_tokens", run.input_tokens)
            root.set_attribute("gen_ai.usage.output_tokens", run.output_tokens)
            if run.answer:
                root.set_attribute(
                    "gen_ai.output.messages",
                    json.dumps(
                        [{"role": "assistant", "parts": [{"type": "text", "content": run.answer}]}],
                        ensure_ascii=False,
                    ),
                )
        return run
