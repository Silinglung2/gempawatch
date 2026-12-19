"""Sentry Agent Tracing instrumentation for GempaWatch.

Manual instrumentation, because llama.cpp is not a library Sentry instruments
automatically. Span names and ``gen_ai.*`` attributes follow Sentry's agent
tracing conventions:

    invoke_agent GempaWatch          gen_ai.invoke_agent
    |-- chat <model>                 gen_ai.chat
    |-- execute_tool <name>          gen_ai.execute_tool
    |-- chat <model>                 gen_ai.chat
    ...

Model and tool spans are siblings. The chat span closes before the tool it
requested opens, so tool time is never charged to model latency.

Without ``SENTRY_DSN`` the agent still runs; the SDK is initialised with no
DSN and spans go nowhere. ``tests/test_tracing.py`` points the SDK at a local
capture transport and asserts the shape of the trace the SDK would send.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager

import sentry_sdk
import sentry_sdk.ai

AGENT_NAME = "GempaWatch"
PROVIDER = "llama.cpp"


def init_sentry(release: str = "gempawatch@0.1.0") -> bool:
    """Initialise Sentry from the environment. Returns True if a DSN is set."""
    dsn = os.environ.get("SENTRY_DSN") or None
    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=1.0,
        release=release,
        environment=os.environ.get("SENTRY_ENVIRONMENT", "local"),
        # BMKG earthquake data is public and the prompts contain no personal
        # data, so inputs and outputs are safe to record here. On a system
        # with real users this is the switch you would think hardest about.
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    )
    return bool(dsn)


def _messages(messages: list[dict]) -> str:
    """Sentry wants {role, parts}; complex attributes must be JSON strings."""
    return json.dumps(
        [
            {"role": m["role"], "parts": [{"type": "text", "content": m["content"]}]}
            for m in messages
        ],
        ensure_ascii=False,
    )


@contextmanager
def agent_span(conversation_id: str, model: str, question: str, tool_defs: list):
    # The SDK keeps the previous propagation context, so without this every
    # run in one process collapses into a single trace.
    sentry_sdk.new_trace()
    sentry_sdk.ai.set_conversation_id(conversation_id)
    with sentry_sdk.start_span(
        name=f"invoke_agent {AGENT_NAME}",
        attributes={
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.provider.name": PROVIDER,
            "gen_ai.request.model": model,
            "gen_ai.conversation.id": conversation_id,
            "gen_ai.input.messages": _messages([{"role": "user", "content": question}]),
            "gen_ai.tool.definitions": json.dumps(tool_defs, ensure_ascii=False),
        },
    ) as span:
        yield span


@contextmanager
def chat_span(model: str, messages: list[dict], step: int):
    with sentry_sdk.start_span(
        name=f"chat {model}",
        attributes={
            "sentry.op": "gen_ai.chat",
            "gen_ai.operation.name": "chat",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.provider.name": PROVIDER,
            "gen_ai.request.model": model,
            "gen_ai.input.messages": _messages(messages),
            "gempawatch.step": step,
        },
    ) as span:
        yield span


def finish_chat(span, text: str, usage: dict, finish_reason: str | None = None):
    span.set_attribute(
        "gen_ai.output.messages",
        _messages([{"role": "assistant", "content": text}]),
    )
    span.set_attribute("gen_ai.usage.input_tokens", int(usage.get("prompt_tokens", 0)))
    span.set_attribute("gen_ai.usage.output_tokens", int(usage.get("completion_tokens", 0)))
    span.set_attribute("gen_ai.usage.total_tokens", int(usage.get("total_tokens", 0)))
    if finish_reason:
        span.set_attribute("gen_ai.response.finish_reasons", json.dumps([finish_reason]))


@contextmanager
def tool_span(name: str, description: str, arguments: dict):
    with sentry_sdk.start_span(
        name=f"execute_tool {name}",
        attributes={
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.tool.name": name,
            "gen_ai.tool.description": description,
            "gen_ai.tool.call.arguments": json.dumps(arguments, ensure_ascii=False),
        },
    ) as span:
        yield span


def finish_tool(span, result) -> None:
    span.set_attribute(
        "gen_ai.tool.call.result", json.dumps(result, ensure_ascii=False, default=str)
    )


def fail_span(span, exc: BaseException) -> None:
    span.status = "error"
    span.set_attribute("error.type", type(exc).__name__)
    span.set_attribute("sentry.status.message", str(exc)[:500])
