"""Minimal, auditable agent loop on the Claude Messages API (Claude Haiku 5.5 by default).

A hand-written loop (rather than the SDK's tool runner) so that every tool call and result is
recorded in the case's audit trail, the loop is bounded, and the run ends exactly when the
agent calls its "final" tool (submit_verdict / submit_plan).

Every run is also traced to MLflow (`mlflow.anthropic.autolog`) so reviewers can inspect each
agent's reasoning, tool calls and token usage in the MLflow UI next to the model registry.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable

from fraud.config import get_settings

log = logging.getLogger("agents.llm")


class AgentUnavailable(Exception):
    """The LLM path cannot produce a verdict; the caller falls back to the rules agent."""


def llm_available() -> bool:
    s = get_settings()
    if s.agent_mode == "rules":
        return False
    if s.agent_mode == "llm":
        return True
    # auto: an API key, an auth token, or an `ant auth login` profile on disk
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")
                or (Path.home() / ".config" / "anthropic").exists())


_tracing_ready = False


def init_tracing() -> None:
    """Send agent traces to the MLflow 'fraud-agents' experiment (best effort)."""
    global _tracing_ready
    if _tracing_ready:
        return
    try:
        import mlflow

        s = get_settings()
        mlflow.set_tracking_uri(s.mlflow_uri)
        mlflow.set_experiment(s.agent_experiment)
        mlflow.anthropic.autolog()
        _tracing_ready = True
    except Exception as exc:  # tracing must never take the agents down
        log.warning("MLflow tracing disabled: %s", exc)


def tool_span(name: str, inputs: dict, fn: Callable[[], Any]) -> Any:
    import mlflow
    from mlflow.entities import SpanType

    with mlflow.start_span(name=name, span_type=SpanType.TOOL) as span:
        span.set_inputs(inputs)
        out = fn()
        span.set_outputs(out)
        return out


_client = None


def _get_client():
    global _client
    if _client is None:
        import anthropic

        _client = anthropic.Anthropic(max_retries=2, timeout=60.0)
    return _client


def run_tool_agent(
    system: str,
    user_message: str,
    tools: list[dict],
    handlers: dict[str, Callable[[dict], Any]],
    final_tool: str,
) -> tuple[dict, list[dict]]:
    """Run the agent until it calls `final_tool`. Returns (final tool input, audit steps)."""
    import anthropic

    s = get_settings()
    client = _get_client()
    messages: list[dict] = [{"role": "user", "content": user_message}]
    steps: list[dict] = []
    nudged = False

    for turn in range(s.agent_max_turns):
        try:
            resp = client.messages.create(
                model=s.agent_model,
                max_tokens=16000,
                system=system,
                tools=tools,
                messages=messages,
                output_config={"effort": s.agent_effort},
            )
        except anthropic.AuthenticationError as exc:
            raise AgentUnavailable(f"authentication failed: {exc}") from exc
        except anthropic.RateLimitError as exc:
            raise AgentUnavailable(f"rate limited: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise AgentUnavailable(f"API error {exc.status_code}: {exc}") from exc
        except anthropic.APIConnectionError as exc:
            raise AgentUnavailable(f"connection error: {exc}") from exc
        except TypeError as exc:  # SDK found no credentials (no key, token or `ant auth login` profile)
            raise AgentUnavailable(f"no Claude credentials: {exc}") from exc

        if resp.stop_reason == "refusal":
            raise AgentUnavailable("model declined the request")
        if resp.stop_reason == "max_tokens":
            raise AgentUnavailable("response hit max_tokens")

        # Keep the full content (including thinking blocks) so the conversation stays valid.
        messages.append({"role": "assistant", "content": resp.content})
        for b in resp.content:
            if b.type == "text" and b.text.strip():
                steps.append({"type": "note", "text": b.text.strip()[:600]})

        tool_uses = [b for b in resp.content if b.type == "tool_use"]
        final = next((b for b in tool_uses if b.name == final_tool), None)
        if final is not None:
            steps.append({"type": "final", "tool": final_tool, "input": final.input,
                          "usage": {"input": resp.usage.input_tokens, "output": resp.usage.output_tokens}})
            return dict(final.input), steps

        if not tool_uses:
            if nudged:
                raise AgentUnavailable("agent ended without calling the final tool")
            nudged = True
            messages.append({"role": "user", "content": f"Call {final_tool} now with your conclusion."})
            continue

        results = []
        for tu in tool_uses:
            t0 = time.time()
            handler = handlers.get(tu.name)
            try:
                if handler is None:
                    raise KeyError(f"unknown tool {tu.name}")
                out = tool_span(tu.name, dict(tu.input), lambda: handler(dict(tu.input)))
                content, is_error = json.dumps(out, default=str), False
            except Exception as exc:
                content, is_error = json.dumps({"error": str(exc)}), True
            steps.append({"type": "tool", "tool": tu.name, "input": tu.input,
                          "output": json.loads(content), "ms": int((time.time() - t0) * 1000)})
            results.append({"type": "tool_result", "tool_use_id": tu.id, "content": content,
                            "is_error": is_error})
        # all results of one turn go back in a single user message
        messages.append({"role": "user", "content": results})

    raise AgentUnavailable(f"no verdict after {s.agent_max_turns} turns")


def strict_tool(name: str, description: str, properties: dict, required: list[str] | None = None) -> dict:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": required if required is not None else list(properties),
            "additionalProperties": False,
        },
    }
