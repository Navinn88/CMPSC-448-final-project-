"""Single place that talks to the LLM. Swap this file to change provider.

Default: Anthropic API. Set ANTHROPIC_API_KEY and (optionally) MODEL.
Every system (A, B, C) goes through chat(), so token counts are comparable.
"""
import os
import time

MODEL = os.environ.get("MODEL", "claude-sonnet-4-5")
USAGE = {"in": 0, "out": 0, "calls": 0}
_client = None


def reset_usage():
    USAGE.update({"in": 0, "out": 0, "calls": 0})


def chat(system: str, messages: list[dict], max_tokens: int = 8192) -> str:
    """messages: [{"role": "user"|"assistant", "content": str}, ...]"""
    global _client
    if _client is None:
        from anthropic import Anthropic  # pip install anthropic
        _client = Anthropic()
    for attempt in range(4):
        try:
            r = _client.messages.create(
                model=MODEL, system=system, messages=messages,
                max_tokens=max_tokens,
            )
            USAGE["in"] += r.usage.input_tokens
            USAGE["out"] += r.usage.output_tokens
            USAGE["calls"] += 1
            return "".join(b.text for b in r.content if b.type == "text")
        except Exception as e:  # rate limits, transient errors
            if attempt == 3:
                raise
            time.sleep(2 ** attempt * 3)
