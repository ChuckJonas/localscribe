"""The client for a local model server with the OpenAI chat completions API.

LM Studio (http://localhost:1234/v1), Ollama (http://localhost:11434/v1), llama.cpp, and mlx_lm.server
all have this API. The text does not leave the computer when the server is local.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from .config import Settings

THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def endpoint_of(settings: Settings, section: str = "llm") -> str:
    """The server address. An empty [describe] endpoint means the [llm] endpoint."""
    return (settings.get(f"{section}.endpoint") or settings.get("llm.endpoint")).rstrip("/")


def headers(settings: Settings) -> dict:
    out = {"Content-Type": "application/json"}
    if settings.get("llm.api_key"):
        out["Authorization"] = f"Bearer {settings.get('llm.api_key')}"
    return out


def models_on(endpoint: str, timeout: float = 5.0, settings: Settings | None = None) -> list[str]:
    req = urllib.request.Request(f"{endpoint.rstrip('/')}/models", headers=headers(settings) if settings else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return [m["id"] for m in json.load(r).get("data", [])]


def chat(settings: Settings, messages: list[dict], model: str, endpoint: str | None = None, **body) -> str:
    """Sends messages to the server and returns the text of the answer.

    [llm] options go into each request, for example {temperature = 0.2}. The keyword arguments win
    over the options. A <think> block of a reasoning model is removed from the answer.
    """
    endpoint = endpoint or endpoint_of(settings)
    if not model:
        raise SystemExit("Set a model of the server with --llm-model NAME or [llm] model. "
                         "'localscribe doctor' lists the models of the server.")
    data = {"model": model, "messages": messages, **settings.get("llm.options"), **body}
    req = urllib.request.Request(f"{endpoint}/chat/completions", data=json.dumps(data).encode(),
                                 headers=headers(settings))
    try:
        with urllib.request.urlopen(req, timeout=float(settings.get("llm.timeout"))) as r:
            reply = json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:300]
        raise RuntimeError(f"The server at {endpoint} gave an error {e.code}: {detail}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise RuntimeError(f"The server at {endpoint} did not answer: {e}") from None
    choice = reply["choices"][0]
    text = THINK.sub("", choice["message"].get("content") or "").strip()
    if not text and choice.get("finish_reason") == "length":
        raise RuntimeError(f"The answer of {model} stopped at the token limit before it gave text.")
    return text
