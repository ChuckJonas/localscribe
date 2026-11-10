"""Frame notes: a local vision model writes one line for each frame.

The tool calls any server with the OpenAI chat completions API, for example LM Studio
(http://localhost:1234/v1) or Ollama (http://localhost:11434/v1). The images do not leave the computer
when the server is local.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from pathlib import Path

from .config import Settings


def models_on(endpoint: str, timeout: float = 5.0) -> list[str]:
    with urllib.request.urlopen(f"{endpoint.rstrip('/')}/models", timeout=timeout) as r:
        return [m["id"] for m in json.load(r).get("data", [])]


def describe(settings: Settings, image: Path, context: str = "") -> str:
    endpoint = settings.get("describe.endpoint").rstrip("/")
    model = settings.get("describe.model")
    if not model:
        # The server lists every model on disk, also text-only models. So the user must choose one.
        raise SystemExit("Frame notes need a vision model. Set it with --describe-model NAME or [describe] model. "
                         "'localscribe doctor' lists the models of the server.")
    prompt = settings.get("describe.prompt")
    if context:
        prompt += f"\nThe speaker said near this moment: \"{context}\""
    data = base64.b64encode(image.read_bytes()).decode()
    body = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 120,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
        ]}],
    }
    req = urllib.request.Request(f"{endpoint}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            reply = json.load(r)
    except urllib.error.URLError as e:
        raise RuntimeError(f"The vision server at {endpoint} did not answer: {e}") from None
    text = reply["choices"][0]["message"]["content"] or ""
    return " ".join(text.split())
