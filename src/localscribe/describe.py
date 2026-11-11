"""Frame notes: a local vision model writes one line for each frame.

The tool calls the model server of [llm], or the server of [describe] endpoint. See llm.py.
The images do not leave the computer when the server is local.
"""

from __future__ import annotations

import base64
from pathlib import Path

from . import llm
from .config import Settings

models_on = llm.models_on


def describe(settings: Settings, image: Path, context: str = "") -> str:
    model = settings.get("describe.model")
    if not model:
        # The server lists every model on disk, also text-only models. So the user must choose one.
        raise SystemExit("Frame notes need a vision model. Set it with --describe-model NAME or [describe] model. "
                         "'localscribe doctor' lists the models of the server.")
    prompt = settings.get("describe.prompt")
    if context:
        prompt += f"\nThe speaker said near this moment: \"{context}\""
    data = base64.b64encode(image.read_bytes()).decode()
    messages = [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}},
    ]}]
    text = llm.chat(settings, messages, model, endpoint=llm.endpoint_of(settings, "describe"),
                    temperature=0.2, max_tokens=120)
    return " ".join(text.split())
