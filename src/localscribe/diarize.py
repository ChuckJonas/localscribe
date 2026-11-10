"""Speaker diarization: who spoke when. The result is a list of speaker turns.

The speakers are anonymous. Their ids are S1, S2, ... in the order of their first speech.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .config import Settings
from .work import Turn

FRAME_S = 0.01  # The diarization model gives one frame every 10 ms.


def diarize(settings: Settings, wav: Path, model_name: str) -> list[Turn]:
    if model_name == "nemotron":
        probs = nemotron(settings, wav)
        return turns_from_probs(probs, settings.get("diarize.threshold"))
    raise SystemExit(f"'{model_name}' is not a diarization model. Use 'nemotron' or 'none'.")


def nemotron(settings: Settings, wav: Path) -> np.ndarray:
    """The activity probability of each speaker in each 10 ms frame. Shape: (frames, speakers).

    Offline mode: the model splits the recording into chunks itself, so the audio length has no limit.
    """
    from . import models
    from .media import SAMPLE_RATE, load_audio

    # MPS has no index_copy. With this flag, that one operation runs on the CPU.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor

    device = settings.get("diarize.device")
    if device == "cpu":
        torch.set_num_threads(int(settings.get("diarize.threads")))
    path = models.resolve(settings, "nemotron")
    processor = AutoProcessor.from_pretrained(path)
    model = AutoModelForAudioFrameClassification.from_pretrained(path).eval().to(device)
    audio = load_audio(wav)
    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.inference_mode():
        logits = model(**inputs).logits
    return logits.sigmoid()[0].float().cpu().numpy()


def turns_from_probs(probs: np.ndarray, threshold: float = 0.5, min_s: float = 0.2,
                     join_gap_s: float = 0.3) -> list[Turn]:
    """Speaker turns from frame probabilities.

    A turn is a time span where the probability of a speaker is at or above threshold. Turns of
    the same speaker with a gap below join_gap_s become one turn. Turns below min_s are dropped.
    Overlapping speech gives overlapping turns of different speakers.
    """
    active = probs >= threshold
    used = [k for k in range(active.shape[1]) if active[:, k].any()]
    # The ids follow the order of first speech.
    used.sort(key=lambda k: int(np.argmax(active[:, k])))
    ids = {k: f"S{i + 1}" for i, k in enumerate(used)}
    turns: list[Turn] = []
    for k in used:
        edges = np.diff(np.concatenate([[0], active[:, k].astype(np.int8), [0]]))
        spans: list[list[float]] = []
        for i, j in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]):
            t0, t1 = i * FRAME_S, j * FRAME_S
            if spans and t0 - spans[-1][1] < join_gap_s:
                spans[-1][1] = t1
            else:
                spans.append([t0, t1])
        turns += [Turn(ids[k], round(a, 2), round(b, 2)) for a, b in spans if b - a >= min_s]
    turns.sort(key=lambda t: (t.start, t.speaker))
    return turns
