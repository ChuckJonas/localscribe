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


def load_nemotron(settings: Settings):
    """The processor, the model, and the device of Nemotron 3 Diarization."""
    from . import models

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
    return processor, model, device


def nemotron(settings: Settings, wav: Path, block_s: float = 60.0) -> np.ndarray:
    """The activity probability of each speaker in each 10 ms frame. Shape: (frames, speakers).

    The audio goes to the model in chunks of 27 s, with the chunk sizes and the cache sizes of the
    model's offline mode. The offline mode of the model computes its first layer for the whole
    recording at once, so its memory grows with the length of the audio. The chunks keep the
    memory the same for any length.
    """
    import soundfile

    from .media import SAMPLE_RATE

    diarizer = StreamingDiarizer(settings, mode=OFFLINE_MODE)
    parts = []
    for block in soundfile.blocks(str(wav), blocksize=int(SAMPLE_RATE * block_s), dtype="float32"):
        new = diarizer.feed(block)
        if new is not None:
            parts.append(new)
    last = diarizer.flush()
    if last is not None:
        parts.append(last)
    return np.concatenate(parts) if parts else np.zeros((0, 8), dtype=np.float32)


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


OFFLINE_MODE = "offline"


class StreamingDiarizer:
    """Nemotron 3 Diarization, fed chunk by chunk.

    feed() takes new 16 kHz audio and returns the new frame probabilities. The model keeps a
    speaker cache between chunks, so a speaker keeps the same channel for the whole recording.

    Modes:
        low_latency   for live sessions. The frames of a chunk are ready about 1 s after their audio.
        offline       for files. The chunk and cache sizes of the model's offline mode: 27.2 s
                      chunks with 3.2 s of look-ahead.
    """

    def __init__(self, settings: Settings, mode: str = "low_latency"):
        import torch

        self._torch = torch
        self.processor, self.model, self.device = load_nemotron(settings)
        self._cache = None
        if mode == OFFLINE_MODE:
            from transformers.models.nemotron3_diarization.modeling_nemotron3_diarization import (
                Nemotron3DiarizationSpeakerCache,
            )

            c = self.model.config
            self.processor.streaming_modes = {**self.processor.streaming_modes,
                                              OFFLINE_MODE: (c.chunk_length, c.chunk_right_context)}
            self._cache = Nemotron3DiarizationSpeakerCache(
                c.streaming_config, fifo_length=c.fifo_length, speaker_cache_update_period=c.speaker_cache_update_period)
        self.processor.set_streaming_mode(mode)
        self.latency_s = self.processor.streaming_latency_ms / 1000
        self._audio = np.zeros(0, dtype=np.float32)
        self._audio_start = 0  # The sample index of _audio[0] in the session.
        self._mel = 0  # The next frame to score.
        self._first = True

    @property
    def frames_done(self) -> int:
        return self._mel

    def _need(self) -> tuple[int, int]:
        """The first and the end sample of the next chunk, in the session."""
        p = self.processor
        if self._first:
            return 0, p.num_samples_first_audio_chunk
        start = p.audio_chunk_start(self._mel)
        return start, start + p.num_samples_per_audio_chunk

    def _run(self, samples: np.ndarray, last: bool) -> np.ndarray:
        from .media import SAMPLE_RATE

        inputs = self.processor(samples, sampling_rate=SAMPLE_RATE, is_streaming=True,
                                is_first_audio_chunk=self._first, is_last_audio_chunk=last, return_tensors="pt")
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with self._torch.inference_mode():
            out = self.model(**inputs, speaker_cache=self._cache)
        self._cache = out.speaker_cache
        self._first = False
        return out.logits.sigmoid()[0].float().cpu().numpy()

    def feed(self, samples: np.ndarray) -> np.ndarray | None:
        """New probabilities, shape (frames, speakers), or None when no chunk is complete yet."""
        self._audio = np.concatenate([self._audio, samples.astype(np.float32)])
        parts = []
        while True:
            a, b = self._need()
            if self._audio_start + len(self._audio) < b:
                break
            probs = self._run(self._audio[a - self._audio_start: b - self._audio_start], last=False)
            parts.append(probs)
            self._mel += len(probs)
            # Keep only the audio that the next chunk needs.
            keep = max(0, self._need()[0])
            self._audio = self._audio[keep - self._audio_start:]
            self._audio_start = keep
        return np.concatenate(parts) if parts else None

    def flush(self) -> np.ndarray | None:
        """The end of the session: scores the rest of the audio."""
        a, _ = self._need()
        rest = self._audio[max(0, a - self._audio_start):]
        if len(rest) < self.processor.feature_extractor.win_length:
            return None
        probs = self._run(rest, last=True)
        self._mel += len(probs)
        return probs
