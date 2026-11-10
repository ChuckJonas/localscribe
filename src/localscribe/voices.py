"""Voice prints: names for the anonymous speakers of the diarization.

A voice print is a list of samples. A sample is one ECAPA embedding (192 numbers that describe a
voice) from one video. Each confirmed name adds one sample, so the print learns the voice in
different rooms and with different microphones.

Only a person confirms a name, with "localscribe rename --remember" or "localscribe voices add".
An automatic match never adds a sample. Otherwise one wrong match can move a print to a
different person over time.

The prints are personal data. They stay outside the repo, in ~/.local/share/localscribe/voices
by default.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Settings, cache_home
from .media import SAMPLE_RATE
from .work import Turn


# Spans of clean speech -------------------------------------------------------------------------


def clean_spans(turns: list[Turn], speaker: str, min_s: float, max_piece_s: float = 10.0) -> list[tuple[float, float]]:
    """The parts of the speaker's turns where no other speaker talks, cut into pieces of max_piece_s or less."""
    others = sorted((t.start, t.end) for t in turns if t.speaker != speaker)
    out: list[tuple[float, float]] = []
    for t in turns:
        if t.speaker != speaker:
            continue
        pieces = [(t.start, t.end)]
        for a, b in others:
            if b <= t.start or a >= t.end:
                continue
            next_pieces = []
            for p0, p1 in pieces:
                if b <= p0 or a >= p1:
                    next_pieces.append((p0, p1))
                    continue
                if a > p0:
                    next_pieces.append((p0, a))
                if b < p1:
                    next_pieces.append((b, p1))
            pieces = next_pieces
        for p0, p1 in pieces:
            while p1 - p0 >= min_s:
                end = min(p1, p0 + max_piece_s)
                if end - p0 >= min_s:
                    out.append((round(p0, 2), round(end, 2)))
                p0 = end
    return out


def cut(audio: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
    parts = [audio[int(a * SAMPLE_RATE): int(b * SAMPLE_RATE)] for a, b in spans]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(unit(a), unit(b)))


# The embedding model ---------------------------------------------------------------------------


class Ecapa:
    """SpeechBrain ECAPA-TDNN speaker embeddings."""

    def __init__(self, settings: Settings):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        from . import models

        self._torch = torch
        source = models.resolve(settings, "ecapa")
        savedir = cache_home() / "speechbrain" / "ecapa"
        self._model = EncoderClassifier.from_hparams(source=source, savedir=str(savedir), run_opts={"device": "cpu"})

    def embed(self, audio: np.ndarray) -> np.ndarray:
        with self._torch.no_grad():
            x = self._torch.from_numpy(audio.astype(np.float32))[None, :]
            return self._model.encode_batch(x)[0, 0].numpy()


def speaker_vector(encoder: Ecapa, audio: np.ndarray, turns: list[Turn], speaker: str,
                   min_s: float = 1.0, max_total_s: float = 60.0) -> np.ndarray | None:
    """One embedding for the speaker, from up to max_total_s of clean speech. None: too little clean speech."""
    spans = sorted(clean_spans(turns, speaker, min_s), key=lambda s: s[1] - s[0], reverse=True)
    chosen, total = [], 0.0
    for a, b in spans:
        if total >= max_total_s:
            break
        chosen.append((a, b))
        total += b - a
    if total < 2.0:
        return None
    return encoder.embed(cut(audio, sorted(chosen)))


def sample_vector(encoder: Ecapa, audio: np.ndarray, turns: list[Turn], speaker: str, min_s: float,
                  max_pieces: int = 12) -> tuple[np.ndarray | None, float]:
    """One voice sample for a confirmed speaker, and the seconds of speech in it.

    Each clean piece gives an embedding. Pieces far from the others are dropped, because they are
    often diarization errors. The sample is the mean of the rest.
    """
    spans = sorted(clean_spans(turns, speaker, min_s), key=lambda s: s[1] - s[0], reverse=True)[:max_pieces]
    if not spans:
        return None, 0.0
    vectors = np.stack([unit(encoder.embed(cut(audio, [s]))) for s in spans])
    keep = np.ones(len(spans), dtype=bool)
    if len(spans) >= 3:
        centre = unit(vectors.mean(axis=0))
        sims = vectors @ centre
        keep = sims >= max(0.3, float(sims.mean() - 2 * sims.std()))
    seconds = float(sum(b - a for (a, b), k in zip(spans, keep) if k))
    return unit(vectors[keep].mean(axis=0)), round(seconds, 1)


# The store of voice prints -----------------------------------------------------------------------


@dataclass
class Person:
    name: str
    samples: list[dict]  # {"vector": [...], "source": str, "seconds": float, "added": str}

    def vectors(self) -> np.ndarray:
        return np.array([s["vector"] for s in self.samples], dtype=np.float32)

    def score(self, vector: np.ndarray) -> float:
        """The best cosine similarity of the vector with any sample of this person."""
        return max(cosine(vector, v) for v in self.vectors()) if self.samples else -1.0


def slug(name: str) -> str:
    s = re.sub(r"[\W_]+", "-", name.lower()).strip("-")
    if not s:
        raise SystemExit(f"'{name}' is not a usable name.")
    return s


class VoiceStore:
    def __init__(self, directory: Path):
        self.dir = Path(directory)

    def file(self, name: str) -> Path:
        return self.dir / f"{slug(name)}.json"

    def people(self) -> list[Person]:
        if not self.dir.exists():
            return []
        out = []
        for f in sorted(self.dir.glob("*.json")):
            data = json.loads(f.read_text())
            out.append(Person(data["name"], data.get("samples", [])))
        return out

    def get(self, name: str) -> Person | None:
        f = self.file(name)
        if not f.exists():
            return None
        data = json.loads(f.read_text())
        return Person(data["name"], data.get("samples", []))

    def add_sample(self, name: str, vector: np.ndarray, source: str, seconds: float, max_samples: int) -> Person:
        person = self.get(name) or Person(name, [])
        person.samples.append({"vector": [round(float(x), 6) for x in vector], "source": source,
                               "seconds": seconds, "added": time.strftime("%Y-%m-%dT%H:%M:%S")})
        person.samples = person.samples[-max_samples:]
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file(name).write_text(json.dumps({"name": person.name, "samples": person.samples}, indent=1))
        return person

    def remove(self, name: str) -> bool:
        f = self.file(name)
        if f.exists():
            f.unlink()
            return True
        return False


# Matching ----------------------------------------------------------------------------------------


def match(vectors: dict[str, np.ndarray], people: list[Person], threshold: float) -> dict[str, dict]:
    """Names for speakers. One person gets at most one speaker. The highest scores win first.

    The result has an entry for each speaker: {"name", "score", "source", "candidate"}. A speaker
    below threshold gets name None, and its best person as "candidate" for the JSON output.
    """
    scores = {(s, p.name): p.score(v) for s, v in vectors.items() for p in people}
    out = {s: {"name": None, "score": None, "source": "voice", "candidate": None} for s in vectors}
    taken_people: set[str] = set()
    for (speaker, person), score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
        entry = out[speaker]
        if entry["name"] is not None or person in taken_people:
            continue
        if score >= threshold:
            entry.update(name=person, score=round(score, 3), candidate=None)
            taken_people.add(person)
        elif entry["candidate"] is None:
            entry.update(score=round(score, 3), candidate=person)
    return out
