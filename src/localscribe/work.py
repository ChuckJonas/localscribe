"""The data types, and the work folder that keeps the result of each step on disk.

Each step reads the files of the steps before it and writes its own file. A step can run again
without the steps before it.

    <out>/.work/
        media.json      the facts of the source file (step: extract)
        audio.wav       16 kHz mono audio (step: extract)
        words.json      words and segments of the speech model (step: transcribe)
        turns.json      speaker turns of the diarization model (step: diarize)
        joined.json     words with speakers, and segments by speaker (step: join)
        names.json      speaker names from voice prints and from rename (steps: join, rename)
        frames.json     the frame times, files, and notes (step: frames)
        context.txt     the notes of the user for the tasks (--context)
        clean.json      the clean text of each segment (task: cleanup)
        log.jsonl       one line for each step run, with its time
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Word:
    start: float
    end: float
    text: str
    confidence: float | None = None
    speaker: str | None = None


@dataclass
class Turn:
    speaker: str
    start: float
    end: float


@dataclass
class Segment:
    start: float
    end: float
    speaker: str | None
    text: str
    words: list[int] = field(default_factory=list)  # Indexes into the word list.


@dataclass
class Frame:
    time: float
    reason: str
    file: str = ""
    note: str = ""


class WorkDir:
    def __init__(self, out: Path):
        self.out = Path(out)
        self.dir = self.out / ".work"

    def path(self, name: str) -> Path:
        return self.dir / name

    def has(self, name: str) -> bool:
        return self.path(name).exists()

    def save(self, name: str, data) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path(name + ".tmp")
        tmp.write_text(json.dumps(to_jsonable(data), indent=1, ensure_ascii=False))
        tmp.replace(self.path(name))

    def load(self, name: str):
        path = self.path(name)
        if not path.exists():
            raise SystemExit(f"{path} does not exist. Run the step that makes it first.")
        return json.loads(path.read_text())

    @contextmanager
    def step(self, name: str, **details):
        """Logs the run time of a step to the screen and to log.jsonl."""
        self.dir.mkdir(parents=True, exist_ok=True)
        print(f"[{name}] ...", flush=True)
        start = time.perf_counter()
        status = "ok"
        try:
            yield
        except BaseException:
            status = "failed"
            raise
        finally:
            seconds = round(time.perf_counter() - start, 2)
            entry = {"step": name, "status": status, "seconds": seconds, "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                     **details}
            with self.path("log.jsonl").open("a") as f:
                f.write(json.dumps(entry) + "\n")
            print(f"[{name}] {status} in {seconds:.1f} s", flush=True)

    # Typed loaders -------------------------------------------------------------------------------

    def words(self) -> tuple[list[Word], list[Segment]]:
        data = self.load("words.json")
        return [Word(**w) for w in data["words"]], [Segment(**s) for s in data["segments"]]

    def turns(self) -> list[Turn]:
        return [Turn(**t) for t in self.load("turns.json")["turns"]]

    def joined(self) -> tuple[list[Word], list[Segment]]:
        data = self.load("joined.json")
        return [Word(**w) for w in data["words"]], [Segment(**s) for s in data["segments"]]

    def names(self) -> dict:
        """Speaker id -> {"name": str | None, "score": float | None, "source": str}."""
        return self.load("names.json") if self.has("names.json") else {}

    def frames(self) -> list[Frame]:
        if not self.has("frames.json"):
            return []
        return [Frame(**f) for f in self.load("frames.json")["frames"]]


def to_jsonable(data):
    if hasattr(data, "__dataclass_fields__"):
        return asdict(data)
    if isinstance(data, dict):
        return {k: to_jsonable(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [to_jsonable(v) for v in data]
    return data
