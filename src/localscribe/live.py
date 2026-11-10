"""Live sessions: record from an input device and write the transcript while people speak.

The flow:

1. The audio source gives 16 kHz mono audio in small blocks. The session saves all audio to
   recording.wav.
2. The streaming diarization model gives speaker probabilities for each 10 ms frame. These
   frames also show where speech starts and ends.
3. When an utterance ends (a pause, or a maximum length), the speech model transcribes it.
   Each word gets the speaker whose turn covers it. The terminal prints the line, and the
   session writes transcript.live.md again.
4. Known voices get their names when a speaker has enough clean speech.
5. At the end, the normal offline pipeline runs on recording.wav. Its transcript replaces the draft.

An input device can be a microphone, or a virtual device such as BlackHole that carries the
audio of a call.
"""

from __future__ import annotations

import queue
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import join as join_mod
from .config import Settings
from .diarize import FRAME_S, turns_from_probs
from .media import SAMPLE_RATE
from .work import Segment, Word

BLOCK_S = 0.1


# Audio sources -----------------------------------------------------------------------------------


def input_devices() -> list[dict]:
    import sounddevice as sd

    default = sd.default.device[0]
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append({"index": i, "name": d["name"], "channels": d["max_input_channels"],
                        "rate": int(d["default_samplerate"]), "default": i == default})
    return out


def find_device(spec: str | None) -> dict:
    devices = input_devices()
    if not devices:
        raise SystemExit("This Mac has no audio input device.")
    if not spec:
        return next((d for d in devices if d["default"]), devices[0])
    if spec.isdigit():
        for d in devices:
            if d["index"] == int(spec):
                return d
    matches = [d for d in devices if spec.lower() in d["name"].lower()]
    if len(matches) == 1:
        return matches[0]
    names = ", ".join(f"{d['index']}: {d['name']}" for d in devices)
    raise SystemExit(f"No single input device matches '{spec}'. Input devices: {names}")


class DeviceSource:
    """Audio from an input device. PortAudio calls back on its own thread. The blocks go into a queue."""

    def __init__(self, device: dict):
        import soxr

        self.device = device
        self.rate = device["rate"]
        self._queue: queue.Queue = queue.Queue()
        self._resampler = None if self.rate == SAMPLE_RATE else soxr.ResampleStream(self.rate, SAMPLE_RATE, 1,
                                                                                    dtype="float32")
        self._stream = None
        self.overflows = 0

    def _callback(self, data, frames, time_info, status):
        if status.input_overflow:
            self.overflows += 1
        # Copy the first channel. PortAudio reuses the buffer after the callback returns.
        self._queue.put(data[:, 0].copy())

    def start(self) -> None:
        import sounddevice as sd

        self._stream = sd.InputStream(device=self.device["index"], channels=1, samplerate=self.rate,
                                      dtype="float32", blocksize=int(self.rate * BLOCK_S), callback=self._callback)
        self._stream.start()

    def read(self, timeout: float) -> np.ndarray | None:
        try:
            block = self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
        if self._resampler is not None:
            block = self._resampler.resample_chunk(block)
        return block.astype(np.float32)

    @property
    def finished(self) -> bool:
        return False

    def stop(self) -> list[np.ndarray]:
        """Stops the stream and returns the blocks that are still in the queue."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
        rest = []
        while not self._queue.empty():
            block = self._queue.get()
            rest.append(self._resampler.resample_chunk(block) if self._resampler else block)
        if self._resampler is not None:
            rest.append(self._resampler.resample_chunk(np.zeros(0, dtype=np.float32), last=True))
        return [r.astype(np.float32) for r in rest if len(r)]


class FileSource:
    """Audio from a file, in blocks, as if it came from a device. For tests and demos.

    realtime=True gives the blocks at the speed of speech. realtime=False gives them as fast as
    the session takes them.
    """

    def __init__(self, path: Path, realtime: bool):
        import tempfile

        from .media import extract_audio, load_audio

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "input.wav"
            extract_audio(Path(path), wav)
            self.audio = load_audio(wav)
        self.realtime = realtime
        self.pos = 0
        self.block = int(SAMPLE_RATE * BLOCK_S)
        self.t0 = 0.0
        self.device = {"name": f"file {Path(path).name}"}
        self.overflows = 0

    def start(self) -> None:
        self.t0 = time.monotonic()

    def read(self, timeout: float) -> np.ndarray | None:
        if self.finished:
            return None
        if self.realtime:
            due = self.t0 + (self.pos + self.block) / SAMPLE_RATE
            wait = due - time.monotonic()
            if wait > timeout:
                time.sleep(timeout)
                return None
            if wait > 0:
                time.sleep(wait)
        block = self.audio[self.pos: self.pos + self.block]
        self.pos += self.block
        return block

    @property
    def finished(self) -> bool:
        return self.pos >= len(self.audio)

    def stop(self) -> list[np.ndarray]:
        return []


# Session audio -----------------------------------------------------------------------------------


class AudioBuffer:
    """All audio of the session in one growing array."""

    def __init__(self):
        self._data = np.zeros(SAMPLE_RATE * 60, dtype=np.float32)
        self.size = 0

    def append(self, block: np.ndarray) -> None:
        need = self.size + len(block)
        if need > len(self._data):
            self._data = np.concatenate([self._data, np.zeros(max(need, len(self._data)), dtype=np.float32)])
        self._data[self.size:need] = block
        self.size = need

    @property
    def seconds(self) -> float:
        return self.size / SAMPLE_RATE

    def view(self) -> np.ndarray:
        return self._data[: self.size]

    def clip(self, start: float, end: float) -> np.ndarray:
        a = max(0, int(start * SAMPLE_RATE))
        b = min(self.size, int(end * SAMPLE_RATE))
        return self._data[a:b].copy()


# Utterances --------------------------------------------------------------------------------------


@dataclass
class Utterance:
    start: float
    end: float


class Segmenter:
    """Finds utterances in the speaker probabilities.

    A frame is speech when any speaker has a probability of threshold or more. An utterance ends
    at a pause of silence_s or more. An utterance longer than max_s is cut at the quietest frame of
    its last 3 seconds, so that a long monologue still appears in the transcript.
    """

    def __init__(self, threshold: float = 0.5, silence_s: float = 0.6, max_s: float = 25.0, min_s: float = 0.3):
        self.threshold, self.silence_s, self.max_s, self.min_s = threshold, silence_s, max_s, min_s
        self.scanned = 0  # The next frame to look at.
        self.open_at: int | None = None  # The first frame of the open utterance.
        self.quiet_from: int | None = None  # The first frame of the current pause.

    def update(self, probs: np.ndarray) -> list[Utterance]:
        """Looks at the frames that are new since the last call. probs holds all frames of the session."""
        out: list[Utterance] = []
        activity = probs.max(axis=1) if len(probs) else np.zeros(0)
        silence_frames = int(round(self.silence_s / FRAME_S))
        max_frames = int(round(self.max_s / FRAME_S))
        for i in range(self.scanned, len(activity)):
            speech = activity[i] >= self.threshold
            if self.open_at is None:
                if speech:
                    self.open_at, self.quiet_from = i, None
                continue
            if speech:
                self.quiet_from = None
            elif self.quiet_from is None:
                self.quiet_from = i
            if self.quiet_from is not None and i - self.quiet_from + 1 >= silence_frames:
                self._close(self.open_at, self.quiet_from, out)
                self.open_at, self.quiet_from = None, None
            elif i - self.open_at >= max_frames:
                window = activity[max(self.open_at, i - 300): i + 1]
                cut = max(self.open_at, i - 300) + int(np.argmin(window))
                self._close(self.open_at, cut, out)
                self.open_at, self.quiet_from = cut, None
        self.scanned = len(activity)
        return out

    def finish(self) -> list[Utterance]:
        """Closes the open utterance at the end of the session."""
        out: list[Utterance] = []
        if self.open_at is not None:
            end = self.quiet_from if self.quiet_from is not None else self.scanned
            self._close(self.open_at, end, out)
            self.open_at = None
        return out

    def _close(self, a: int, b: int, out: list[Utterance]) -> None:
        if (b - a) * FRAME_S >= self.min_s:
            out.append(Utterance(round(a * FRAME_S, 2), round(b * FRAME_S, 2)))


# The session -------------------------------------------------------------------------------------


class LiveSession:
    PAD_S = 0.3  # Audio before and after an utterance, so that the first and the last word are complete.

    def __init__(self, settings: Settings, out: Path, source, duration: float | None = None, quiet: bool = False):
        self.settings = settings
        self.out = Path(out)
        self.source = source
        self.duration = duration
        self.quiet = quiet
        self.audio = AudioBuffer()
        self.probs = np.zeros((0, 8), dtype=np.float32)
        self.words: list[Word] = []
        self.segments: list[Segment] = []
        self.names: dict = {}
        self.segmenter = Segmenter(threshold=float(settings.get("diarize.threshold")),
                                   silence_s=float(settings.get("live.silence")),
                                   max_s=float(settings.get("live.max_utterance")))
        self._checked: dict[str, float] = {}  # Speaker -> seconds of clean speech at the last voice check.
        self._vectors: dict[str, np.ndarray] = {}
        self.writer = None

    # Setup ---------------------------------------------------------------------------------------

    def load(self) -> None:
        from .diarize import StreamingDiarizer
        from .stt import ClipTranscriber
        from .voices import VoiceStore

        self.log("Loading the models ...")
        self.diarizer = StreamingDiarizer(self.settings)
        self.transcriber = ClipTranscriber(self.settings, self.settings.get("models.stt"))
        # Load the speech model now, so that the first utterance does not wait for it.
        self.transcriber(np.zeros(SAMPLE_RATE, dtype=np.float32), 0.0)
        self.people = VoiceStore(self.settings.voices_dir).people()
        self.encoder = None
        if self.people:
            from .voices import Ecapa

            self.encoder = Ecapa(self.settings)

    def log(self, text: str) -> None:
        if not self.quiet:
            print(text, flush=True)

    # The loop ------------------------------------------------------------------------------------

    def run(self) -> Path:
        import soundfile

        self.out.mkdir(parents=True, exist_ok=True)
        self.load()
        recording = self.out / "recording.wav"
        self.writer = soundfile.SoundFile(str(recording), "w", samplerate=SAMPLE_RATE, channels=1, subtype="PCM_16")
        self.source.start()
        self.log(f"Listening on: {self.source.device['name']}. Press Ctrl+C to stop.\n")
        last_flush = time.monotonic()
        warned_silent = False
        try:
            while True:
                block = self.source.read(timeout=BLOCK_S)
                if block is None:
                    if self.source.finished:
                        break
                    continue
                self.take(block)
                if time.monotonic() - last_flush > 5:
                    self.writer.flush()
                    last_flush = time.monotonic()
                if not warned_silent and self.audio.seconds > 5 and not np.any(self.audio.view()):
                    warned_silent = True
                    self.log("The input is silent. Check the microphone permission of this terminal app in "
                             "System Settings > Privacy & Security > Microphone.")
                if self.duration and self.audio.seconds >= self.duration:
                    break
        except KeyboardInterrupt:
            self.log("\nStopping ...")
        finally:
            for block in self.source.stop():
                self.take(block)
            self.finish()
            self.writer.close()
        if getattr(self.source, "overflows", 0):
            self.log(f"Note: the audio device dropped {self.source.overflows} blocks.")
        return recording

    def take(self, block: np.ndarray) -> None:
        self.audio.append(block)
        self.writer.write(block)
        new = self.diarizer.feed(block)
        if new is not None:
            self.add_probs(new)
            for u in self.segmenter.update(self.probs):
                self.transcribe(u)
            self.check_voices()

    def finish(self) -> None:
        new = self.diarizer.flush()
        if new is not None:
            self.add_probs(new)
        for u in self.segmenter.update(self.probs) + self.segmenter.finish():
            self.transcribe(u)
        self.check_voices(force=True)
        self.write_draft()

    def add_probs(self, new: np.ndarray) -> None:
        if new.shape[1] != self.probs.shape[1]:
            self.probs = np.zeros((0, new.shape[1]), dtype=np.float32)
        self.probs = np.concatenate([self.probs, new.astype(np.float32)])

    # Words and speakers --------------------------------------------------------------------------

    def turns(self):
        return turns_from_probs(self.probs, float(self.settings.get("diarize.threshold")))

    def transcribe(self, u: Utterance) -> None:
        start = max(0.0, u.start - self.PAD_S)
        clip = self.audio.clip(start, u.end + self.PAD_S)
        previous = " ".join(w.text for w in self.words[-40:])
        words = [w for w in self.transcriber(clip, start, previous) if w.end > u.start - self.PAD_S]
        if not words:
            return
        join_mod.assign(words, self.turns())
        first = len(self.words)
        self.words += words
        seg = Segment(words[0].start, words[-1].end, None, "", list(range(first, len(self.words))))
        new_segments = join_mod.resegment(self.words, [seg])
        for s in new_segments:
            self.print_segment(s)
        self.segments = join_mod.merge_same_speaker(self.words, self.segments + new_segments)
        self.write_draft()

    def print_segment(self, s: Segment) -> None:
        from .frames import stamp
        from .write import label

        self.log(f"{label(s.speaker, self.names):>14}  [{stamp(s.start)}]  {s.text}")

    def check_voices(self, force: bool = False) -> None:
        """Names speakers with the voice prints when they have new clean speech."""
        if self.encoder is None:
            return
        from .voices import clean_spans, match, speaker_vector

        turns = self.turns()
        changed = False
        for s in sorted({t.speaker for t in turns}):
            seconds = sum(b - a for a, b in clean_spans(turns, s, 1.0))
            last = self._checked.get(s)
            if seconds < 3.0 or (last is not None and seconds < last + 5.0 and not force) or (last or 0) >= 60:
                continue
            v = speaker_vector(self.encoder, self.audio.view(), turns, s)
            if v is not None:
                self._vectors[s] = v
                self._checked[s] = seconds
                changed = True
        if not changed:
            return
        found = match(self._vectors, self.people, float(self.settings.get("voices.threshold")))
        for s, entry in found.items():
            old = (self.names.get(s) or {}).get("name")
            self.names[s] = entry
            if entry.get("name") and entry["name"] != old:
                self.log(f"{'':>14}  [names] Speaker {s.lstrip('S')} is {entry['name']} ({entry['score']})")

    def write_draft(self) -> None:
        from .write import build_markdown

        text = build_markdown("live session", self.audio.seconds, self.words, self.segments, self.names, [],
                              float(self.settings.get("transcribe.low_confidence")))
        (self.out / "transcript.live.md").write_text(text)


def run(settings: Settings, out: Path, source, duration: float | None, final: bool, quiet: bool = False) -> list[Path]:
    from . import pipeline

    session = LiveSession(settings, out, source, duration, quiet)
    recording = session.run()
    draft = out / "transcript.live.md"
    if session.audio.seconds < 1.0:
        print("The session has less than 1 second of audio. No transcript.")
        return [recording]
    if not final:
        return [recording, draft]
    print("\nFinal pass on the full recording ...", flush=True)
    settings.set("frames.mode", "none")
    files = pipeline.run(settings, recording, out, fresh=True)
    return [recording, draft, *files]
