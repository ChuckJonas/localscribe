"""The output files: transcript.json, transcript.md, transcript.srt, and transcript.vtt."""

from __future__ import annotations

import json
from pathlib import Path

from . import __version__
from .frames import stamp
from .join import speakers_in
from .work import Frame, Segment, Word, to_jsonable


def label(speaker: str | None, names: dict) -> str:
    """The display name: the confirmed or matched name, else "Speaker N"."""
    if speaker is None:
        return "Unknown speaker"
    entry = names.get(speaker) or {}
    if entry.get("name"):
        return entry["name"]
    return f"Speaker {speaker.lstrip('S')}" if speaker.startswith("S") else speaker


def word_text(w: Word, low_confidence: float) -> str:
    if low_confidence > 0 and w.confidence is not None and w.confidence < low_confidence:
        return f"{w.text}(?)"
    return w.text


def build_json(source: dict, words: list[Word], segments: list[Segment], turns: list, names: dict,
               frames: list[Frame], models: dict) -> dict:
    speakers = [{"id": s, "label": label(s, names), **(names.get(s) or {})} for s in speakers_in(words)]
    return {
        "localscribe": __version__,
        "source": source,
        "models": models,
        "speakers": speakers,
        "segments": [{"start": s.start, "end": s.end, "speaker": s.speaker, "label": label(s.speaker, names),
                      "text": s.text, "words": [s.words[0], s.words[-1] + 1] if s.words else []}
                     for s in segments],
        "words": to_jsonable(words),
        "turns": to_jsonable(turns),
        "frames": to_jsonable(frames),
    }


def build_markdown(title: str, duration: float | None, words: list[Word], segments: list[Segment], names: dict,
                   frames: list[Frame], low_confidence: float, with_speakers: bool = True) -> str:
    lines = [f"# Transcript: {title}", ""]
    meta = []
    if duration:
        meta.append(f"Duration {stamp(duration)}")
    ids = speakers_in(words)
    if ids and with_speakers:
        meta.append("Speakers: " + ", ".join(label(s, names) for s in ids))
    if frames:
        meta.append(f"{len(frames)} screen captures")
    if meta:
        lines += [" · ".join(meta), ""]
    if low_confidence > 0:
        lines += [f"Words marked (?) have a confidence below {low_confidence}.", ""]

    pending = sorted(frames, key=lambda f: f.time)
    fi = 0

    def frame_lines(f: Frame) -> list[str]:
        out = [f"![{stamp(f.time)} {f.reason}](frames/{f.file})"]
        if f.note:
            out.append(f"*Screen: {f.note}*")
        return out + [""]

    for seg in segments:
        # Frames before this segment.
        while fi < len(pending) and pending[fi].time <= seg.start:
            lines += frame_lines(pending[fi])
            fi += 1
        head = f"**{label(seg.speaker, names)}** [{stamp(seg.start)}]" if with_speakers else f"[{stamp(seg.start)}]"
        part: list[str] = []
        for i in seg.words:
            w = words[i]
            # A frame inside the segment splits the text at its time.
            if fi < len(pending) and pending[fi].time <= w.start and part:
                lines += [f"{head} {' '.join(part)}", ""]
                while fi < len(pending) and pending[fi].time <= w.start:
                    lines += frame_lines(pending[fi])
                    fi += 1
                head, part = f"[{stamp(w.start)}]", []
            part.append(word_text(w, low_confidence))
        if part:
            lines += [f"{head} {' '.join(part)}", ""]
    while fi < len(pending):
        lines += frame_lines(pending[fi])
        fi += 1
    return "\n".join(lines).rstrip() + "\n"


def cues(words: list[Word], segments: list[Segment], max_s: float = 7.0, max_chars: int = 84) -> list[tuple]:
    """Subtitle cues: (start, end, speaker, text). A cue never holds two speakers.

    A long segment splits into the fewest cues that fit the limits, with about the same length each.
    """
    import math

    def text(ws: list[Word]) -> str:
        return " ".join(w.text for w in ws)

    out = []
    for seg in segments:
        ws = [words[i] for i in seg.words]
        if not ws:
            continue
        n = max(1, math.ceil(len(text(ws)) / max_chars), math.ceil((ws[-1].end - ws[0].start) / max_s))
        start = 0
        for part in range(n, 0, -1):
            # Each of the remaining parts gets an equal share of the remaining characters.
            rest = ws[start:]
            target = len(text(rest)) / part
            end = start + 1
            while part > 1 and end < len(ws) and len(text(ws[start:end + 1])) <= target + 0.5 * len(ws[end].text):
                end += 1
            if part == 1:
                end = len(ws)
            chunk = ws[start:end]
            out.append((chunk[0].start, chunk[-1].end, seg.speaker, text(chunk)))
            start = end
            if start >= len(ws):
                break
    return out


def srt_time(t: float, sep: str = ",") -> str:
    ms = int(round(max(0.0, t) * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def build_srt(words: list[Word], segments: list[Segment], names: dict, with_speakers: bool) -> str:
    blocks = []
    for n, (a, b, speaker, text) in enumerate(cues(words, segments), 1):
        if with_speakers:
            text = f"{label(speaker, names)}: {text}"
        blocks.append(f"{n}\n{srt_time(a)} --> {srt_time(b)}\n{text}\n")
    return "\n".join(blocks)


def build_vtt(words: list[Word], segments: list[Segment], names: dict, with_speakers: bool) -> str:
    blocks = ["WEBVTT\n"]
    for a, b, speaker, text in cues(words, segments):
        if with_speakers:
            text = f"<v {label(speaker, names)}>{text}"
        blocks.append(f"{srt_time(a, '.')} --> {srt_time(b, '.')}\n{text}\n")
    return "\n".join(blocks)


def write_all(out: Path, source: dict, words: list[Word], segments: list[Segment], turns: list, names: dict,
              frames: list[Frame], models: dict, low_confidence: float) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    with_speakers = bool(turns)
    files = {
        "transcript.json": json.dumps(build_json(source, words, segments, turns, names, frames, models), indent=1,
                                      ensure_ascii=False),
        "transcript.md": build_markdown(Path(source.get("file", "source")).name, source.get("duration"), words,
                                        segments, names, frames, low_confidence, with_speakers),
        "transcript.srt": build_srt(words, segments, names, with_speakers),
        "transcript.vtt": build_vtt(words, segments, names, with_speakers),
    }
    written = []
    for name, text in files.items():
        (out / name).write_text(text)
        written.append(out / name)
    return written


def write_clean(md: Path, source: dict, words: list[Word], segments: list[Segment], names: dict,
                frames: list[Frame], with_speakers: bool) -> list[Path]:
    """The clean transcript of a cleanup task: Markdown, SRT, and VTT. It has no confidence marks."""
    title = f"{Path(source.get('file', 'source')).name} (clean)"
    files = {
        md: build_markdown(title, source.get("duration"), words, segments, names, frames, 0.0, with_speakers),
        md.with_suffix(".srt"): build_srt(words, segments, names, with_speakers),
        md.with_suffix(".vtt"): build_vtt(words, segments, names, with_speakers),
    }
    for path, text in files.items():
        path.write_text(text)
    return list(files)
