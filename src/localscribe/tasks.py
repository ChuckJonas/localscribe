"""Tasks: prompts that a local text model runs on a finished transcript.

A task has a name, a prompt, and an output file. The settings define the tasks in [tasks.NAME].
There are two kinds of task:

    text      The model reads the transcript and writes a new file, for example a summary.
    cleanup   The model corrects the text of each segment. The times and the speakers stay.
              The write step then makes transcript.clean.md, .srt, and .vtt.

A prompt can use these fields: {transcript}, {context}, {speakers}, {vocab}, {title}, {duration}, {date}.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from . import llm
from .config import Settings
from .frames import stamp
from .work import Segment, Word, WorkDir

FIELDS = ("transcript", "context", "speakers", "vocab", "title", "duration", "date")
KINDS = ("text", "cleanup")
CHARS_PER_TOKEN = 3.5
# The part of the context that the transcript can use. The rest is for the prompt and the answer.
INPUT_SHARE = 0.5
FILLERS = {"um", "uh", "uhm", "umm", "erm", "er", "ah", "hmm", "mm", "mhm"}


@dataclass
class Task:
    name: str
    kind: str
    prompt: str
    output: str
    model: str
    min_similarity: float = 0.6
    batch_chars: int = 6000


def names(settings: Settings) -> list[str]:
    return list(settings.get("tasks"))


def get(settings: Settings, name: str) -> Task:
    tasks = settings.get("tasks")
    if name not in tasks:
        raise SystemExit(f"There is no task '{name}'. Tasks: {', '.join(tasks)}. Add one with [tasks.{name}].")
    t = tasks[name]
    prompt = t.get("prompt", "")
    if t.get("prompt_file"):
        path = Path(t["prompt_file"]).expanduser()
        if not path.is_file():
            raise SystemExit(f"Task '{name}': the prompt file {path} does not exist.")
        prompt = path.read_text()
    if not prompt.strip():
        raise SystemExit(f"Task '{name}' has no prompt. Set prompt or prompt_file in [tasks.{name}].")
    kind = t.get("kind", "text")
    if kind not in KINDS:
        raise SystemExit(f"Task '{name}': kind must be one of {', '.join(KINDS)}, not '{kind}'.")
    return Task(name=name, kind=kind, prompt=prompt, output=t.get("output") or f"{name}.md",
                model=t.get("model") or settings.get("llm.model"),
                min_similarity=float(t.get("min_similarity", 0.6)), batch_chars=int(t.get("batch_chars", 6000)))


def check(settings: Settings, task_names: list[str]) -> None:
    """Stops before a long run when a task does not exist or has no model."""
    for name in task_names:
        if not get(settings, name).model:
            raise SystemExit(f"Task '{name}' has no model. Set it with --llm-model NAME or [llm] model. "
                             "'localscribe doctor' lists the models of the server.")


def loaded_context(settings: Settings, model: str) -> int | None:
    """The context length of a loaded model. Only LM Studio gives it. Other servers give None."""
    import urllib.request

    root = llm.endpoint_of(settings).removesuffix("/v1")
    try:
        req = urllib.request.Request(f"{root}/api/v0/models/{model}", headers=llm.headers(settings))
        with urllib.request.urlopen(req, timeout=3) as r:
            return json.load(r).get("loaded_context_length")
    except Exception:  # noqa: BLE001
        return None


def fill(prompt: str, fields: dict) -> str:
    """Puts the field values into the prompt. Other text in braces does not change."""
    return re.sub(r"\{(" + "|".join(FIELDS) + r")\}", lambda m: str(fields.get(m.group(1), "")), prompt)


# Context -----------------------------------------------------------------------------------------


def context(wd: WorkDir, text: str | None = None) -> str:
    """Notes from the user about the recording. New notes are saved, so that later tasks use them too."""
    if text is not None:
        wd.dir.mkdir(parents=True, exist_ok=True)
        wd.path("context.txt").write_text(text)
        return text
    return wd.path("context.txt").read_text() if wd.has("context.txt") else ""


# The transcript ----------------------------------------------------------------------------------


def segments_key(segments: list[Segment]) -> str:
    data = json.dumps([[s.start, s.speaker, s.text] for s in segments])
    return hashlib.sha256(data.encode()).hexdigest()[:16]


def load_clean(wd: WorkDir, segments: list[Segment]) -> dict | None:
    """The saved cleanup, when it belongs to the current segments."""
    if not wd.has("clean.json"):
        return None
    data = wd.load("clean.json")
    return data if data.get("key") == segments_key(segments) else None


def transcript_of(wd: WorkDir) -> tuple[list[Word], list[Segment], dict, bool]:
    """The words, the segments, the names, and True when the transcript has speakers."""
    words, segments = wd.joined() if wd.has("joined.json") else wd.words()
    with_speakers = wd.has("turns.json") and bool(wd.turns())
    return words, segments, wd.names(), with_speakers


def transcript_lines(segments: list[Segment], names: dict, with_speakers: bool,
                     texts: list[str] | None = None) -> list[str]:
    from .write import label

    lines = []
    for i, seg in enumerate(segments):
        text = texts[i] if texts is not None else seg.text
        if not text.strip():
            continue
        who = f" {label(seg.speaker, names)}:" if with_speakers else ""
        lines.append(f"[{stamp(seg.start)}]{who} {text.strip()}")
    return lines


def fields_of(settings: Settings, wd: WorkDir, segments: list[Segment], names: dict, with_speakers: bool,
              notes: str) -> dict:
    from .write import label

    info = wd.load("media.json") if wd.has("media.json") else {}
    duration = info.get("duration") or (segments[-1].end if segments else 0.0)
    speakers = sorted({s.speaker for s in segments if s.speaker}, key=lambda s: int(s.lstrip("S") or 0))
    return {
        "context": notes.strip(),
        "speakers": ", ".join(label(s, names) for s in speakers) if with_speakers else "not known",
        "vocab": ", ".join(settings.get("transcribe.vocab")),
        "title": info.get("name") or wd.out.name,
        "duration": stamp(duration),
        "date": time.strftime("%Y-%m-%d"),
    }


def split_lines(lines: list[str], max_chars: int) -> list[list[str]]:
    parts: list[list[str]] = [[]]
    size = 0
    for line in lines:
        if parts[-1] and size + len(line) + 1 > max_chars:
            parts.append([])
            size = 0
        parts[-1].append(line)
        size += len(line) + 1
    return [p for p in parts if p]


# Text tasks --------------------------------------------------------------------------------------


JOIN = """\
The transcript was too long for one request. So the task below ran on each part of the transcript.
The results of the parts follow the task, in order. Make one result for the whole transcript, in the
format that the task asks for. Remove items that are in more than one part.

The task:
{task}

The results of the parts:
{results}
"""


def run_text(settings: Settings, task: Task, fields: dict, lines: list[str]) -> str:
    prompt = task.prompt if "{transcript}" in task.prompt else task.prompt.rstrip() + "\n\nTranscript:\n{transcript}\n"
    budget = int(float(settings.get("llm.context_tokens")) * INPUT_SHARE * CHARS_PER_TOKEN)
    room = max(2000, budget - len(fill(prompt, {**fields, "transcript": ""})))
    parts = split_lines(lines, room)

    def ask(text: str) -> str:
        return llm.chat(settings, [{"role": "user", "content": text}], task.model)

    if len(parts) <= 1:
        return ask(fill(prompt, {**fields, "transcript": "\n".join(lines)}))
    results = []
    for i, part in enumerate(parts, 1):
        print(f"[task {task.name}] part {i}/{len(parts)}", flush=True)
        head = f"(Part {i} of {len(parts)} of the transcript.)\n"
        results.append(f"Part {i}:\n{ask(fill(prompt, {**fields, 'transcript': head + chr(10).join(part)}))}")
    task_text = fill(prompt, {**fields, "transcript": "(The results of the parts below come from the transcript.)"})
    return ask(JOIN.format(task=task_text, results="\n\n".join(results)))


# Cleanup -----------------------------------------------------------------------------------------


FORMAT = """\

Each line of the input has a number in brackets, a speaker, and the text. For example:
[12] Speaker 1: so we we was going to the um store
Return each line with the same number, in the same order. Give only the clean text after the number:
[12] So we were going to the store.
Do not join or split lines. Do not return the speaker. Return nothing else.
"""


def words_of(text: str) -> list[str]:
    return re.findall(r"[\w']+", text.lower())


def compare_words(text: str) -> list[str]:
    """The words for the similarity check: no filler words, and no word twice in a row."""
    out: list[str] = []
    for w in words_of(text):
        if w in FILLERS or (out and out[-1] == w):
            continue
        out.append(w)
    return out


def similarity(original: str, clean: str) -> float:
    """The fraction of words that the two texts have in common, in the same order."""
    a, b = compare_words(original), compare_words(clean)
    if not a or not b:
        return 1.0 if not a and not b else 0.0
    same = sum(block.size for block in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return same / max(len(a), len(b))


def parse_reply(reply: str, labels: dict[int, str]) -> dict[int, str]:
    """{number: text} from the answer. A line with no number continues the line before it."""
    out: dict[int, str] = {}
    current = None
    for line in reply.splitlines():
        m = re.match(r"\s*\[(\d+)\]\s?(.*)$", line)
        if m:
            current = int(m.group(1))
            text = m.group(2).strip()
            label = labels.get(current)
            if label and text.startswith(f"{label}:"):
                text = text[len(label) + 1:].strip()
            out[current] = text
        elif current is not None and line.strip() and not line.strip().startswith("```"):
            out[current] = f"{out[current]} {line.strip()}".strip()
    return out


def run_cleanup(settings: Settings, task: Task, fields: dict, segments: list[Segment], names: dict,
                with_speakers: bool) -> list[dict]:
    from .write import label

    system = fill(task.prompt, {**fields, "transcript": ""}) + FORMAT
    labels = {i: label(s.speaker, names) if with_speakers else "Speaker" for i, s in enumerate(segments)}
    batches, size = [[]], 0
    for i, seg in enumerate(segments):
        if batches[-1] and size + len(seg.text) > task.batch_chars:
            batches.append([])
            size = 0
        batches[-1].append(i)
        size += len(seg.text) + 20
    results: list[dict] = [{"text": s.text, "status": "same", "similarity": 1.0} for s in segments]
    for n, batch in enumerate(batches, 1):
        batch = [i for i in batch if segments[i].text.strip()]
        if not batch:
            continue
        print(f"[task {task.name}] batch {n}/{len(batches)}", flush=True)
        earlier = list(range(max(0, batch[0] - 3), batch[0]))
        user = ""
        if earlier:
            user += "Earlier text, for context only. Do not return it:\n"
            user += "\n".join(f"{labels[i]}: {results[i]['text']}" for i in earlier) + "\n\nLines:\n"
        user += "\n".join(f"[{i}] {labels[i]}: {segments[i].text}" for i in batch)
        reply = llm.chat(settings, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                         task.model)
        got = parse_reply(reply, labels)
        for i in batch:
            if i not in got:
                results[i]["status"] = "missing"
                continue
            score = round(similarity(segments[i].text, got[i]), 3)
            results[i]["similarity"] = score
            if score < task.min_similarity:
                results[i]["status"] = "rejected"
                results[i]["proposed"] = got[i]
            elif got[i] != segments[i].text:
                results[i].update(text=got[i], status="changed")
    return results


def clean_words(words: list[Word], seg: Segment, text: str) -> list[Word]:
    """Words for the clean text of a segment. A word that matches an original word gets its times.

    Other words get times between their neighbours. The result supports subtitles and frame places.
    """
    tokens = text.split()
    if not tokens:
        return []
    orig = [words[i] for i in seg.words]
    if not orig:
        step = (seg.end - seg.start) / len(tokens)
        return [Word(round(seg.start + k * step, 3), round(seg.start + (k + 1) * step, 3), t, None, seg.speaker)
                for k, t in enumerate(tokens)]

    def key(t: str) -> str:
        return re.sub(r"[^\w']", "", t.lower())

    times: list[tuple[float, float] | None] = [None] * len(tokens)
    ops = SequenceMatcher(None, [key(w.text) for w in orig], [key(t) for t in tokens], autojunk=False).get_opcodes()
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            for k in range(j2 - j1):
                times[j1 + k] = (orig[i1 + k].start, orig[i1 + k].end)
        elif tag == "replace":
            a, b = orig[i1].start, orig[i2 - 1].end
            step = (b - a) / (j2 - j1)
            for k in range(j2 - j1):
                times[j1 + k] = (a + k * step, a + (k + 1) * step)
    out = []
    last = seg.start
    for t, span in zip(tokens, times):
        a, b = span if span else (last, last)
        a = max(a, last)
        out.append(Word(round(a, 3), round(max(a, b), 3), t, None, seg.speaker))
        last = max(a, b)
    return out


def clean_transcript(words: list[Word], segments: list[Segment], clean: dict) -> tuple[list[Word], list[Segment]]:
    """The words and segments of the clean text. A segment with no clean text is left out."""
    new_words: list[Word] = []
    new_segments: list[Segment] = []
    for seg, entry in zip(segments, clean["segments"]):
        ws = clean_words(words, seg, entry["text"])
        if not ws:
            continue
        first = len(new_words)
        new_words += ws
        new_segments.append(Segment(seg.start, seg.end, seg.speaker, entry["text"], list(range(first, len(new_words)))))
    return new_words, new_segments


# Run ---------------------------------------------------------------------------------------------


def run(settings: Settings, wd: WorkDir, task_names: list[str], notes: str | None = None) -> list[Path]:
    """Runs the tasks in the given order. A cleanup task first makes the clean text for the later tasks."""
    if not (wd.has("joined.json") or wd.has("words.json")):
        raise SystemExit(f"{wd.out} has no transcript. Run localscribe on the file first.")
    tasks = [get(settings, n) for n in task_names]
    notes = context(wd, notes)
    written: list[Path] = []
    for task in tasks:
        words, segments, names_, with_speakers = transcript_of(wd)
        fields = fields_of(settings, wd, segments, names_, with_speakers, notes)
        with wd.step(f"task {task.name}", model=task.model, kind=task.kind):
            if task.kind == "cleanup":
                results = run_cleanup(settings, task, fields, segments, names_, with_speakers)
                wd.save("clean.json", {"task": task.name, "model": task.model, "output": task.output,
                                       "key": segments_key(segments), "segments": results})
                counts = {s: sum(r["status"] == s for r in results) for s in ("changed", "rejected", "missing")}
                print(f"[task {task.name}] {counts['changed']} lines changed, {counts['rejected']} rejected by "
                      f"the similarity check, {counts['missing']} not in the answer", flush=True)
                from .pipeline import write

                write(settings, wd)
                written += clean_files(wd.out, task.output)
            else:
                clean = load_clean(wd, segments)
                texts = [s["text"] for s in clean["segments"]] if clean else None
                if clean:
                    print(f"[task {task.name}] reads the clean text of task '{clean['task']}'", flush=True)
                lines = transcript_lines(segments, names_, with_speakers, texts)
                text = run_text(settings, task, fields, lines)
                path = wd.out / task.output
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text.rstrip() + "\n")
                written.append(path)
    return written


def clean_files(out: Path, output: str) -> list[Path]:
    md = out / output
    return [md, md.with_suffix(".srt"), md.with_suffix(".vtt")]
