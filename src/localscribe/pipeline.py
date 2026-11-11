"""The steps of a run. Each step reads the work folder and writes its own file to it.

A full run reuses a saved step result when the inputs of the step did not change. For example,
a second run with a new frame mode does not transcribe the audio again. Use --fresh to run every step.
"""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import frames as frames_mod
from . import join as join_mod
from . import media
from .config import Settings
from .work import Turn, WorkDir


# Step 1: extract ---------------------------------------------------------------------------------


def source_key(source: Path) -> dict:
    st = source.stat()
    return {"file": str(source.resolve()), "size": st.st_size, "mtime": int(st.st_mtime)}


def extract(settings: Settings, source: Path, wd: WorkDir, fresh: bool = False) -> dict:
    """Reads a video or audio file. A file with no video stream gets no frames."""
    source = Path(source)
    if not source.is_file():
        raise SystemExit(f"{source} does not exist.")
    key = source_key(source)
    if not fresh and wd.has("media.json") and wd.has("audio.wav"):
        saved = wd.load("media.json")
        if all(saved.get(k) == v for k, v in key.items()):
            print("[extract] reused", flush=True)
            return saved
    with wd.step("extract"):
        info = media.probe(source)
        if not info["has_audio"]:
            raise SystemExit(f"{source} has no audio stream.")
        wd.dir.mkdir(parents=True, exist_ok=True)
        media.extract_audio(source, wd.path("audio.wav"))
        data = {**key, "name": source.name, **info}
        wd.save("media.json", data)
    return data


# Steps 2 and 3: transcribe and diarize -----------------------------------------------------------


def transcribe(settings: Settings, wd: WorkDir, fresh: bool = False) -> None:
    from . import stt

    model = settings.get("models.stt")
    key = {"model": model, "vocab": settings.get("transcribe.vocab"), "language": settings.get("transcribe.language")}
    if not fresh and wd.has("words.json"):
        saved = wd.load("words.json")
        if all(saved.get(k) == v for k, v in key.items()):
            print("[transcribe] reused", flush=True)
            return
    with wd.step("transcribe", model=model):
        words, segments = stt.transcribe(settings, wd.path("audio.wav"), model)
        wd.save("words.json", {**key, "words": words, "segments": segments})
    print(f"[transcribe] {len(words)} words", flush=True)


def diarize(settings: Settings, wd: WorkDir, fresh: bool = False) -> None:
    from . import diarize as diar

    model = settings.get("models.diarize")
    key = {"model": model, "threshold": settings.get("diarize.threshold")}
    if not fresh and wd.has("turns.json"):
        saved = wd.load("turns.json")
        if all(saved.get(k) == v for k, v in key.items()):
            print("[diarize] reused", flush=True)
            return
    # New turns give new speaker ids. The old names do not apply to them.
    wd.path("names.json").unlink(missing_ok=True)
    if model == "none":
        wd.save("turns.json", {**key, "turns": []})
        return
    with wd.step("diarize", model=model):
        turns = diar.diarize(settings, wd.path("audio.wav"), model)
        wd.save("turns.json", {**key, "turns": turns})
    print(f"[diarize] {len(turns)} turns, {len({t.speaker for t in turns})} speakers", flush=True)


# Step 4: join ------------------------------------------------------------------------------------


def join(settings: Settings, wd: WorkDir, use_voices: bool = True) -> None:
    with wd.step("join"):
        words, segments = wd.words()
        turns = wd.turns()
        join_mod.assign(words, turns)
        new_segments = join_mod.resegment(words, segments) if turns else segments
        wd.save("joined.json", {"words": words, "segments": new_segments})
    if turns and use_voices:
        name_speakers(settings, wd, turns)


def name_speakers(settings: Settings, wd: WorkDir, turns: list[Turn]) -> None:
    """Matches each speaker with the voice prints. A name that a person gave with rename always stays."""
    from .voices import VoiceStore

    store = VoiceStore(settings.voices_dir)
    people = store.people()
    names = wd.names()
    speakers = sorted({t.speaker for t in turns}, key=lambda s: int(s.lstrip("S")))
    manual = {s for s, e in names.items() if e.get("source") == "manual"}
    open_speakers = [s for s in speakers if s not in manual]
    if not people or not open_speakers:
        return
    with wd.step("names", people=len(people)):
        from .voices import Ecapa, match, speaker_vector

        encoder = Ecapa(settings)
        audio = media.load_audio(wd.path("audio.wav"))
        vectors = {}
        for s in open_speakers:
            v = speaker_vector(encoder, audio, turns, s)
            if v is not None:
                vectors[s] = v
        taken = {names[s]["name"] for s in manual if names[s].get("name")}
        found = match(vectors, [p for p in people if p.name not in taken], settings.get("voices.threshold"))
        for s in open_speakers:
            names[s] = found.get(s, {"name": None, "score": None, "source": "voice", "candidate": None})
        wd.save("names.json", names)
    for s in open_speakers:
        e = names[s]
        if e.get("name"):
            print(f"[names] {s} = {e['name']} ({e['score']})", flush=True)
        elif e.get("candidate"):
            print(f"[names] {s}: no match. Closest: {e['candidate']} ({e['score']})", flush=True)


# Step 5: frames ----------------------------------------------------------------------------------


def frame_options(settings: Settings) -> dict:
    return {k: settings.get(f"frames.{k}") for k in ("every", "scene", "min_gap", "max_gap", "cue_words")}


def capture(settings: Settings, wd: WorkDir, at: list[float] | None = None) -> None:
    info = wd.load("media.json")
    mode = settings.get("frames.mode")
    folder = wd.out / "frames"
    if folder.exists():
        shutil.rmtree(folder)
    if mode == "none" or not info.get("has_video"):
        wd.save("frames.json", {"mode": mode, "frames": []})
        return
    video = Path(info["file"])
    if not video.exists():
        raise SystemExit(f"The source video {video} is not there any more. The frames step needs it.")
    words, segments = wd.joined() if wd.has("joined.json") else wd.words()
    duration = info.get("duration") or (words[-1].end if words else 0.0)
    with wd.step("frames", mode=mode):
        scenes = None
        if mode in ("scene", "auto"):
            scenes = media.scene_changes(video, settings.get("frames.scene"))
        chosen = frames_mod.pick(mode, duration, frame_options(settings), words, segments, scenes, at)
        # A frame exactly at the end of the file has no picture.
        chosen = [f for f in chosen if f.time < max(0.0, duration - 0.05)]
        folder.mkdir(parents=True, exist_ok=True)
        taken: set[str] = set()
        for f in chosen:
            f.file = frames_mod.file_name(f, taken)
            media.grab_frame(video, f.time, folder / f.file, int(settings.get("frames.max_width")))
        chosen = [f for f in chosen if (folder / f.file).exists()]
        kept = frames_mod.dedupe(chosen, folder, float(settings.get("frames.dedupe")))
        print(f"[frames] {len(chosen)} taken, {len(kept)} kept after deduplication", flush=True)
        wd.save("frames.json", {"mode": mode, "frames": kept})
    if settings.get("describe.enabled") and kept:
        describe_frames(settings, wd, words)


def describe_frames(settings: Settings, wd: WorkDir, words) -> None:
    from .describe import describe

    frames = wd.frames()
    with wd.step("describe", frames=len(frames)):
        for i, f in enumerate(frames, 1):
            near = " ".join(w.text for w in words if f.time - 8 <= w.start <= f.time + 4)
            f.note = describe(settings, wd.out / "frames" / f.file, near[:400])
            print(f"[describe] {i}/{len(frames)} {f.file}: {f.note}", flush=True)
        wd.save("frames.json", {"mode": settings.get("frames.mode"), "frames": frames})


# Step 6: write -----------------------------------------------------------------------------------


def write(settings: Settings, wd: WorkDir) -> list[Path]:
    from .write import write_all

    info = wd.load("media.json")
    words, segments = wd.joined() if wd.has("joined.json") else wd.words()
    turns = wd.turns() if wd.has("turns.json") else []
    models = {"stt": wd.load("words.json").get("model"),
              "diarize": wd.load("turns.json").get("model") if wd.has("turns.json") else None}
    source = {k: info.get(k) for k in ("file", "name", "duration", "fps", "width", "height")}
    with wd.step("write"):
        files = write_all(wd.out, source, words, segments, turns, wd.names(), wd.frames(), models,
                          float(settings.get("transcribe.low_confidence")))
        files += write_clean_text(wd, source, words, segments, bool(turns))
    return files


def write_clean_text(wd: WorkDir, source: dict, words, segments, with_speakers: bool) -> list[Path]:
    """The files of the last cleanup task, when its text belongs to the current transcript."""
    from . import tasks
    from .write import write_clean

    if not wd.has("clean.json"):
        return []
    clean = tasks.load_clean(wd, segments)
    if clean is None:
        print("[write] The clean text is from an older transcript. Run the cleanup task again.", flush=True)
        return []
    clean_words, clean_segments = tasks.clean_transcript(words, segments, clean)
    return write_clean(wd.out / clean["output"], source, clean_words, clean_segments, wd.names(), wd.frames(),
                       with_speakers)


# All steps ---------------------------------------------------------------------------------------


def run(settings: Settings, source: Path, out: Path, fresh: bool = False, at: list[float] | None = None) -> list[Path]:
    wd = WorkDir(out)
    extract(settings, source, wd, fresh)
    # The speech model runs on the GPU with MLX. The diarization model runs on the CPU. They run at the same time.
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(transcribe, settings, wd, fresh), pool.submit(diarize, settings, wd, fresh)]
        for job in jobs:
            job.result()
    join(settings, wd)
    capture(settings, wd, at)
    return write(settings, wd)


# Rename and remember -----------------------------------------------------------------------------


def parse_mapping(pairs: list[str]) -> dict[str, str]:
    """Parses ["1=Alice", "S2=Bob", "3="] to {"S1": "Alice", "S2": "Bob", "S3": ""}."""
    out = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"'{pair}' is not SPEAKER=NAME, for example 1=Alice.")
        key, name = pair.split("=", 1)
        key = key.strip().upper()
        if not key.startswith("S"):
            key = f"S{key}"
        out[key] = name.strip()
    return out


def rename(settings: Settings, wd: WorkDir, mapping: dict[str, str], remember: bool) -> None:
    turns = wd.turns()
    known = {t.speaker for t in turns}
    for s in mapping:
        if s not in known:
            raise SystemExit(f"There is no speaker {s}. Speakers: {', '.join(sorted(known)) or 'none'}.")
    names = wd.names()
    for s, name in mapping.items():
        if name:
            names[s] = {"name": name, "score": None, "source": "manual", "candidate": None}
        else:
            names.pop(s, None)
    wd.save("names.json", names)
    if remember:
        remember_voices(settings, wd, {s: n for s, n in mapping.items() if n}, turns)
    write(settings, wd)


def remember_voices(settings: Settings, wd: WorkDir, mapping: dict[str, str], turns: list[Turn]) -> None:
    from .voices import Ecapa, VoiceStore, sample_vector

    store = VoiceStore(settings.voices_dir)
    encoder = Ecapa(settings)
    audio = media.load_audio(wd.path("audio.wav"))
    source = wd.load("media.json").get("name", "")
    for s, name in mapping.items():
        vector, seconds = sample_vector(encoder, audio, turns, s, float(settings.get("voices.min_turn")))
        if vector is None:
            print(f"[voices] {name}: {s} has no clean speech of {settings.get('voices.min_turn')} s or more. "
                  "No sample saved.", flush=True)
            continue
        person = store.add_sample(name, vector, source, seconds, int(settings.get("voices.max_samples")))
        print(f"[voices] {name}: saved a sample of {seconds} s. The print has {len(person.samples)} samples.",
              flush=True)
