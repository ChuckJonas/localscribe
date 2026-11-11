"""The command line interface.

    localscribe FILE [options]               run all steps on a video or audio file
    localscribe live [--device NAME]         record and transcribe while people speak
    localscribe rename OUT 1=Alice --remember
    localscribe task OUT summary actions     run prompts with a local text model
    localscribe voices list | add | remove
    localscribe models list | pull
    localscribe doctor
    localscribe config show | init
    localscribe extract | transcribe | diarize | join | frames | write   run one step
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from . import config as config_mod

COMMANDS = {"run", "live", "extract", "transcribe", "diarize", "join", "frames", "write", "rename", "task", "voices",
            "models", "doctor", "config"}


def split_list(text: str) -> list[str]:
    """Reads "a, b, c", or "@file.txt" with one entry on each line."""
    if text.startswith("@"):
        lines = Path(text[1:]).expanduser().read_text().splitlines()
        return [x.strip() for x in lines if x.strip() and not x.strip().startswith("#")]
    return [x.strip() for x in text.split(",") if x.strip()]


# Options -----------------------------------------------------------------------------------------


def add_common(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("settings")
    g.add_argument("--hf-home", help="The Hugging Face cache folder to use. Overrides the config file.")
    g.add_argument("--offline", action="store_true", default=None, help="Never download a model.")
    g.add_argument("--voices", metavar="DIR", help="The folder of the voice prints.")


def add_model_options(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("models")
    g.add_argument("--stt", help="Speech model: whisper-turbo (default), whisper-large, parakeet.")
    g.add_argument("--diarize", help="Diarization model: nemotron (default), none.")
    g.add_argument("--language", help="The language code, for example en. Default: detect.")
    g.add_argument("--vocab", help="Names and brands for the speech model: \"Acme, Kubernetes\" or @words.txt.")
    g.add_argument("--diarize-device", help="The compute device of the diarization model: cpu (default) or mps.")


def add_frame_options(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("frames")
    g.add_argument("--frames", dest="frame_mode", help="auto (default), scene, transcript, interval, times, none.")
    g.add_argument("--every", type=float, help="Seconds between frames in interval mode.")
    g.add_argument("--scene", type=float, help="The fraction of the picture that must change for a scene frame. Default 0.005.")
    g.add_argument("--min-gap", type=float, help="Minimum seconds between two frames.")
    g.add_argument("--max-gap", type=float, help="Maximum seconds without a frame, in auto mode.")
    g.add_argument("--dedupe", type=float, help="Drop a frame when less than this fraction of the picture changed. Default 0.003. 0: off.")
    g.add_argument("--at", help="Frame times for times mode: 00:01:30,00:04:10.")
    g.add_argument("--describe", action="store_true", default=None, help="Write a note for each frame with a local vision model.")
    g.add_argument("--no-describe", dest="describe", action="store_false")
    g.add_argument("--describe-model", help="The vision model on the server, for example qwen/qwen3.5-4b.")


def add_llm_options(p: argparse.ArgumentParser, after_run: bool = True) -> None:
    g = p.add_argument_group("tasks")
    if after_run:
        g.add_argument("--tasks", help="Tasks to run at the end, for example cleanup,summary,actions.")
        g.add_argument("--no-tasks", dest="tasks", action="store_const", const="", help="Run no tasks at the end.")
    g.add_argument("--context", help="Notes about the recording for the tasks: \"Weekly sync of the web team\" "
                                     "or @notes.md. The output folder keeps the notes for later tasks.")
    g.add_argument("--llm-model", help="The text model on the server, for example qwen/qwen3-32b.")
    g.add_argument("--llm-endpoint", help="The server address. Default: http://localhost:1234/v1 (LM Studio).")


def read_context(args) -> str | None:
    text = getattr(args, "context", None)
    if text is None:
        return None
    return Path(text[1:]).expanduser().read_text() if text.startswith("@") else text


def apply_args(settings: config_mod.Settings, args: argparse.Namespace) -> None:
    pairs = {
        "hf_home": "cache.hf_home", "offline": "cache.offline", "voices": "voices.dir",
        "stt": "models.stt", "diarize": "models.diarize", "language": "transcribe.language",
        "diarize_device": "diarize.device", "frame_mode": "frames.mode", "every": "frames.every", "scene": "frames.scene",
        "min_gap": "frames.min_gap", "max_gap": "frames.max_gap", "dedupe": "frames.dedupe",
        "describe": "describe.enabled", "describe_model": "describe.model",
        "live_device": "live.device", "live_final": "live.final",
        "llm_model": "llm.model", "llm_endpoint": "llm.endpoint",
    }
    for attr, key in pairs.items():
        value = getattr(args, attr, None)
        if value is not None:
            settings.set(key, value)
    if getattr(args, "vocab", None):
        settings.set("transcribe.vocab", split_list(args.vocab))
    if getattr(args, "at", None):
        settings.set("frames.mode", "times")
    if getattr(args, "tasks", None) is not None:
        settings.set("llm.after_run", split_list(args.tasks))


def at_times(args) -> list[float] | None:
    from .frames import parse_time

    return [parse_time(t) for t in args.at.split(",")] if getattr(args, "at", None) else None


# The parser --------------------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="localscribe", description="Turn a video or audio file into a transcript with word times, speaker names, and screen captures.")
    p.add_argument("--version", action="version", version=f"localscribe {__version__}")
    sub = p.add_subparsers(dest="command", metavar="COMMAND")

    r = sub.add_parser("run", help="Run all steps on a video or audio file. This is the default command.")
    r.add_argument("file", type=Path, help="A video or audio file. Any format that ffmpeg reads.")
    r.add_argument("--out", type=Path, help="The output folder. Default: the file name, in the current folder.")
    r.add_argument("--fresh", action="store_true", help="Run every step again. Do not reuse saved results.")
    add_model_options(r)
    add_frame_options(r)
    add_llm_options(r)
    add_common(r)

    lv = sub.add_parser("live", help="Record from an input device and transcribe while people speak.")
    lv.add_argument("--out", type=Path, help="The output folder. Default: live-DATE-TIME in the current folder.")
    lv.add_argument("--device", dest="live_device", help="A part of the input device name, or its number.")
    lv.add_argument("--list-devices", action="store_true", help="List the input devices and stop.")
    lv.add_argument("--duration", type=float, help="Stop after this many seconds.")
    lv.add_argument("--final", dest="live_final", action="store_true", default=None,
                    help="Run the offline pipeline on the recording at the end. This is the default.")
    lv.add_argument("--no-final", dest="live_final", action="store_false", help="Keep only the live draft.")
    lv.add_argument("--input-file", type=Path, help="Use a file as the input, for tests and demos.")
    lv.add_argument("--fast", action="store_true", help="With --input-file: do not wait for real time.")
    add_model_options(lv)
    add_llm_options(lv)
    add_common(lv)

    e = sub.add_parser("extract", help="Step 1: write the audio and read the media facts.")
    e.add_argument("file", type=Path)
    e.add_argument("--out", type=Path)
    add_common(e)

    for name, text, extra in [
        ("transcribe", "Step 2: speech to text with word times.", add_model_options),
        ("diarize", "Step 3: who spoke when.", add_model_options),
        ("join", "Step 4: give each word a speaker, and match voice prints.", None),
        ("frames", "Step 5: take the screen captures.", add_frame_options),
        ("write", "Step 6: write the output files.", None),
    ]:
        s = sub.add_parser(name, help=text)
        s.add_argument("out", type=Path, help="The output folder of an earlier run or extract.")
        if extra:
            extra(s)
        add_common(s)

    rn = sub.add_parser("rename", help="Name speakers: localscribe rename OUT 1=Alice 2=Bob [--remember].")
    rn.add_argument("out", type=Path)
    rn.add_argument("names", nargs="+", metavar="SPEAKER=NAME", help="For example 1=Alice. 1= removes the name.")
    rn.add_argument("--remember", action="store_true", help="Also save a voice sample of each named speaker.")
    add_common(rn)

    t = sub.add_parser("task", help="Run tasks with a local text model: localscribe task OUT summary actions.")
    t.add_argument("out", type=Path, nargs="?", help="The output folder of an earlier run.")
    t.add_argument("names", nargs="*", metavar="TASK", help="The tasks to run, in order. Default: [llm] after_run.")
    t.add_argument("--list", action="store_true", help="List the tasks and stop.")
    add_llm_options(t, after_run=False)
    add_common(t)

    v = sub.add_parser("voices", help="Manage voice prints.")
    vs = v.add_subparsers(dest="voices_command", metavar="ACTION", required=True)
    vl = vs.add_parser("list", help="List the people and their samples.")
    add_common(vl)
    va = vs.add_parser("add", help="Add a sample from an audio or video file with one speaker.")
    va.add_argument("name")
    va.add_argument("file", type=Path)
    add_common(va)
    vr = vs.add_parser("remove", help="Remove the voice print of a person.")
    vr.add_argument("name")
    add_common(vr)

    m = sub.add_parser("models", help="List or download models.")
    ms = m.add_subparsers(dest="models_command", metavar="ACTION", required=True)
    ml = ms.add_parser("list", help="List the models and where they are on disk.")
    add_common(ml)
    mp = ms.add_parser("pull", help="Download the models that are missing.")
    mp.add_argument("names", nargs="*", help="Default: the models that the settings use.")
    mp.add_argument("--all", action="store_true", help="Download every model.")
    add_common(mp)

    d = sub.add_parser("doctor", help="Check the setup.")
    add_common(d)

    c = sub.add_parser("config", help="Show or make a config file.")
    cs = c.add_subparsers(dest="config_command", metavar="ACTION", required=True)
    cs.add_parser("show", help="Show the settings in use and the files they come from.")
    ci = cs.add_parser("init", help="Write an example config file.")
    ci.add_argument("--project", action="store_true", help="Write ./localscribe.toml instead of the user file.")
    return p


# Commands ----------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # "localscribe talk.mp4" means "localscribe run talk.mp4".
    if argv and argv[0] not in COMMANDS and not argv[0].startswith("-"):
        argv.insert(0, "run")
    args = parser().parse_args(argv)
    if not args.command:
        parser().print_help()
        return 0

    settings = config_mod.load()
    apply_args(settings, args)
    config_mod.apply_environment(settings)

    from . import pipeline
    from .work import WorkDir

    cmd = args.command
    if cmd in ("run", "live") and settings.get("llm.after_run") and not getattr(args, "list_devices", False):
        from . import tasks

        tasks.check(settings, settings.get("llm.after_run"))
    if cmd == "run":
        out = args.out or Path.cwd() / args.file.stem
        files = pipeline.run(settings, args.file, out, fresh=args.fresh, at=at_times(args))
        status = after_run(settings, out, read_context(args), files)
        print("\nWrote:")
        for f in files:
            print(f"  {f}")
        if (out / "frames").exists():
            print(f"  {out / 'frames'}/")
        return status
    if cmd == "live":
        return live_command(settings, args)
    if cmd == "extract":
        out = args.out or Path.cwd() / args.file.stem
        pipeline.extract(settings, args.file, WorkDir(out), fresh=True)
        return 0
    if cmd in ("transcribe", "diarize", "join", "frames", "write"):
        wd = WorkDir(args.out)
        if cmd == "transcribe":
            pipeline.transcribe(settings, wd, fresh=True)
        elif cmd == "diarize":
            pipeline.diarize(settings, wd, fresh=True)
        elif cmd == "join":
            pipeline.join(settings, wd)
        elif cmd == "frames":
            pipeline.capture(settings, wd, at_times(args))
        else:
            for f in pipeline.write(settings, wd):
                print(f"  {f}")
        return 0
    if cmd == "rename":
        pipeline.rename(settings, WorkDir(args.out), pipeline.parse_mapping(args.names), args.remember)
        return 0
    if cmd == "task":
        return task_command(settings, args)
    if cmd == "voices":
        return voices_command(settings, args)
    if cmd == "models":
        return models_command(settings, args)
    if cmd == "doctor":
        from . import doctor

        return doctor.run(settings)
    if cmd == "config":
        return config_command(settings, args)
    return 2


def live_command(settings, args) -> int:
    import time

    from . import live

    if args.list_devices:
        for d in live.input_devices():
            mark = "*" if d["default"] else " "
            print(f"{mark} {d['index']:3}  {d['name']}  ({d['channels']} ch, {d['rate']} Hz)")
        print("\n* = the default input")
        return 0
    if args.input_file:
        source = live.FileSource(args.input_file, realtime=not args.fast)
    else:
        source = live.DeviceSource(live.find_device(settings.get("live.device")))
    out = args.out or Path.cwd() / time.strftime("live-%Y%m%d-%H%M%S")
    final = bool(settings.get("live.final"))
    files = live.run(settings, out, source, args.duration, final)
    status = 0
    if final:
        status = after_run(settings, out, read_context(args), files)
    elif settings.get("llm.after_run"):
        print("The tasks need the final pass. Run them later with: localscribe task OUT")
    print("\nWrote:")
    for f in files:
        print(f"  {f}")
    return status


def after_run(settings, out: Path, notes: str | None, files: list[Path]) -> int:
    """Runs the [llm] after_run tasks. A failed task does not change the transcript."""
    from . import tasks
    from .work import WorkDir

    wd = WorkDir(out)
    names = settings.get("llm.after_run")
    if notes is not None:
        tasks.context(wd, notes)
    if not names or not (wd.has("joined.json") or wd.has("words.json")):
        return 0
    try:
        files += tasks.run(settings, wd, names)
    except RuntimeError as e:
        print(f"\nA task failed: {e}\nThe transcript is complete. Run the tasks again with: "
              f"localscribe task {out} {' '.join(names)}")
        return 1
    return 0


def task_command(settings, args) -> int:
    from . import tasks
    from .work import WorkDir

    if args.list or args.out is None:
        for name in tasks.names(settings):
            t = tasks.get(settings, name)
            print(f"{name:12} {t.kind:8} {t.output:22} model: {t.model or '(not set)'}")
        auto = settings.get("llm.after_run")
        print(f"\nAfter each run: {', '.join(auto) if auto else 'none'} ([llm] after_run, or --tasks)")
        return 0
    names = args.names or settings.get("llm.after_run")
    if not names:
        print("Name the tasks to run, for example: localscribe task OUT summary. "
              "'localscribe task --list' lists the tasks.")
        return 1
    try:
        files = tasks.run(settings, WorkDir(args.out), names, read_context(args))
    except RuntimeError as e:
        print(f"The task failed: {e}")
        return 1
    print("\nWrote:")
    for f in files:
        print(f"  {f}")
    return 0


def voices_command(settings, args) -> int:
    from .voices import VoiceStore

    store = VoiceStore(settings.voices_dir)
    if args.voices_command == "list":
        people = store.people()
        if not people:
            print(f"No voice prints in {settings.voices_dir}.")
            print("Name a speaker with: localscribe rename OUT 1=Alice --remember")
            return 0
        for p in people:
            seconds = sum(s.get("seconds", 0) for s in p.samples)
            sources = ", ".join(sorted({s.get("source", "") for s in p.samples if s.get("source")}))
            print(f"{p.name}: {len(p.samples)} samples, {seconds:.0f} s of speech. From: {sources}")
        return 0
    if args.voices_command == "remove":
        if store.remove(args.name):
            print(f"Removed the voice print of {args.name}.")
            return 0
        print(f"There is no voice print for {args.name}.")
        return 1
    if args.voices_command == "add":
        import tempfile

        from . import media
        from .voices import Ecapa, sample_vector
        from .work import Turn

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "voice.wav"
            media.extract_audio(args.file, wav)
            audio = media.load_audio(wav)
        duration = len(audio) / media.SAMPLE_RATE
        vector, seconds = sample_vector(Ecapa(settings), audio, [Turn("S1", 0.0, duration)], "S1", 1.0)
        if vector is None:
            print("The file has too little audio. Use a clip of 10 seconds or more.")
            return 1
        person = store.add_sample(args.name, vector, args.file.name, seconds, int(settings.get("voices.max_samples")))
        print(f"Saved a sample of {seconds} s for {person.name}. The print has {len(person.samples)} samples.")
        return 0
    return 2


def models_command(settings, args) -> int:
    from . import models

    if args.models_command == "list":
        needed = models.needed(settings)
        for name, m in models.MODELS.items():
            path = models.find(settings, name)
            mark = "*" if name in needed else " "
            print(f"{mark} {name:14} {m.kind:8} {m.license:12} {'found' if path else 'missing':8} {m.repo}")
            print(f"  {'':14} {m.note}" + (f" Needs: uv sync --extra {m.extra}" if m.extra else ""))
            if path:
                print(f"  {'':14} {path}")
        print("\n* = used by the current settings")
        return 0
    if args.models_command == "pull":
        if settings.get("cache.offline"):
            print("Offline mode is on. Turn it off to download models.")
            return 1
        names = list(models.MODELS) if args.all else (args.names or models.needed(settings))
        for name in names:
            path = models.find(settings, name)
            if path:
                print(f"{name}: already on disk at {path}")
            else:
                print(f"{name}: {models.pull(name)}")
        return 0
    return 2


def config_command(settings, args) -> int:
    import json

    if args.config_command == "show":
        print("Files, from low to high precedence:")
        for s in settings.sources or ["(none: defaults only)"]:
            print(f"  {s}")
        print(json.dumps(settings.data, indent=2))
        return 0
    if args.config_command == "init":
        path = Path.cwd() / "localscribe.toml" if args.project else config_mod.config_home() / "config.toml"
        if path.exists():
            print(f"{path} exists. The tool did not change it.")
            return 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(config_mod.EXAMPLE)
        print(f"Wrote {path}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
