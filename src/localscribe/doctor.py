"""localscribe doctor: checks the platform, ffmpeg, the packages, the models, and the settings."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil

from . import models
from .config import Settings, config_home

OK, WARN, FAIL = "ok  ", "warn", "FAIL"


def line(status: str, text: str) -> None:
    print(f"  [{status}] {text}")


def version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def hf_cache_dir() -> str:
    from huggingface_hub import constants

    return constants.HF_HUB_CACHE


def run(settings: Settings) -> int:
    problems = 0

    print("Platform")
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        line(OK, f"macOS {platform.mac_ver()[0]} on Apple Silicon")
    else:
        line(FAIL, f"{platform.system()} {platform.machine()}: MLX needs macOS on Apple Silicon")
        problems += 1

    print("ffmpeg")
    from .media import ffmpeg

    system = shutil.which("ffmpeg")
    line(OK, f"{ffmpeg()}" + (" (system)" if system else " (bundled with imageio-ffmpeg)"))

    print("Packages")
    for package, required in [("mlx", True), ("mlx-whisper", True), ("torch", True), ("transformers", True),
                              ("speechbrain", True), ("librosa", True), ("parakeet-mlx", False)]:
        v = version(package)
        if v:
            line(OK, f"{package} {v}")
        elif required:
            line(FAIL, f"{package} is missing. Run: uv sync")
            problems += 1
        else:
            line(WARN, f"{package} is not installed. It is optional: uv sync --extra parakeet")

    print("Settings")
    if settings.sources:
        for s in settings.sources:
            line(OK, f"config file {s}")
    else:
        line(OK, f"no config file. Defaults are in use. Make one with: localscribe config init ({config_home()})")
    line(OK, f"Hugging Face cache {hf_cache_dir()}" + (" (from HF_HOME)" if os.environ.get("HF_HOME") else ""))
    line(OK if not settings.get("cache.offline") else WARN,
         "offline mode is " + ("on: missing models are errors" if settings.get("cache.offline") else "off"))

    print("Models")
    needed = models.needed(settings)
    for name, m in models.MODELS.items():
        path = models.find(settings, name)
        use = "used" if name in needed else "not used"
        if path:
            line(OK, f"{name:14} found  {path}  ({use})")
        elif name in needed:
            status = FAIL if settings.get("cache.offline") else WARN
            line(status, f"{name:14} missing ({m.repo}). Run: localscribe models pull {name}")
            problems += status == FAIL
        else:
            line(OK, f"{name:14} missing ({use})")

    print("Voice prints")
    from .voices import VoiceStore

    people = VoiceStore(settings.voices_dir).people()
    line(OK, f"{len(people)} people in {settings.voices_dir}"
         + (": " + ", ".join(f"{p.name} ({len(p.samples)})" for p in people) if people else ""))

    print("Frame notes")
    if settings.get("describe.enabled"):
        from .describe import models_on

        from .llm import endpoint_of

        endpoint = endpoint_of(settings, "describe")
        try:
            found = models_on(endpoint)
            model = settings.get("describe.model")
            if not model:
                line(WARN, f"{endpoint} answers. Choose a vision model with [describe] model. "
                           f"The server has: {', '.join(found)}")
            elif model in found:
                line(OK, f"{endpoint}: {model}")
            else:
                line(WARN, f"{endpoint} does not list '{model}'. The server has: {', '.join(found)}")
        except Exception as e:  # noqa: BLE001
            line(WARN, f"{endpoint} does not answer ({e.__class__.__name__}). Start the server or turn off describe.")
    else:
        line(OK, "off (turn on with --describe or [describe] enabled = true)")

    print("Tasks")
    from . import llm, tasks

    endpoint = llm.endpoint_of(settings)
    used = sorted({tasks.get(settings, n).model for n in tasks.names(settings)} - {""})
    if not used:
        line(OK, "no text model set (set one with [llm] model to use 'localscribe task')")
    else:
        try:
            found = llm.models_on(endpoint, settings=settings)
            for model in used:
                if model not in found:
                    line(WARN, f"{endpoint} does not list '{model}'. The server has: {', '.join(found)}")
                    continue
                size = tasks.loaded_context(settings, model)
                want = int(settings.get("llm.context_tokens"))
                if size and size < want:
                    line(WARN, f"{model}: the server loaded it with a context of {size} tokens. "
                               f"[llm] context_tokens is {want}. Set it to {size} or less.")
                else:
                    line(OK, f"{endpoint}: {model}" + (f" (context {size} tokens)" if size else ""))
        except Exception as e:  # noqa: BLE001
            line(WARN, f"{endpoint} does not answer ({e.__class__.__name__}). Start the server to run tasks.")
    auto = settings.get("llm.after_run")
    line(OK, f"after each run: {', '.join(auto) if auto else 'none'}")

    print()
    print("No problems found." if problems == 0 else f"{problems} problem(s) found.")
    return 1 if problems else 0
