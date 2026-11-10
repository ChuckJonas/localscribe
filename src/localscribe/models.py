"""The models that localscribe can use, and where to find them on disk.

A model comes from one of two places:

1. A local folder in the config ([models.paths]).
2. The Hugging Face cache. The tool downloads a model only when it is not in the cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import Settings


@dataclass(frozen=True)
class Model:
    name: str
    repo: str
    kind: str  # stt, diarize, or voice
    license: str
    note: str
    extra: str = ""  # The optional install that the model needs, if any.


MODELS: dict[str, Model] = {
    m.name: m
    for m in [
        Model("whisper-turbo", "mlx-community/whisper-large-v3-turbo", "stt", "MIT",
              "Default speech model. Punctuation, casing, and a confidence for each word."),
        Model("whisper-large", "mlx-community/whisper-large-v3-mlx", "stt", "MIT",
              "About two times slower than turbo."),
        Model("parakeet", "mlx-community/parakeet-tdt-0.6b-v3", "stt", "CC-BY-4.0",
              "Fast. 25 European languages. No vocab prompt.", extra="parakeet"),
        Model("nemotron", "nvidia/Nemotron-3-Diarization", "diarize", "OpenMDW-1.1",
              "Speaker diarization, up to 8 speakers. No login token."),
        Model("ecapa", "speechbrain/spkrec-ecapa-voxceleb", "voice", "Apache-2.0",
              "Voice prints for speaker names."),
    ]
}


class ModelMissing(RuntimeError):
    pass


def get(name: str) -> Model:
    if name not in MODELS:
        raise SystemExit(f"Unknown model '{name}'. Known models: {', '.join(MODELS)}.")
    return MODELS[name]


def find(settings: Settings, name: str) -> Path | None:
    """The local folder of the model, or None when the model is not on disk."""
    override = settings.model_path(name)
    if override is not None:
        return override if override.exists() else None
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(get(name).repo, local_files_only=True))
    except Exception:
        return None


def resolve(settings: Settings, name: str) -> str:
    """The folder of the model. Downloads the model when it is missing and downloads are allowed."""
    path = find(settings, name)
    if path is not None:
        return str(path)
    override = settings.model_path(name)
    if override is not None:
        raise ModelMissing(f"The folder for '{name}' in [models.paths] does not exist: {override}")
    if settings.get("cache.offline"):
        raise ModelMissing(
            f"The model '{name}' ({get(name).repo}) is not in the cache, and offline mode is on. "
            f"Run 'localscribe models pull {name}' without offline mode, or set its folder in [models.paths]."
        )
    return pull(name)


def pull(name: str) -> str:
    from huggingface_hub import snapshot_download

    model = get(name)
    print(f"Downloading {model.repo} ...", flush=True)
    return snapshot_download(model.repo)


def needed(settings: Settings) -> list[str]:
    """The models that the current settings use."""
    names = [settings.get("models.stt")]
    if settings.get("models.diarize") != "none":
        names.append(settings.get("models.diarize"))
    names.append("ecapa")
    return names
