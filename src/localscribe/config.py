"""Settings from config files, environment variables, and CLI flags.

The order of precedence, from high to low:

1. CLI flags.
2. Environment variables: HF_HOME, HF_HUB_CACHE, LOCALSCRIBE_OFFLINE, LOCALSCRIBE_CONFIG.
3. The project file ./localscribe.toml.
4. The user file ~/.config/localscribe/config.toml, or $XDG_CONFIG_HOME/localscribe/config.toml.
5. The defaults in this module.
"""

from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "cache": {
        # Empty: use the Hugging Face default (~/.cache/huggingface).
        "hf_home": "",
        # True: never download. A missing model is an error.
        "offline": False,
    },
    "models": {
        "stt": "whisper-turbo",
        "diarize": "nemotron",
        # Name -> local folder. A folder here replaces the Hugging Face cache for that model.
        "paths": {},
    },
    "transcribe": {
        "language": "",
        # Words that the speech model often gets wrong, such as names and brands.
        "vocab": [],
        # transcript.md marks words below this confidence with "(?)". 0 turns the mark off.
        "low_confidence": 0.35,
    },
    "diarize": {
        "threshold": 0.5,
        "device": "cpu",
        "threads": 8,
    },
    "voices": {
        "dir": "",
        # The minimum cosine similarity for a name.
        "threshold": 0.5,
        # A turn must be this long, with no overlap, to make a voice sample.
        "min_turn": 3.0,
        "max_samples": 20,
    },
    "frames": {
        "mode": "auto",
        "every": 30.0,
        "scene": 0.005,  # The fraction of the picture that must change for a scene frame.
        "min_gap": 5.0,
        "max_gap": 120.0,
        "dedupe": 0.003,  # Drop a frame when less than this fraction changed since the last kept frame.
        "max_width": 1280,
        "cue_words": ["this", "here", "look at", "on the screen", "you can see", "as you see"],
    },
    "live": {
        # The input device: a part of its name, or its number. Empty: the default input of the Mac.
        "device": "",
        # An utterance ends at a pause of this many seconds.
        "silence": 0.6,
        # A longer utterance is cut, so that a long monologue still appears.
        "max_utterance": 25.0,
        # Run the offline pipeline on the recording at the end.
        "final": True,
    },
    "describe": {
        "enabled": False,
        # An OpenAI-compatible server, for example LM Studio or Ollama.
        "endpoint": "http://localhost:1234/v1",
        "model": "",
        "prompt": "Describe what this screen shows in one sentence. Name visible titles, charts, and code.",
    },
}


def config_home() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "localscribe"


def data_home() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "localscribe"


def cache_home() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "localscribe"


def merge(base: dict, extra: dict) -> dict:
    """Merges extra into a copy of base. Tables merge by key. Other values replace."""
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def config_files(cwd: Path | None = None) -> list[Path]:
    """The config files that exist, from low to high precedence."""
    cwd = cwd or Path.cwd()
    files = [config_home() / "config.toml", cwd / "localscribe.toml"]
    extra = os.environ.get("LOCALSCRIBE_CONFIG")
    if extra:
        files.append(Path(extra).expanduser())
    return [f for f in files if f.is_file()]


class Settings:
    """All settings as nested dicts, with access by dotted key."""

    def __init__(self, data: dict, sources: list[Path]):
        self.data = data
        self.sources = sources

    def get(self, dotted: str) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = self.data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    @property
    def voices_dir(self) -> Path:
        value = self.get("voices.dir")
        return Path(value).expanduser() if value else data_home() / "voices"

    def model_path(self, name: str) -> Path | None:
        value = self.get("models.paths").get(name)
        return Path(value).expanduser() if value else None


def load(cwd: Path | None = None) -> Settings:
    data = copy.deepcopy(DEFAULTS)
    sources = config_files(cwd)
    for path in sources:
        with path.open("rb") as f:
            data = merge(data, tomllib.load(f))
    settings = Settings(data, sources)
    if os.environ.get("LOCALSCRIBE_OFFLINE", "").lower() in ("1", "true", "yes"):
        settings.set("cache.offline", True)
    return settings


def apply_environment(settings: Settings) -> None:
    """Sets the Hugging Face variables. Call this before any model library is imported.

    An HF_HOME or HF_HUB_CACHE that is already in the environment wins over the config file.
    """
    hf_home = settings.get("cache.hf_home")
    if hf_home and not os.environ.get("HF_HOME") and not os.environ.get("HF_HUB_CACHE"):
        os.environ["HF_HOME"] = str(Path(hf_home).expanduser())
    if settings.get("cache.offline"):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # Hugging Face tokenizers warn about forks when threads run. The tool does not fork.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


EXAMPLE = """\
# localscribe settings. Put this file at ~/.config/localscribe/config.toml for all projects,
# or at ./localscribe.toml for one folder. Remove the lines that you do not change.

[cache]
# The Hugging Face cache to use. Empty: the HF_HOME variable, or ~/.cache/huggingface.
hf_home = ""
# true: never download a model. A missing model is an error.
offline = false

[models]
stt = "whisper-turbo"      # whisper-turbo, whisper-large, parakeet
diarize = "nemotron"       # nemotron, none

[models.paths]
# Use a model folder that you already have, instead of the Hugging Face cache.
# nemotron = "/path/to/Nemotron-3-Diarization"

[transcribe]
language = ""              # empty: detect the language
vocab = []                 # names and brands, for example ["Acme", "Kubernetes"]
low_confidence = 0.35

[voices]
dir = ""                   # empty: ~/.local/share/localscribe/voices
threshold = 0.5

[frames]
mode = "auto"              # auto, scene, transcript, interval, times, none
every = 30
scene = 0.005              # the fraction of the picture that must change for a scene frame
min_gap = 5
max_gap = 120
dedupe = 0.003             # drop a frame when less than this fraction changed. 0: off
max_width = 1280

[live]
device = ""                # a part of the input device name, or its number. Empty: the default input
silence = 0.6              # an utterance ends at a pause of this many seconds
final = true               # run the offline pipeline on the recording at the end

[describe]
enabled = false
endpoint = "http://localhost:1234/v1"
model = ""                 # a vision model of the server, for example "qwen/qwen3.5-4b"
"""
