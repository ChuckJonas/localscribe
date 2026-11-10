"""An end-to-end test on the sample video. It needs the models on disk and macOS for the voices.

    uv run pytest -m models
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def sample(tmp_path_factory) -> Path:
    if shutil.which("say") is None:
        pytest.skip("The sample needs the macOS 'say' command.")
    out = tmp_path_factory.mktemp("sample") / "demo.mp4"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample.py"), str(out)], check=True)
    return out


def test_full_run(sample, tmp_path, monkeypatch):
    from localscribe.cli import main

    monkeypatch.setenv("LOCALSCRIBE_OFFLINE", "1")
    out = tmp_path / "demo"
    voices = tmp_path / "voices"
    assert main([str(sample), "--out", str(out), "--voices", str(voices)]) == 0

    data = json.loads((out / "transcript.json").read_text())
    assert len(data["speakers"]) == 2
    assert {f["reason"] for f in data["frames"]} >= {"scene"}
    assert len(data["frames"]) == 3
    md = (out / "transcript.md").read_text()
    assert "revenue doubled" in md.lower()
    assert "**Speaker 1**" in md and "**Speaker 2**" in md

    assert main(["rename", str(out), "1=Samantha", "2=Daniel", "--remember", "--voices", str(voices)]) == 0
    assert "**Samantha**" in (out / "transcript.md").read_text()
    assert len(list(voices.glob("*.json"))) == 2

    # A second run on the same voices finds the names.
    out2 = tmp_path / "demo2"
    assert main([str(sample), "--out", str(out2), "--voices", str(voices), "--frames", "none"]) == 0
    md2 = (out2 / "transcript.md").read_text()
    assert "**Samantha**" in md2 and "**Daniel**" in md2


def test_live_session_from_a_file(sample, tmp_path, monkeypatch):
    from localscribe.cli import main

    monkeypatch.setenv("LOCALSCRIBE_OFFLINE", "1")
    out = tmp_path / "live"
    assert main(["live", "--input-file", str(sample), "--fast", "--out", str(out),
                 "--voices", str(tmp_path / "no-voices")]) == 0
    draft = (out / "transcript.live.md").read_text()
    assert "**Speaker 1**" in draft and "**Speaker 2**" in draft
    assert "revenue doubled" in draft.lower()
    assert (out / "recording.wav").exists()
    final = (out / "transcript.md").read_text()
    assert "**Speaker 1**" in final and "**Speaker 2**" in final
