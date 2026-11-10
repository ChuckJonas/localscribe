"""Tests of the live session parts that need no models."""

from __future__ import annotations

import numpy as np
import pytest

from localscribe.live import AudioBuffer, Segmenter, find_device


def frames(spans: list[tuple[float, float]], total_s: float, speaker: int = 0) -> np.ndarray:
    probs = np.zeros((int(total_s * 100), 2), dtype=np.float32)
    for a, b in spans:
        probs[int(a * 100): int(b * 100), speaker] = 0.9
    return probs


def test_segmenter_ends_an_utterance_at_a_pause():
    seg = Segmenter(silence_s=0.6)
    probs = frames([(1.0, 3.0), (3.3, 4.0), (5.0, 6.0)], 8.0)
    out = seg.update(probs)
    # The pause of 0.3 s does not end the utterance. The pause of 1.0 s does.
    assert [(u.start, u.end) for u in out] == [(1.0, 4.0), (5.0, 6.0)]


def test_segmenter_gives_the_same_result_in_small_steps():
    probs = frames([(1.0, 3.0), (5.0, 6.0)], 8.0)
    seg = Segmenter(silence_s=0.6)
    out = []
    for end in range(72, len(probs) + 1, 72):
        out += seg.update(probs[:end])
    out += seg.update(probs) + seg.finish()
    assert [(u.start, u.end) for u in out] == [(1.0, 3.0), (5.0, 6.0)]


def test_segmenter_cuts_a_long_monologue():
    probs = frames([(0.0, 30.0)], 31.0)
    probs[1800:1810, 0] = 0.6  # A quieter moment at 18 s. It stays speech.
    seg = Segmenter(max_s=20.0)
    out = seg.update(probs) + seg.finish()
    assert len(out) == 2
    assert out[0].end == out[1].start
    assert out[0].end - out[0].start <= 20.0


def test_segmenter_closes_the_open_utterance_at_the_end():
    seg = Segmenter()
    seg.update(frames([(1.0, 2.0)], 2.0))
    assert [(u.start, u.end) for u in seg.finish()] == [(1.0, 2.0)]


def test_segmenter_drops_very_short_sounds():
    seg = Segmenter(min_s=0.3)
    assert seg.update(frames([(1.0, 1.1)], 3.0)) == []


def test_audio_buffer_grows_and_clips():
    buf = AudioBuffer()
    block = np.ones(16000 * 50, dtype=np.float32)
    buf.append(block)
    buf.append(block * 2)
    assert buf.seconds == 100.0
    clip = buf.clip(49.5, 50.5)
    assert len(clip) == 16000 and clip[0] == 1.0 and clip[-1] == 2.0


def test_find_device_by_name_and_number(monkeypatch):
    devices = [{"index": 0, "name": "MacBook Microphone", "default": True},
               {"index": 3, "name": "BlackHole 2ch", "default": False}]
    monkeypatch.setattr("localscribe.live.input_devices", lambda: devices)
    assert find_device("")["index"] == 0
    assert find_device("blackhole")["index"] == 3
    assert find_device("3")["name"] == "BlackHole 2ch"
    with pytest.raises(SystemExit):
        find_device("zoom")
