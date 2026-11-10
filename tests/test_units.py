"""Tests that need no models and no video."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from localscribe import config, frames, join, pipeline, voices, write
from localscribe.diarize import turns_from_probs
from localscribe.stt import merge_tokens, vocab_prompt
from localscribe.work import Frame, Segment, Turn, Word, WorkDir


def words_of(spec: list[tuple[float, float, str]]) -> list[Word]:
    return [Word(a, b, t, 0.9) for a, b, t in spec]


# Config ------------------------------------------------------------------------------------------


def test_project_file_wins_over_user_file(tmp_path, monkeypatch):
    home = tmp_path / "xdg"
    (home / "localscribe").mkdir(parents=True)
    (home / "localscribe" / "config.toml").write_text('[models]\nstt = "parakeet"\n[frames]\nevery = 10\n')
    project = tmp_path / "project"
    project.mkdir()
    (project / "localscribe.toml").write_text('[models]\nstt = "whisper-large"\n')
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    monkeypatch.delenv("LOCALSCRIBE_CONFIG", raising=False)
    s = config.load(project)
    assert s.get("models.stt") == "whisper-large"
    assert s.get("frames.every") == 10
    assert s.get("models.diarize") == "nemotron"
    assert len(s.sources) == 2


def test_hf_home_from_environment_wins(monkeypatch):
    s = config.Settings(config.merge(config.DEFAULTS, {"cache": {"hf_home": "/from/config"}}), [])
    monkeypatch.setenv("HF_HOME", "/from/env")
    config.apply_environment(s)
    import os

    assert os.environ["HF_HOME"] == "/from/env"


def test_example_config_parses():
    import tomllib

    data = tomllib.loads(config.EXAMPLE)
    assert data["models"]["stt"] == "whisper-turbo"


# Speech model output -----------------------------------------------------------------------------


def test_merge_tokens_joins_subwords_and_keeps_lowest_confidence():
    tok = lambda text, start, conf: SimpleNamespace(text=text, start=start, end=start + 0.1, confidence=conf)  # noqa: E731
    out: list[Word] = []
    idx = merge_tokens([tok(" Quor", 0.0, 0.9), tok("v", 0.1, 0.4), tok("ex", 0.2, 0.8), tok(" rocks", 0.3, 0.95)], out)
    assert [w.text for w in out] == ["Quorvex", "rocks"]
    assert out[0].confidence == 0.4
    assert out[0].end == pytest.approx(0.3)
    assert idx == [0, 1]


def test_vocab_prompt():
    assert vocab_prompt([]) is None
    assert vocab_prompt(["Acme", "Quorvex"]) == "Glossary: Acme, Quorvex."


# Diarization -------------------------------------------------------------------------------------


def test_turns_from_probs_orders_speakers_by_first_speech_and_joins_short_gaps():
    probs = np.zeros((300, 3), dtype=np.float32)
    probs[100:200, 2] = 0.9  # The model's channel 2 speaks first.
    probs[205:250, 2] = 0.9  # A gap of 50 ms joins with the turn before.
    probs[150:300, 0] = 0.8
    turns = turns_from_probs(probs, 0.5)
    assert [(t.speaker, t.start, t.end) for t in turns] == [("S1", 1.0, 2.5), ("S2", 1.5, 3.0)]


# Join --------------------------------------------------------------------------------------------


def test_assign_and_resegment():
    words = words_of([(0.0, 0.4, "Hello"), (0.5, 0.9, "there."), (1.2, 1.5, "Hi"), (1.6, 2.0, "back.")])
    segments = [Segment(0.0, 2.0, None, "Hello there. Hi back.", [0, 1, 2, 3])]
    turns = [Turn("S1", 0.0, 1.0), Turn("S2", 1.1, 2.1)]
    join.assign(words, turns)
    assert [w.speaker for w in words] == ["S1", "S1", "S2", "S2"]
    out = join.resegment(words, segments)
    assert [(s.speaker, s.text) for s in out] == [("S1", "Hello there."), ("S2", "Hi back.")]


def test_word_outside_turns_takes_nearest_speaker():
    words = words_of([(0.0, 0.4, "a"), (5.0, 5.2, "b")])
    join.assign(words, [Turn("S1", 0.5, 1.0), Turn("S2", 5.6, 6.0)])
    assert [w.speaker for w in words] == ["S1", "S2"]


# Frames ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text,seconds", [("90", 90), ("01:30", 90), ("00:01:30.5", 90.5)])
def test_parse_time(text, seconds):
    assert frames.parse_time(text) == seconds


def test_thin_prefers_scene_over_cue():
    kept = frames.thin([Frame(10.0, "cue"), Frame(11.0, "scene"), Frame(20.0, "speaker")], 5.0)
    assert [(f.time, f.reason) for f in kept] == [(11.0, "scene"), (20.0, "speaker")]


def test_fill_gaps_limits_the_longest_gap():
    out = frames.fill_gaps([Frame(0.0, "scene")], 100.0, 30.0)
    times = [f.time for f in out] + [100.0]
    assert max(b - a for a, b in zip(times, times[1:])) <= 30.0


def test_auto_mode_uses_cues_and_speaker_changes():
    words = words_of([(1.0, 1.3, "Look"), (1.3, 1.5, "at"), (1.5, 1.8, "this."), (20.0, 20.5, "Yes.")])
    words[3].speaker = "S2"
    for w in words[:3]:
        w.speaker = "S1"
    segments = [Segment(1.0, 1.8, "S1", "Look at this.", [0, 1, 2]), Segment(20.0, 20.5, "S2", "Yes.", [3])]
    opts = {"every": 30, "scene": 0.02, "min_gap": 5, "max_gap": 120, "cue_words": ["look at", "this"]}
    out = frames.pick("auto", 30.0, opts, words, segments, scene_times=[])
    reasons = {f.reason for f in out}
    assert "cue" in reasons and "speaker" in reasons


def test_file_names_are_unique():
    taken: set[str] = set()
    a = frames.file_name(Frame(5.0, "scene"), taken)
    b = frames.file_name(Frame(5.4, "scene"), taken)
    assert a == "00-00-05_scene.jpg" and b == "00-00-05_scene-2.jpg"


def test_dedupe_drops_same_picture(tmp_path):
    from PIL import Image

    Image.new("RGB", (64, 64), "white").save(tmp_path / "a.jpg")
    Image.new("RGB", (64, 64), "white").save(tmp_path / "b.jpg")
    img = Image.new("RGB", (64, 64), "white")
    for x in range(32):
        for y in range(64):
            img.putpixel((x, y), (0, 0, 0))
    img.save(tmp_path / "c.jpg")
    kept = frames.dedupe([Frame(0, "gap", "a.jpg"), Frame(5, "scene", "b.jpg"), Frame(9, "scene", "c.jpg")],
                         tmp_path, 0.003)
    assert [f.file for f in kept] == ["a.jpg", "c.jpg"]
    assert not (tmp_path / "b.jpg").exists()


# Voices ------------------------------------------------------------------------------------------


def test_clean_spans_remove_overlap_and_cut_long_turns():
    turns = [Turn("S1", 0.0, 25.0), Turn("S2", 4.0, 6.0)]
    spans = voices.clean_spans(turns, "S1", min_s=3.0, max_piece_s=10.0)
    assert spans == [(0.0, 4.0), (6.0, 16.0), (16.0, 25.0)]


def test_match_gives_each_person_one_speaker():
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    people = [voices.Person("Alice", [{"vector": list(a)}]), voices.Person("Bob", [{"vector": list(b)}])]
    vectors = {"S1": np.array([0.9, 0.1]), "S2": np.array([0.95, 0.05]), "S3": np.array([0.1, 0.9])}
    out = voices.match(vectors, people, 0.5)
    assert out["S2"]["name"] == "Alice"
    assert out["S1"]["name"] is None
    assert out["S3"]["name"] == "Bob"


def test_store_keeps_the_newest_samples(tmp_path):
    store = voices.VoiceStore(tmp_path)
    for i in range(5):
        store.add_sample("Ana María", np.ones(4) * i, f"v{i}.mp4", 4.0, max_samples=3)
    person = store.get("ana maría")
    assert [s["source"] for s in person.samples] == ["v2.mp4", "v3.mp4", "v4.mp4"]
    assert (tmp_path / "ana-maría.json").exists()
    assert store.remove("Ana María")


# Output ------------------------------------------------------------------------------------------


def test_markdown_places_frames_between_words():
    words = words_of([(0.0, 0.5, "Look"), (0.5, 1.0, "at"), (5.0, 5.5, "this"), (5.5, 6.0, "chart.")])
    for w in words:
        w.speaker = "S1"
    segments = [Segment(0.0, 6.0, "S1", "Look at this chart.", [0, 1, 2, 3])]
    md = write.build_markdown("x.mp4", 10.0, words, segments, {"S1": {"name": "Alice"}},
                              [Frame(0.0, "gap", "a.jpg"), Frame(4.0, "scene", "b.jpg")], 0.0)
    body = md.split("\n\n", 2)[2]
    assert body.index("a.jpg") < body.index("**Alice** [00:00:00] Look at")
    assert body.index("Look at") < body.index("b.jpg") < body.index("[00:00:05] this chart.")


def test_low_confidence_mark():
    w = Word(0, 1, "Quorvex", 0.2)
    assert write.word_text(w, 0.35) == "Quorvex(?)"
    assert write.word_text(w, 0.0) == "Quorvex"


def test_cues_split_evenly_and_never_mix_speakers():
    spec = [(i * 0.4, i * 0.4 + 0.3, f"word{i}") for i in range(20)]
    words = words_of(spec)
    segments = [Segment(0, 8, "S1", "", list(range(14))), Segment(8, 8.3, "S2", "", list(range(14, 20)))]
    out = write.cues(words, segments, max_s=7.0, max_chars=84)
    assert all(len(c[3]) <= 100 for c in out)
    s1 = [c for c in out if c[2] == "S1"]
    assert len(s1) == 2 and abs(len(s1[0][3]) - len(s1[1][3])) < 15
    assert " ".join(c[3] for c in out) == " ".join(w.text for w in words)


def test_srt_time():
    assert write.srt_time(3723.456) == "01:02:03,456"
    assert write.srt_time(1.5, ".") == "00:00:01.500"


# Rename ------------------------------------------------------------------------------------------


def test_parse_mapping():
    assert pipeline.parse_mapping(["1=Alice", "s2=Bob", "3="]) == {"S1": "Alice", "S2": "Bob", "S3": ""}
    with pytest.raises(SystemExit):
        pipeline.parse_mapping(["Alice"])


def test_rename_writes_names_without_models(tmp_path):
    wd = WorkDir(tmp_path)
    words = words_of([(0.0, 0.5, "Hi"), (1.0, 1.5, "Hey")])
    words[0].speaker, words[1].speaker = "S1", "S2"
    segments = [Segment(0.0, 0.5, "S1", "Hi", [0]), Segment(1.0, 1.5, "S2", "Hey", [1])]
    wd.save("media.json", {"file": "/x/v.mp4", "name": "v.mp4", "duration": 2.0})
    wd.save("words.json", {"model": "whisper-turbo", "words": words, "segments": segments})
    wd.save("turns.json", {"model": "nemotron", "turns": [Turn("S1", 0, 0.6), Turn("S2", 0.9, 1.6)]})
    wd.save("joined.json", {"words": words, "segments": segments})
    settings = config.Settings(config.merge(config.DEFAULTS, {}), [])
    pipeline.rename(settings, wd, {"S2": "Bob"}, remember=False)
    md = (tmp_path / "transcript.md").read_text()
    assert "**Speaker 1** [00:00:00] Hi" in md and "**Bob** [00:00:01] Hey" in md
    assert wd.names()["S2"]["source"] == "manual"
    with pytest.raises(SystemExit):
        pipeline.rename(settings, wd, {"S9": "Nobody"}, remember=False)


# Audio parts -------------------------------------------------------------------------------------


def test_audio_parts_cut_at_the_quietest_moment_and_cover_all_audio(tmp_path):
    import soundfile

    from localscribe.media import SAMPLE_RATE, audio_parts

    rate = SAMPLE_RATE
    audio = np.full(rate * 50, 0.5, dtype=np.float32)
    audio[int(rate * 21.0): int(rate * 21.3)] = 0.0  # A pause near the planned cut at 20 s.
    soundfile.write(str(tmp_path / "a.wav"), audio, rate)
    parts = list(audio_parts(tmp_path / "a.wav", part_s=20.0, search_s=3.0))
    offsets = [o for o, _ in parts]
    assert 21.0 <= offsets[1] <= 21.3
    assert sum(len(a) for _, a in parts) == len(audio)
    assert all(abs(o + len(a) / rate - n) < 1e-6 for (o, a), (n, _) in zip(parts, parts[1:]))
