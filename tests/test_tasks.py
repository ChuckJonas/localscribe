"""Tests of the tasks. A fake model server answers, so the tests need no server."""

from __future__ import annotations

import re

import pytest

from localscribe import config, llm, tasks
from localscribe.work import Segment, Turn, Word, WorkDir


def settings_with(extra: dict | None = None) -> config.Settings:
    return config.Settings(config.merge(config.DEFAULTS, {"llm": {"model": "test-model"}, **(extra or {})}), [])


def make_workdir(tmp_path) -> WorkDir:
    wd = WorkDir(tmp_path)
    spec = [(0.0, 0.3, "um"), (0.4, 0.7, "so"), (0.8, 1.0, "we"), (1.1, 1.3, "was"), (1.4, 1.6, "going"),
            (1.7, 1.8, "to"), (1.9, 2.0, "the"), (2.1, 2.2, "the"), (2.3, 2.6, "store"),
            (3.0, 3.4, "Bob"), (3.5, 3.9, "will"), (4.0, 4.3, "send"), (4.4, 4.6, "the"), (4.7, 5.0, "deck")]
    words = [Word(a, b, t, 0.9, "S1" if a < 2.9 else "S2") for a, b, t in spec]
    segments = [Segment(0.0, 2.6, "S1", " ".join(w.text for w in words[:9]), list(range(9))),
                Segment(3.0, 5.0, "S2", " ".join(w.text for w in words[9:]), list(range(9, 14)))]
    wd.save("media.json", {"file": "/x/standup.m4a", "name": "standup.m4a", "duration": 5.0, "has_video": False})
    wd.save("words.json", {"model": "whisper-turbo", "words": words, "segments": segments})
    wd.save("turns.json", {"model": "nemotron", "turns": [Turn("S1", 0, 2.7), Turn("S2", 2.9, 5.1)]})
    wd.save("joined.json", {"words": words, "segments": segments})
    wd.save("names.json", {"S1": {"name": "Alice", "score": None, "source": "manual", "candidate": None}})
    return wd


class FakeServer:
    """Records each request. The answer function gets the messages and returns the text."""

    def __init__(self, answer):
        self.answer = answer
        self.calls: list[dict] = []

    def __call__(self, settings, messages, model, endpoint=None, **body):
        self.calls.append({"messages": messages, "model": model})
        return self.answer(messages)


def last_text(messages) -> str:
    return messages[-1]["content"]


# Prompts -----------------------------------------------------------------------------------------


def test_fill_changes_only_known_fields():
    out = tasks.fill('Use {context}. JSON: {"a": 1}. {unknown} {title}', {"context": "notes", "title": "T"})
    assert out == 'Use notes. JSON: {"a": 1}. {unknown} T'


def test_prompt_file_and_unknown_task(tmp_path):
    prompt = tmp_path / "p.md"
    prompt.write_text("List questions.\n{transcript}")
    s = settings_with({"tasks": {"questions": {"prompt_file": str(prompt)}}})
    t = tasks.get(s, "questions")
    assert t.prompt.startswith("List questions") and t.output == "questions.md" and t.kind == "text"
    with pytest.raises(SystemExit):
        tasks.get(s, "nothing")


def test_check_stops_when_no_model():
    s = config.Settings(config.merge(config.DEFAULTS, {}), [])
    with pytest.raises(SystemExit, match="no model"):
        tasks.check(s, ["summary"])
    tasks.check(settings_with({"tasks": {"summary": {"model": "x"}}}), ["summary"])


# Cleanup checks ----------------------------------------------------------------------------------


def test_similarity_ignores_fillers_and_repeats():
    assert tasks.similarity("um so we was going to the the store", "So we were going to the store.") > 0.8
    assert tasks.similarity("we ship on friday", "The team said that the release is late.") < 0.3
    assert tasks.similarity("um uh", "") == 1.0
    assert tasks.similarity("we ship", "") == 0.0


def test_parse_reply_drops_speaker_and_joins_lines():
    reply = "```\n[0] Alice: So we were going.\n[1] Bob will send\nthe deck.\n```"
    got = tasks.parse_reply(reply, {0: "Alice", 1: "Bob"})
    assert got == {0: "So we were going.", 1: "Bob will send the deck."}


def test_clean_words_keep_the_times_of_matched_words():
    words = [Word(0.0, 0.3, "um"), Word(0.4, 0.7, "so"), Word(0.8, 1.0, "we"), Word(1.1, 1.3, "was")]
    seg = Segment(0.0, 1.3, "S1", "um so we was", [0, 1, 2, 3])
    out = tasks.clean_words(words, seg, "So we were")
    assert [w.text for w in out] == ["So", "we", "were"]
    assert (out[0].start, out[1].start, out[2].start) == (0.4, 0.8, 1.1)
    assert all(a.end <= b.start + 1e-9 for a, b in zip(out, out[1:]))


# Runs with a fake server -------------------------------------------------------------------------


def test_cleanup_keeps_times_and_rejects_new_text(tmp_path, monkeypatch):
    wd = make_workdir(tmp_path)

    def answer(messages):
        assert "Glossary" in messages[0]["content"]
        assert "[0] Alice: um so we" in last_text(messages)
        return "[0] So we were going to the store.\n[1] The team decided to cancel the launch."

    server = FakeServer(answer)
    monkeypatch.setattr(llm, "chat", server)
    files = tasks.run(settings_with(), wd, ["cleanup"])
    clean = wd.load("clean.json")
    assert [s["status"] for s in clean["segments"]] == ["changed", "rejected"]
    assert clean["segments"][1]["text"] == "Bob will send the deck"
    md = (tmp_path / "transcript.clean.md").read_text()
    assert "**Alice** [00:00:00] So we were going to the store." in md
    assert "Bob will send the deck" in md and "(?)" not in md
    srt = (tmp_path / "transcript.clean.srt").read_text()
    assert "00:00:00,400 -->" in srt  # "So" keeps the time of the original word "so".
    assert {f.name for f in files} == {"transcript.clean.md", "transcript.clean.srt", "transcript.clean.vtt"}


def test_text_task_reads_clean_text_and_context(tmp_path, monkeypatch):
    wd = make_workdir(tmp_path)
    monkeypatch.setattr(llm, "chat", FakeServer(lambda m: "[0] So we were going to the store."))
    tasks.run(settings_with(), wd, ["cleanup"], notes="Weekly sync of the web team.")
    server = FakeServer(lambda m: "- Bob sends the deck. [00:00:03]")
    monkeypatch.setattr(llm, "chat", server)
    files = tasks.run(settings_with(), wd, ["actions"])
    prompt = last_text(server.calls[0]["messages"])
    assert "Weekly sync of the web team." in prompt  # The saved notes.
    assert "[00:00:00] Alice: So we were going to the store." in prompt
    assert "Speakers: Alice, Speaker 2" in prompt and "standup.m4a" in prompt
    assert files == [tmp_path / "actions.md"]
    assert (tmp_path / "actions.md").read_text() == "- Bob sends the deck. [00:00:03]\n"


def test_long_transcript_goes_in_parts_and_then_one_join(monkeypatch):
    lines = [f"[00:00:{i:02d}] Speaker: " + "word " * 200 for i in range(40)]
    s = settings_with({"llm": {"model": "m", "context_tokens": 4000}})
    server = FakeServer(lambda m: "part result" if "Part " in last_text(m) and "results of the parts" not in
                        last_text(m) else "joined result")
    monkeypatch.setattr(llm, "chat", server)
    out = tasks.run_text(s, tasks.get(s, "summary"), {"context": ""}, lines)
    assert out == "joined result"
    assert len(server.calls) > 2
    assert re.search(r"Part 1:\npart result", last_text(server.calls[-1]["messages"]))


def test_stale_cleanup_is_not_written(tmp_path, monkeypatch, capsys):
    from localscribe import pipeline

    wd = make_workdir(tmp_path)
    monkeypatch.setattr(llm, "chat", FakeServer(lambda m: "[0] So we were going to the store."))
    tasks.run(settings_with(), wd, ["cleanup"])
    (tmp_path / "transcript.clean.md").unlink()
    words, segments = wd.joined()
    segments[0].text = "a new transcript"
    wd.save("joined.json", {"words": words, "segments": segments})
    pipeline.write(settings_with(), wd)
    assert not (tmp_path / "transcript.clean.md").exists()
    assert "older transcript" in capsys.readouterr().out


def test_think_block_is_removed(monkeypatch):
    import io
    import json

    reply = {"choices": [{"message": {"content": "<think>hmm</think>\nThe answer."}, "finish_reason": "stop"}]}
    sent = {}

    def fake_urlopen(req, timeout):
        sent.update(json.loads(req.data))
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    assert llm.chat(settings_with(), [{"role": "user", "content": "q"}], "m", top_p=0.9) == "The answer."
    assert sent["temperature"] == 0.2 and sent["top_p"] == 0.9 and sent["model"] == "m"
