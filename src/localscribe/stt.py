"""Speech to text with word times. Each model gives the same result: a list of words and segments."""

from __future__ import annotations

from pathlib import Path

from .config import Settings
from .work import Segment, Word


def transcribe(settings: Settings, wav: Path, model_name: str) -> tuple[list[Word], list[Segment]]:
    from . import models

    path = models.resolve(settings, model_name)
    if model_name.startswith("whisper"):
        return whisper(settings, wav, path)
    if model_name == "parakeet":
        return parakeet(settings, wav, path)
    raise SystemExit(f"'{model_name}' is not a speech model.")


def vocab_prompt(vocab: list[str]) -> str | None:
    """Whisper reads its prompt as earlier text. A glossary makes rare words more likely."""
    return f"Glossary: {', '.join(vocab)}." if vocab else None


def whisper(settings: Settings, wav: Path, path: str) -> tuple[list[Word], list[Segment]]:
    import mlx_whisper

    from .media import load_audio

    result = mlx_whisper.transcribe(
        load_audio(wav),
        path_or_hf_repo=path,
        word_timestamps=True,
        initial_prompt=vocab_prompt(settings.get("transcribe.vocab")),
        language=settings.get("transcribe.language") or None,
        verbose=None,
    )
    words: list[Word] = []
    segments: list[Segment] = []
    for seg in result["segments"]:
        indexes = []
        for w in seg.get("words", []):
            text = w["word"].strip()
            if not text:
                continue
            indexes.append(len(words))
            words.append(Word(round(w["start"], 3), round(w["end"], 3), text, round(float(w["probability"]), 3)))
        if indexes:
            segments.append(Segment(words[indexes[0]].start, words[indexes[-1]].end, None,
                                    " ".join(words[i].text for i in indexes), indexes))
    return words, segments


def parakeet(settings: Settings, wav: Path, path: str) -> tuple[list[Word], list[Segment]]:
    try:
        import parakeet_mlx
    except ImportError:
        raise SystemExit("Parakeet needs the optional install: uv sync --extra parakeet") from None
    if settings.get("transcribe.vocab"):
        print("Note: Parakeet has no prompt. The vocab list has no effect on the words.", flush=True)

    from .media import put_ffmpeg_on_path

    put_ffmpeg_on_path()
    model = parakeet_mlx.from_pretrained(path)
    result = model.transcribe(str(wav), chunk_duration=120.0, overlap_duration=15.0)
    words: list[Word] = []
    segments: list[Segment] = []
    for sentence in result.sentences:
        indexes = merge_tokens(sentence.tokens, words)
        if indexes:
            segments.append(Segment(words[indexes[0]].start, words[indexes[-1]].end, None,
                                    " ".join(words[i].text for i in indexes), indexes))
    return words, segments


def merge_tokens(tokens, words: list[Word]) -> list[int]:
    """Joins subword tokens into words. A token that starts with a space starts a new word.

    The confidence of a word is the lowest confidence of its tokens. Appends to words and
    returns the indexes of the new words.
    """
    indexes: list[int] = []
    current: Word | None = None
    for tok in tokens:
        text = tok.text
        if current is None or text.startswith(" "):
            if current is not None and current.text:
                indexes.append(len(words))
                words.append(current)
            current = Word(round(tok.start, 3), round(tok.end, 3), text.strip(), round(float(tok.confidence), 3))
        else:
            current.text += text
            current.end = round(tok.end, 3)
            current.confidence = round(min(current.confidence or 1.0, float(tok.confidence)), 3)
    if current is not None and current.text:
        indexes.append(len(words))
        words.append(current)
    return indexes
