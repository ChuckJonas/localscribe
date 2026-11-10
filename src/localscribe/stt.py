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


GPU_CACHE_MB = 512


def limit_gpu_cache() -> None:
    """MLX keeps freed GPU buffers for reuse, with no limit by default. On a long file, that cache
    grows to several GB. A limit of 512 MB keeps the speed and most of the memory."""
    import mlx.core as mx

    setter = getattr(mx, "set_cache_limit", None) or getattr(getattr(mx, "metal", None), "set_cache_limit", None)
    if setter is not None:
        setter(GPU_CACHE_MB * 2**20)


def free_gpu_cache() -> None:
    """MLX keeps freed GPU buffers for reuse. This returns them, so that memory does not grow between parts."""
    import mlx.core as mx

    clear = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
    if clear is not None:
        clear()


def add_segments(words: list[Word], segments: list[Segment], new_words: list[list[Word]]) -> None:
    """Appends words grouped by segment, and makes a Segment for each group."""
    for group in new_words:
        if not group:
            continue
        first = len(words)
        words += group
        indexes = list(range(first, len(words)))
        segments.append(Segment(group[0].start, group[-1].end, None, " ".join(w.text for w in group), indexes))


def whisper(settings: Settings, wav: Path, path: str) -> tuple[list[Word], list[Segment]]:
    """Whisper on parts of about 10 minutes. The memory of Whisper grows with the length of its input.

    Each part gets the glossary and the end of the text before it as its prompt, so the text
    continues across the cut.
    """
    import mlx_whisper

    from .media import audio_parts

    limit_gpu_cache()
    words: list[Word] = []
    segments: list[Segment] = []
    vocab = vocab_prompt(settings.get("transcribe.vocab"))
    for offset, audio in audio_parts(wav):
        previous = " ".join(w.text for w in words[-40:])
        prompt = " ".join(x for x in [vocab, previous] if x)
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=path,
            word_timestamps=True,
            initial_prompt=prompt or None,
            language=settings.get("transcribe.language") or None,
            verbose=None,
        )
        groups = []
        for seg in result["segments"]:
            groups.append([Word(round(offset + w["start"], 3), round(offset + w["end"], 3), w["word"].strip(),
                                round(float(w["probability"]), 3))
                           for w in seg.get("words", []) if w["word"].strip()])
        add_segments(words, segments, groups)
        del result, audio
        free_gpu_cache()
    return words, segments


def parakeet(settings: Settings, wav: Path, path: str) -> tuple[list[Word], list[Segment]]:
    try:
        import parakeet_mlx
    except ImportError:
        raise SystemExit("Parakeet needs the optional install: uv sync --extra parakeet") from None
    if settings.get("transcribe.vocab"):
        print("Note: Parakeet has no prompt. The vocab list has no effect on the words.", flush=True)

    import tempfile

    import soundfile

    from .media import SAMPLE_RATE, audio_parts, put_ffmpeg_on_path

    put_ffmpeg_on_path()
    limit_gpu_cache()
    model = parakeet_mlx.from_pretrained(path)
    words: list[Word] = []
    segments: list[Segment] = []
    with tempfile.TemporaryDirectory() as tmp:
        part_wav = Path(tmp) / "part.wav"
        for offset, audio in audio_parts(wav):
            soundfile.write(str(part_wav), audio, SAMPLE_RATE, subtype="PCM_16")
            result = model.transcribe(str(part_wav), chunk_duration=120.0, overlap_duration=15.0)
            groups = []
            for sentence in result.sentences:
                group: list[Word] = []
                merge_tokens(sentence.tokens, group)
                for w in group:
                    w.start, w.end = round(w.start + offset, 3), round(w.end + offset, 3)
                groups.append(group)
            add_segments(words, segments, groups)
            del result, audio
            free_gpu_cache()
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


class ClipTranscriber:
    """Transcribes short clips of a live session with one loaded model.

    The word times of the result are session times: the clip start plus the time in the clip.
    """

    def __init__(self, settings: Settings, model_name: str):
        from . import models

        limit_gpu_cache()
        self.settings = settings
        self.model_name = model_name
        self.path = models.resolve(settings, model_name)
        self._parakeet = None
        if model_name == "parakeet":
            try:
                import parakeet_mlx
            except ImportError:
                raise SystemExit("Parakeet needs the optional install: uv sync --extra parakeet") from None
            self._parakeet = parakeet_mlx.from_pretrained(self.path)
        elif not model_name.startswith("whisper"):
            raise SystemExit(f"'{model_name}' is not a speech model.")

    def __call__(self, audio, offset: float, previous_text: str = "") -> list[Word]:
        if self._parakeet is not None:
            return self._parakeet_clip(audio, offset)
        return self._whisper_clip(audio, offset, previous_text)

    def _whisper_clip(self, audio, offset: float, previous_text: str) -> list[Word]:
        import mlx_whisper

        # The glossary and the end of the text before give the model context across clips.
        prompt = " ".join(x for x in [vocab_prompt(self.settings.get("transcribe.vocab")), previous_text[-200:]] if x)
        result = mlx_whisper.transcribe(
            audio, path_or_hf_repo=self.path, word_timestamps=True, initial_prompt=prompt or None,
            language=self.settings.get("transcribe.language") or None, condition_on_previous_text=False,
            verbose=None,
        )
        words = []
        for seg in result["segments"]:
            for w in seg.get("words", []):
                text = w["word"].strip()
                if text:
                    words.append(Word(round(offset + w["start"], 3), round(offset + w["end"], 3), text,
                                      round(float(w["probability"]), 3)))
        return words

    def _parakeet_clip(self, audio, offset: float) -> list[Word]:
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        model = self._parakeet
        mel = get_logmel(mx.array(audio), model.preprocessor_config)
        result = model.generate(mel)[0]
        words: list[Word] = []
        for sentence in result.sentences:
            merge_tokens(sentence.tokens, words)
        for w in words:
            w.start, w.end = round(w.start + offset, 3), round(w.end + offset, 3)
        return words
