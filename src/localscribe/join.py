"""Joins words with speaker turns. Each word gets a speaker. A segment breaks where the speaker changes."""

from __future__ import annotations

from .work import Segment, Turn, Word


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def speaker_of(word: Word, turns: list[Turn], starts: list[float], max_turn: float, near_s: float = 1.0) -> str | None:
    """The speaker whose turns cover most of the word.

    A word with no cover gets the speaker of the nearest turn within near_s. This happens at the
    edges of turns, because word times and turn times come from different models.
    """
    import bisect

    covered: dict[str, float] = {}
    i = bisect.bisect_right(starts, word.end)
    # Turns that start after the word cannot cover it. Turns that start long before it cannot either.
    j = i - 1
    while j >= 0 and turns[j].start >= word.start - max_turn - near_s:
        t = turns[j]
        o = overlap(word.start, word.end, t.start, t.end)
        if o > 0:
            covered[t.speaker] = covered.get(t.speaker, 0.0) + o
        j -= 1
    if covered:
        return max(covered, key=covered.get)
    best, best_gap = None, near_s
    for t in turns[max(0, i - 50): i + 50]:
        gap = max(t.start - word.end, word.start - t.end)
        if gap < best_gap:
            best, best_gap = t.speaker, gap
    return best


def assign(words: list[Word], turns: list[Turn]) -> None:
    turns = sorted(turns, key=lambda t: t.start)
    starts = [t.start for t in turns]
    max_turn = max((t.end - t.start for t in turns), default=0.0)
    last = None
    for w in words:
        w.speaker = speaker_of(w, turns, starts, max_turn) if turns else None
        # A word with no speaker near it belongs to the speaker before it.
        if w.speaker is None:
            w.speaker = last
        last = w.speaker


def resegment(words: list[Word], segments: list[Segment], max_gap_s: float = 2.0) -> list[Segment]:
    """New segments: a segment of the speech model breaks where the speaker changes or at a long pause."""
    out: list[Segment] = []
    for seg in segments:
        current: list[int] = []
        for i in seg.words:
            if current:
                prev = words[current[-1]]
                if words[i].speaker != prev.speaker or words[i].start - prev.end > max_gap_s:
                    out.append(make_segment(words, current))
                    current = []
            current.append(i)
        if current:
            out.append(make_segment(words, current))
    return merge_same_speaker(words, out)


def make_segment(words: list[Word], indexes: list[int]) -> Segment:
    return Segment(words[indexes[0]].start, words[indexes[-1]].end, words[indexes[0]].speaker,
                   " ".join(words[i].text for i in indexes), list(indexes))


def merge_same_speaker(words: list[Word], segments: list[Segment], max_gap_s: float = 1.0,
                       max_len_s: float = 30.0) -> list[Segment]:
    """Joins neighbor segments of the same speaker into one, when the gap is short and the result is not too long."""
    out: list[Segment] = []
    for seg in segments:
        prev = out[-1] if out else None
        if (prev is not None and prev.speaker == seg.speaker and seg.start - prev.end <= max_gap_s
                and seg.end - prev.start <= max_len_s):
            out[-1] = make_segment(words, prev.words + seg.words)
        else:
            out.append(seg)
    return out


def speakers_in(words: list[Word]) -> list[str]:
    """The speaker ids in order of first speech."""
    seen: list[str] = []
    for w in words:
        if w.speaker and w.speaker not in seen:
            seen.append(w.speaker)
    return seen
