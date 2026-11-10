"""Everything that runs ffmpeg: audio extraction, media facts, scene changes, and frame images.

The tool uses the ffmpeg binary of the imageio-ffmpeg package, so no system install is necessary.
An ffmpeg on the PATH wins when it exists.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from .config import cache_home

SAMPLE_RATE = 16000


@lru_cache(maxsize=1)
def ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def put_ffmpeg_on_path() -> None:
    """Some model packages call "ffmpeg" by name. This makes that name work in this process."""
    if shutil.which("ffmpeg"):
        return
    bin_dir = cache_home() / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    link = bin_dir / "ffmpeg"
    if not link.exists():
        link.symlink_to(ffmpeg())
    os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"


def run(args: list[str]) -> subprocess.CompletedProcess:
    cmd = [ffmpeg(), "-hide_banner", "-nostdin", *args]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-8:])
        raise RuntimeError(f"ffmpeg failed: {' '.join(cmd)}\n{tail}")
    return result


def probe(path: Path) -> dict:
    """The duration, the frame rate, and the picture size of a media file.

    ffmpeg prints the facts when it has an input and no output. It then exits with an error.
    """
    result = subprocess.run([ffmpeg(), "-hide_banner", "-nostdin", "-i", str(path)], capture_output=True, text=True)
    text = result.stderr
    info: dict = {"duration": None, "fps": None, "width": None, "height": None, "has_video": False,
                  "has_audio": False}
    m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if m:
        info["duration"] = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
    for line in text.splitlines():
        if "Stream #" not in line:
            continue
        if "Audio:" in line:
            info["has_audio"] = True
        if "Video:" in line and "attached pic" not in line and not info["has_video"]:
            info["has_video"] = True
            size = re.search(r", (\d{2,5})x(\d{2,5})", line)
            if size:
                info["width"], info["height"] = int(size[1]), int(size[2])
            fps = re.search(r"([\d.]+) fps", line)
            if fps:
                info["fps"] = float(fps[1])
    if info["duration"] is None and not (info["has_audio"] or info["has_video"]):
        raise RuntimeError(f"ffmpeg cannot read {path}:\n{text.strip()[-500:]}")
    return info


def extract_audio(video: Path, wav: Path) -> None:
    run(["-y", "-i", str(video), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(wav)])


def load_audio(wav: Path):
    import numpy as np
    import soundfile

    data, rate = soundfile.read(str(wav), dtype="float32", always_2d=False)
    if rate != SAMPLE_RATE:
        raise RuntimeError(f"{wav} has {rate} Hz. Expected {SAMPLE_RATE} Hz.")
    return np.ascontiguousarray(data)


def small_frames(video: Path, fps: float, width: int = 160, height: int = 90):
    """Yields (time, frame) for small RGB frames, fps times per second. Only one frame is in memory."""
    import numpy as np

    graph = f"fps={fps},scale={width}:{height}"
    cmd = [ffmpeg(), "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(video), "-an", "-sn", "-vf", graph,
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size = width * height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        i = 0
        while True:
            data = proc.stdout.read(size)
            if len(data) < size:
                break
            yield i / fps, np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
            i += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def changed_fraction(a, b, pixel_delta: int = 24) -> float:
    """The fraction of pixels where any color channel changed by more than pixel_delta (0 to 255)."""
    import numpy as np

    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    return float((diff > pixel_delta).mean())


def scene_changes(video: Path, threshold: float, fps: float = 2.0, window_s: float = 10.0,
                  settle_s: float = 0.5) -> list[float]:
    """The times where the picture changes. Good for slides and screen recordings.

    A change is a step where the changed fraction of the picture is at least threshold, and at
    least two times the median of the steps in the last window_s. The second rule ignores constant
    motion, such as a person who talks to the camera. Steps less than one second apart are one
    change. The result is settle_s after the change, so that a slide transition has ended.
    """
    from collections import deque

    import numpy as np

    history: deque[float] = deque(maxlen=max(1, int(window_s * fps)))
    changes: list[float] = []
    prev = None
    for t, frame in small_frames(video, fps):
        if prev is not None:
            f = changed_fraction(prev, frame)
            median = float(np.median(history)) if history else 0.0
            if f >= threshold and f >= 2 * median:
                if changes and t - changes[-1] <= 1.0:
                    changes[-1] = t
                else:
                    changes.append(t)
            history.append(f)
        prev = frame
    return [round(t + settle_s, 2) for t in changes]


def grab_frame(video: Path, time: float, out: Path, max_width: int) -> None:
    scale = f"scale='min({max_width},iw)':-2"
    run(["-y", "-ss", f"{time:.3f}", "-i", str(video), "-frames:v", "1", "-vf", scale, "-q:v", "3", str(out)])


def audio_parts(wav: Path, part_s: float = 600.0, search_s: float = 20.0):
    """Yields (offset, audio) parts of a 16 kHz WAV file, about part_s long. Only one part is in memory.

    Each cut is at the quietest 100 ms within search_s of the planned cut, so that a cut rarely
    falls inside a word.
    """
    import numpy as np
    import soundfile

    with soundfile.SoundFile(str(wav)) as f:
        if f.samplerate != SAMPLE_RATE:
            raise RuntimeError(f"{wav} has {f.samplerate} Hz. Expected {SAMPLE_RATE} Hz.")
        total = f.frames
        start = 0
        while start < total:
            planned = start + int(part_s * SAMPLE_RATE)
            if planned + int(search_s * SAMPLE_RATE) >= total:
                f.seek(start)
                yield start / SAMPLE_RATE, f.read(total - start, dtype="float32")
                return
            f.seek(start)
            audio = f.read(planned + int(search_s * SAMPLE_RATE) - start, dtype="float32")
            # Energy of 100 ms windows between planned - search_s and planned + search_s.
            win = SAMPLE_RATE // 10
            lo = int((part_s - search_s) * SAMPLE_RATE)
            region = audio[lo:]
            n = len(region) // win
            energy = (region[: n * win].reshape(n, win) ** 2).mean(axis=1)
            cut = lo + int(np.argmin(energy)) * win + win // 2
            yield start / SAMPLE_RATE, audio[:cut]
            start += cut
