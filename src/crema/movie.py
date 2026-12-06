"""Writing frames to video files with ffmpeg.

Frames come from a matplotlib figure drawn with the Agg backend and are piped
to ffmpeg as raw RGBA, so no image files are written in between. MP4 (H.264,
yuv420p, playable everywhere) is the main format; GIF and WebM are made from
it.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError(
            "ffmpeg not found: install it (for example `brew install ffmpeg` or "
            "`apt install ffmpeg`) or `pip install coffee-crema[ffmpeg]`"
        ) from None


class Movie:
    """Context manager: ``with Movie(path, fig, fps) as m: ...; m.frame()``."""

    def __init__(self, path, fig, fps=30, crf=18, preset="slow"):
        self.path = Path(path)
        self.fig = fig
        self.fps = fps
        self.crf = crf
        self.preset = preset
        self.frames = 0
        self._proc = None

    def __enter__(self):
        self.fig.canvas.draw()
        w, h = self.fig.canvas.get_width_height(physical=True)
        if w % 2 or h % 2:
            raise ValueError("frame size %dx%d must be even for H.264" % (w, h))
        self.size = (w, h)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            "%dx%d" % (w, h),
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            # Convert with the BT.709 matrix and say so, so that players do
            # not shift the colours (ffmpeg's default matrix is BT.601).
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(self.crf),
            "-preset",
            self.preset,
            "-tune",
            "film",
            "-movflags",
            "+faststart",
            str(self.path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        return self

    def frame(self, repeat=1):
        self.fig.canvas.draw()
        buf = bytes(self.fig.canvas.buffer_rgba())
        for _ in range(repeat):
            self._proc.stdin.write(buf)
            self.frames += 1

    def __exit__(self, exc_type, exc, tb):
        self._proc.stdin.close()
        code = self._proc.wait()
        if exc_type is None and code != 0:
            raise RuntimeError("ffmpeg failed with exit code %d" % code)
        return False


def to_gif(mp4, gif, width=960, fps=15):
    """Converts a video to an optimised GIF (palette per video)."""
    vf = (
        "fps=%d,scale=%d:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=256:stats_mode=diff[p];"
        "[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle" % (fps, width)
    )
    subprocess.run(
        [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf, str(gif)],
        check=True,
    )
    return Path(gif)


def to_webm(mp4, webm, crf=32):
    subprocess.run(
        [
            ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(mp4),
            "-c:v",
            "libvpx-vp9",
            "-crf",
            str(crf),
            "-b:v",
            "0",
            "-an",
            str(webm),
        ],
        check=True,
    )
    return Path(webm)


def poster(fig, path, dpi=None):
    """Saves the figure's current state as a still image."""
    fig.savefig(path, dpi=dpi or fig.dpi, facecolor=fig.get_facecolor())
    return Path(path)
