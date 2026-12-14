"""Animate a single-drive chart above the drive's skeleton video, with a yellow band that
slides along the chart in step with the video.

Each video frame k is taken to show the recording at time FIRST + k / FPS seconds (by default
0 s and 15 frames per second: a GIF exported at 15 frames per second from the start of the
60 Hz recording). That time is converted to time from release with the drive's "Release Time
in Recording" on the Raw Data sheet, and the band (one video frame wide) is drawn there. The
band is hidden while the video is outside the chart's time window.

Writes OUT.gif (same frame timing as the input GIF) and OUT.mp4 (needs ffmpeg).

Usage:
    python make_synced_animation.py WORKBOOK SKELETON.gif --out T9_Drive6_Synced
        [--thrower T9] [--drive 6] [--metric "Elbow Flexion"] [--window -1.0 0.05]
        [--title TEXT] [--color COLOR] [--fps 15] [--first 0.0]

plot_single_drive.py must be in the same folder.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from openpyxl import load_workbook  # noqa: E402
from PIL import Image, ImageSequence  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))   # plot_single_drive.py beside it
from plot_single_drive import draw, read_drive  # noqa: E402

BAND_COLOR = "#FFF176"                      # the yellow of the presentation's highlight


def release_in_recording(workbook, code, drive):
    """The drive's release time, in seconds from the start of its recording."""
    wb = load_workbook(workbook, read_only=True, data_only=True)
    rows = wb[f"{code} Raw Data"].iter_rows(values_only=True)
    col = list(next(rows)).index(f"{code} Drive {drive}")
    value = next(row[col] for row in rows if row[0] == "Release Time in Recording")
    wb.close()
    return float(value)


def chart_frames(fig, ax, times, half_width, window):
    """One RGB image of the chart per video frame, with the band centered on that frame's
    time from release (hidden outside the chart's window)."""
    band = ax.axvspan(0, 0, color=BAND_COLOR, alpha=0.75, lw=0, zorder=-1)  # under grid, lines
    images = []
    for t in times:
        visible = window[0] <= t <= window[1]
        band.set_visible(visible)
        if visible:
            band.set_x(t - half_width)
            band.set_width(2 * half_width)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    return images


def stack(top, bottom):
    """The chart above the video frame, the video scaled to the chart's width."""
    scale = top.width / bottom.width
    bottom = bottom.resize((top.width, round(bottom.height * scale)), Image.LANCZOS)
    out = Image.new("RGB", (top.width, top.height + bottom.height), "white")
    out.paste(top, (0, 0))
    out.paste(bottom, (0, top.height))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("workbook", type=Path)
    ap.add_argument("gif", type=Path, help="skeleton video of the drive (animated GIF)")
    ap.add_argument("--out", type=Path, required=True, help="output name without extension")
    ap.add_argument("--thrower", default="T9")
    ap.add_argument("--drive", type=int, default=6)
    ap.add_argument("--metric", default="Elbow Flexion")
    ap.add_argument("--window", nargs=2, type=float, default=(-1.0, 0.05),
                    metavar=("START", "END"), help="chart window, s from release")
    ap.add_argument("--title", default=None)
    ap.add_argument("--color", default="#1f77b4")
    ap.add_argument("--fps", type=float, default=15.0,
                    help="recording seconds per video frame = 1 / FPS (default 15)")
    ap.add_argument("--first", type=float, default=0.0,
                    help="recording time shown by the first video frame, s (default 0)")
    args = ap.parse_args()

    name, units, key_frames, t, v = read_drive(args.workbook, args.thrower, args.drive,
                                               args.metric)
    release = release_in_recording(args.workbook, args.thrower, args.drive)
    gif = Image.open(args.gif)
    video = [f.convert("RGB") for f in ImageSequence.Iterator(gif)]
    durations = [f.info.get("duration", round(1000 / args.fps))
                 for f in ImageSequence.Iterator(Image.open(args.gif))]
    times = [args.first + k / args.fps - release for k in range(len(video))]

    fig, ax = draw(name, args.thrower, args.drive, args.metric, units, key_frames, t, v,
                   args.window, args.title, args.color, header=False, legend=False,
                   figsize=(8.5, 4.6))
    fig.set_dpi(150)
    charts = chart_frames(fig, ax, times, 0.5 / args.fps, args.window)
    plt.close(fig)
    frames = [stack(c, f) for c, f in zip(charts, video, strict=True)]

    gif_out = args.out.with_suffix(".gif")
    frames[0].save(gif_out, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=True)
    mp4_out = args.out.with_suffix(".mp4")
    w, h = (d - d % 2 for d in frames[0].size)            # H.264 needs even dimensions
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", f"{args.fps:g}", "-i", "-", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(mp4_out)]
    raw = b"".join(f.crop((0, 0, w, h)).tobytes() for f in frames)
    subprocess.run(cmd, input=raw, check=True)
    shown = [k for k, s in enumerate(times) if args.window[0] <= s <= args.window[1]]
    print(f"{len(frames)} frames; release at {release:.3f} s in the recording; band on video "
          f"frames {shown[0]}-{shown[-1]} -> {gif_out}, {mp4_out}")


if __name__ == "__main__":
    main()
