"""Convert original Playwright recordings to social MP4s and a short GitHub GIF."""

import argparse
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path("artifacts")
OUT = Path("docs/demo")


def encoder():
    tool = shutil.which("ffmpeg")
    if tool:
        return tool
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        raise SystemExit("Install imageio-ffmpeg or use the original captures in artifacts/raw.")


def media_info(path):
    log = subprocess.run([encoder(), '-hide_banner', '-i', str(path)], capture_output=True,
                         text=True).stderr
    match = re.search(r'Duration: (\d+):(\d+):([\d.]+)', log)
    if not match:
        raise RuntimeError(log)
    h, m, s = match.groups()
    size = re.search(r'Video: (\w+).*? (\d+)x(\d+)[, ]', log)
    if not size:
        raise RuntimeError(log)
    codec, width, height = size.groups()
    return int(h)*3600 + int(m)*60 + float(s), codec, f"{width}:{height}"


def export(orientation):
    source = ROOT / "raw" / f"{orientation}.webm"
    landscape = orientation == 'landscape'
    title = 'digit-recognition-demo' if landscape else 'instagram-reels'
    dimensions = '1920:1080' if landscape else '1080:1920'
    if orientation not in ('landscape', 'portrait'):
        raise ValueError("Expected landscape or portrait")
    dest = OUT / f'neurosketch-{title}.mp4'
    ffmpeg = [encoder(), '-loglevel', 'error', '-y']
    subprocess.run([*ffmpeg, '-ss', '0.4', '-i', str(source),
                    '-vf', f'scale={dimensions}:flags=lanczos,setsar=1' + ('' if landscape else ',fps=30'),
                    '-an', '-c:v', 'libx264', '-crf', '16', '-preset', 'fast',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(dest)], check=True)
    seconds, codec, resolution = media_info(dest)
    if resolution != dimensions or codec != "h264":
        raise ValueError(f"Unexpected stream {resolution} {codec}")
    print(dest, seconds, dimensions, flush=True)
    if not 45 <= seconds <= 60:
        raise ValueError("Review the timings and repeat the recording")
    if landscape:
        palette = ('fps=10,scale=850:-2:flags=lanczos,split[a][b];'
                   '[a]palettegen=stats_mode=diff:reserve_transparent=0[p];'
                   '[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle')
        subprocess.run([*ffmpeg, '-ss', '2.4', '-t', '12', '-i', str(source),
                        '-vf', palette, '-loop', '0', str(OUT / 'live-digit-recognition.gif')], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('formats', nargs='*', default=['landscape','portrait'])
    OUT.mkdir(exist_ok=True, parents=True)
    for layout in parser.parse_args().formats:
        export(layout)
