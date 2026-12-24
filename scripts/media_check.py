"""Check container sizes, decode each movie, and check GIF and screenshot integrity."""

import subprocess
from pathlib import Path

from PIL import Image

from scripts.export import OUT, encoder, media_info


def check():
    docs = Path("docs")
    lines = ["# Capture checks", "", "Both browser recordings use a scripted pointer path. "
             "The app receives ordinary mouse events and computes all values during capture. "
             "The short GIF follows the landscape recording. The MP4s are silent.", "",
             "| Output | Dimensions | Duration | Format |", "|---|---:|---:|---|"]
    for name, expected in [('digit-recognition-demo', '1920:1080'), ('instagram-reels', '1080:1920')]:
        video = OUT / f'neurosketch-{name}.mp4'
        seconds, codec, dimensions = media_info(video)
        if not (45 <= seconds <= 60 and codec == 'h264' and dimensions == expected):
            raise ValueError(f"Check {video} ({seconds}, {codec}, {dimensions})")
        subprocess.run([encoder(), '-loglevel', 'error', '-xerror', '-i', str(video),
                        '-f', 'null', '-'], check=True)
        lines.append(f"| {video.relative_to(docs)} | {dimensions.replace(':',' × ')} | {seconds:.2f} s | H.264 |")

    with Image.open(docs / 'demo/live-digit-recognition.gif') as gif:
        elapsed = 0
        for i in range(gif.n_frames):
            gif.seek(i)
            gif.load()
            elapsed += gif.info['duration']
        if gif.info.get('loop') != 0:
            raise ValueError("The preview should loop indefinitely")
        if not 5 <= elapsed/1000 <= 15 or gif.n_frames < 20:
            raise ValueError("Review the GIF")
        lines.append(f"| [live-digit-recognition.gif](../demo/live-digit-recognition.gif) | {gif.width} × {gif.height} | {elapsed/1000:.2f} s | GIF |")
    lines.extend(['', '## Browser screenshots and measured experiment figures', ''])
    for path in sorted(docs.glob("*/*.png")):
        name = path.stem
        with Image.open(path) as shot:
            shot.verify()
            lines.append(f"- [{name}](../{path.relative_to(docs)}) · {shot.width} × {shot.height}")
    lines.extend([
        "", "## Interpreting the examples", "",
        "The live dashboard, correctly recognized canvas example, activations and saliency use real inference. "
        "The two readout close-ups isolate the original panels next to the 28 × 28 model input. "
        "The canvas failure uses the scripted six in the example library. "
        "The labeled MNIST panels sample six successes and six failures with seed 42. "
        "The percentages show the winning class score after softmax. The two groups have different sizes.",
        "", "[Full test counts and limitations](verification.md) · [Reproduction steps](../reproduction.md)",
    ])
    print('\n'.join(lines))
    (docs / 'results/media-checks.md').write_text('\n'.join(lines) + '\n')


if __name__ == "__main__":
    check()
