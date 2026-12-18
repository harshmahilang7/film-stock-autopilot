"""Cloud ffmpeg assembler: builds animated Welcome + Outro cards (centered logo) + loops 10s clip via -c:v copy."""

import argparse
import os
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def parse_duration_seconds(spec: str) -> int:
    """Parse '1h', '3h', '8h', '30m', '1m', or raw seconds into integer seconds."""
    spec = spec.strip().lower()
    if spec.isdigit():
        return int(spec)
    total = 0
    for val, unit in re.findall(r"(\d+)\s*([hms])", spec):
        v = int(val)
        total += v * 3600 if unit == "h" else v * 60 if unit == "m" else v
    if total <= 0:
        raise ValueError(f"Invalid duration spec: {spec}")
    return total


def probe_video_size(clip: Path) -> tuple[int, int]:
    """Detect width and height of clip_10s.mp4 so intro/outro cards match exactly."""
    info = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(clip)],
        capture_output=True, text=True, encoding="utf-8", errors="ignore",
    ).stderr
    m = re.search(r"Video:.*?(\d{3,5})x(\d{3,5})", info)
    return (int(m.group(1)), int(m.group(2))) if m else (2560, 1440)


def make_card_image(width: int, height: int, logo_black: Path, label: str, out_png: Path) -> None:
    """Render a clean dark card with centered trimmed white Filmstock HD logo + label."""
    canvas = Image.new("RGB", (width, height), (8, 10, 16))
    draw = ImageDraw.Draw(canvas)

    if logo_black.exists():
        logo = Image.open(logo_black).convert("RGBA")
        bbox = logo.getbbox()
        if bbox:
            logo = logo.crop(bbox)
        _, _, _, a = logo.split()
        white = Image.merge("RGBA", (
            Image.new("L", logo.size, 255),
            Image.new("L", logo.size, 255),
            Image.new("L", logo.size, 255),
            a,
        ))
        target_w = int(width * 0.34)
        target_h = max(1, int(white.height * (target_w / white.width)))
        white = white.resize((target_w, target_h), Image.Resampling.LANCZOS)
        lx = (width - target_w) // 2
        ly = (height - target_h) // 2 - int(height * 0.05)
        canvas.paste(white, (lx, ly), white)
        text_y = ly + target_h + int(height * 0.045)
    else:
        text_y = height // 2

    font = None
    for cand in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "C:/Windows/Fonts/georgia.ttf",
        "C:/Windows/Fonts/times.ttf",
    ]:
        if os.path.exists(cand):
            font = ImageFont.truetype(cand, int(height * 0.042))
            break
    if font is None:
        font = ImageFont.load_default()

    tb = draw.textbbox((0, 0), label, font=font)
    tx = (width - (tb[2] - tb[0])) // 2
    draw.text((tx, text_y), label, font=font, fill=(225, 228, 235))
    canvas.save(out_png)


def render_animated_card(card_png: Path, width: int, height: int, out_mp4: Path) -> None:
    """Render a 5-second smoothly animated (fade in/out + gentle zoom) card matching H.264 stream params."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-loop", "1", "-i", str(card_png),
            "-filter_complex",
            f"[0:v]scale=w='iw*(1+0.012*t)':h=-1:eval=frame,crop={width}:{height},"
            "fps=30,fade=t=in:st=0:d=1.2,fade=t=out:st=3.8:d=1.2,format=yuv420p[v]",
            "-map", "[v]", "-t", "5",
            "-c:v", "libx264", "-preset", "medium", "-crf", "22",
            "-maxrate", "3000k", "-bufsize", "6000k", "-an",
            str(out_mp4),
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", default="build")
    parser.add_argument("--duration", default="1h")
    parser.add_argument("--logo", default=str(Path(__file__).resolve().parent.parent / "assets" / "logo_black.png"))
    parser.add_argument("--out", default="build/final.mp4")
    args = parser.parse_args()

    build_dir = Path(args.build_dir)
    clip = build_dir / "clip_10s.mp4"
    audio_wav = build_dir / "audio_60s.wav"
    audio_aac = build_dir / "audio_60s.m4a"
    out_mp4 = Path(args.out)

    seconds = parse_duration_seconds(args.duration)
    width, height = probe_video_size(clip)
    logo_path = Path(args.logo)

    # Render 5s animated Welcome (intro) and Thank You for Watching (outro) cards
    intro_png, outro_png = build_dir / "intro_card.png", build_dir / "outro_card.png"
    intro_mp4, outro_mp4 = build_dir / "intro_5s.mp4", build_dir / "outro_5s.mp4"
    make_card_image(width, height, logo_path, "Welcome to Filmstock HD", intro_png)
    make_card_image(width, height, logo_path, "Thank You for Watching", outro_png)
    render_animated_card(intro_png, width, height, intro_mp4)
    render_animated_card(outro_png, width, height, outro_mp4)

    # Encode 60s master audio once to AAC 192k
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(audio_wav), "-c:a", "aac", "-b:a", "192k", str(audio_aac)],
        check=True,
    )

    # Build concat list: [5s Welcome] + [10s clip * N] + [5s Outro]
    body_loops = max(1, (seconds - 10) // 10)
    concat_file = build_dir / "concat_list.txt"
    with open(concat_file, "w", encoding="utf-8") as f:
        f.write(f"file '{intro_mp4.resolve().as_posix()}'\n")
        for _ in range(body_loops):
            f.write(f"file '{clip.resolve().as_posix()}'\n")
        f.write(f"file '{outro_mp4.resolve().as_posix()}'\n")

    print(f"[assemble] Muxing {seconds}s video (Welcome + {body_loops}x10s + Outro) via stream-copy...")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-stream_loop", "-1", "-i", str(audio_aac),
            "-t", str(seconds),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "copy",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[assemble] Finished {out_mp4} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
