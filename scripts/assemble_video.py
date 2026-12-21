"""Cloud ffmpeg assembler: transparent fade-in/out Welcome & Outro cards over 2K video + top-right logo body."""

import argparse
import os
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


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
    """Detect width and height of clip_10s.mp4."""
    info = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(clip)],
        capture_output=True, text=True, encoding="utf-8", errors="ignore",
    ).stderr
    m = re.search(r"Video:.*?(\d{3,5})x(\d{3,5})", info)
    return (int(m.group(1)), int(m.group(2))) if m else (2560, 1440)


def make_trimmed_white_logo(logo_black: Path, target_width: int, dark: bool = False) -> Image.Image | None:
    """Trim transparent padding and return white (or original dark) RGBA logo."""
    if not logo_black.exists():
        return None
    logo = Image.open(logo_black).convert("RGBA")
    bbox = logo.getbbox()
    if bbox:
        logo = logo.crop(bbox)
    if not dark:
        _, _, _, a = logo.split()
        logo = Image.merge("RGBA", (
            Image.new("L", logo.size, 255),
            Image.new("L", logo.size, 255),
            Image.new("L", logo.size, 255),
            a,
        ))
    ratio = target_width / logo.width
    return logo.resize((target_width, max(1, int(logo.height * ratio))), Image.Resampling.LANCZOS)


def is_clip_corner_bright(clip: Path, width: int, threshold: float = 145.0) -> bool:
    """Check if the top-right corner of the video is bright/white."""
    frame_png = clip.with_suffix(".probe.png")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(clip), "-vframes", "1", str(frame_png)], check=False)
    if not frame_png.exists():
        return False
    im = Image.open(frame_png).convert("L")
    crop = im.crop((max(0, width - int(width * 0.16)), 10, width - 10, int(width * 0.08)))
    pixels = list(crop.getdata())
    frame_png.unlink(missing_ok=True)
    return (sum(pixels) / max(1, len(pixels))) > threshold


def make_transparent_card_overlay(
    width: int, height: int, logo_black: Path, top_label: str | None, bottom_label: str | None, out_png: Path
) -> None:
    """Create a transparent RGBA overlay matching cards.py: optional 'WELCOME TO' above logo, or 'Thank you for watching' below."""
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 95))
    draw = ImageDraw.Draw(overlay)

    font = None
    for cand in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "C:/Windows/Fonts/georgia.ttf",
        "C:/Windows/Fonts/times.ttf",
    ]:
        if os.path.exists(cand):
            font = ImageFont.truetype(cand, int(height * 0.036))
            break
    if font is None:
        font = ImageFont.load_default()

    white = make_trimmed_white_logo(logo_black, target_width=int(width * 0.30))
    if white:
        lx = (width - white.width) // 2
        ly = (height - white.height) // 2 + (int(height * 0.03) if top_label else -int(height * 0.03))
        overlay.alpha_composite(white, dest=(lx, ly))
    else:
        ly, white = height // 2, None

    if top_label:
        tb = draw.textbbox((0, 0), top_label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = (width - tw) // 2
        ty = ly - th - int(height * 0.04)
        line_y = ty + th // 2 + 2
        line_w = int(width * 0.05)
        gap = int(width * 0.015)
        draw.line([(tx - gap - line_w, line_y), (tx - gap, line_y)], fill=(255, 255, 255, 190), width=2)
        draw.line([(tx + tw + gap, line_y), (tx + tw + gap + line_w, line_y)], fill=(255, 255, 255, 190), width=2)
        draw.text((tx + 2, ty + 2), top_label, font=font, fill=(0, 0, 0, 200))
        draw.text((tx, ty), top_label, font=font, fill=(255, 255, 255, 255))

    if bottom_label:
        tb = draw.textbbox((0, 0), bottom_label, font=font)
        tw = tb[2] - tb[0]
        tx = (width - tw) // 2
        ty = (ly + white.height if white else height // 2) + int(height * 0.04)
        draw.text((tx + 2, ty + 2), bottom_label, font=font, fill=(0, 0, 0, 200))
        draw.text((tx, ty), bottom_label, font=font, fill=(255, 255, 255, 255))

    overlay.save(out_png)


def render_transparent_card(clip: Path, overlay_png: Path, start_sec: float, out_mp4: Path) -> None:
    """Overlay transparent card with smooth fade-in/out onto real video (zero shake)."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-ss", str(start_sec), "-t", "5", "-i", str(clip),
            "-loop", "1", "-t", "5", "-i", str(overlay_png),
            "-filter_complex",
            "[1:v]format=rgba,fade=t=in:st=0:d=1.0:alpha=1,fade=t=out:st=4.0:d=1.0:alpha=1[ov];"
            "[0:v][ov]overlay=0:0:format=auto,format=yuv420p[v]",
            "-map", "[v]", "-r", "30",
            "-c:v", "libx264", "-preset", "medium", "-crf", "22",
            "-maxrate", "3000k", "-bufsize", "6000k", "-an",
            str(out_mp4),
        ],
        check=True,
    )


def make_glowing_halo_png(height: int, color_hex: str, style: str, out_png: Path) -> bool:
    """Create a square RGBA glowing SleepTube-style breathing circle PNG."""
    if style == "none":
        return False
    h_str = (color_hex or "").strip().lstrip("#")
    r, g, b = (217, 107, 255)
    if len(h_str) == 6:
        try:
            r, g, b = (int(h_str[0:2], 16), int(h_str[2:4], 16), int(h_str[4:6], 16))
        except ValueError:
            pass

    size = int(height * 0.78)
    cx = cy = size // 2
    rad = int(size * 0.39)

    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow)
    dg.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(r, g, b, 210), width=max(10, int(height * 0.014)))
    if style == "double_halo":
        rad2 = int(size * 0.31)
        dg.ellipse((cx - rad2, cy - rad2, cx + rad2, cy + rad2), outline=(r, g, b, 135), width=max(6, int(height * 0.008)))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=max(10, int(height * 0.014))))

    core = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    dc = ImageDraw.Draw(core)
    dc.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(255, 255, 255, 225), width=max(3, int(height * 0.004)))
    if style == "double_halo":
        rad2 = int(size * 0.31)
        dc.ellipse((cx - rad2, cy - rad2, cx + rad2, cy + rad2), outline=(255, 255, 255, 145), width=max(2, int(height * 0.0025)))

    Image.alpha_composite(glow, core).save(out_png)
    return True


def render_body_with_corner_logo(
    clip: Path,
    logo_black: Path,
    width: int,
    height: int,
    out_mp4: Path,
    halo_style: str = "single_pulse",
    halo_color: str = "#D96BFF",
) -> None:
    """Overlay breathing SleepTube-style glowing halo (optional) + auto-contrasted top-right logo."""
    use_dark = is_clip_corner_bright(clip, width)
    logo_img = make_trimmed_white_logo(logo_black, target_width=int(width * 0.115), dark=use_dark)
    halo_png = out_mp4.with_suffix(".halo.png")
    has_halo = make_glowing_halo_png(height, halo_color, halo_style, halo_png)

    if not logo_img and not has_halo:
        out_mp4.write_bytes(clip.read_bytes())
        return

    inputs = ["-i", str(clip)]
    filters = []
    cur = "[0:v]"
    idx = 1

    if has_halo:
        inputs += ["-loop", "1", "-t", "10", "-i", str(halo_png)]
        filters.append(
            f"[{idx}:v]format=rgba,scale=w='trunc(iw*(1+0.045*sin(2*PI*t/10))/2)*2':h=-1:eval=frame[halo];"
            f"{cur}[halo]overlay=x='(W-w)/2':y='(H-h)/2':shortest=1:format=auto[bg]"
        )
        cur = "[bg]"
        idx += 1

    logo_png = out_mp4.with_suffix(".corner.png")
    if logo_img:
        logo_img.save(logo_png)
        inputs += ["-i", str(logo_png)]
        filters.append(f"{cur}[{idx}:v]overlay=W-w-36:28:format=auto,format=yuv420p[v]")
    else:
        filters.append(f"{cur}format=yuv420p[v]")

    subprocess.run(
        [
            "ffmpeg", "-y", *inputs,
            "-filter_complex", ";".join(filters),
            "-map", "[v]", "-r", "30",
            "-c:v", "libx264", "-preset", "medium", "-crf", "22",
            "-maxrate", "3000k", "-bufsize", "6000k", "-an",
            str(out_mp4),
        ],
        check=True,
    )
    logo_png.unlink(missing_ok=True)
    halo_png.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", default="build")
    parser.add_argument("--duration", default="1h")
    parser.add_argument("--logo", default=str(Path(__file__).resolve().parent.parent / "assets" / "logo_black.png"))
    parser.add_argument("--halo-style", default="single_pulse")
    parser.add_argument("--halo-color", default="#D96BFF")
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

    # 1. Transparent Welcome & Outro cards over the real video (corner logo hidden during cards)
    intro_png, outro_png = build_dir / "intro_overlay.png", build_dir / "outro_overlay.png"
    intro_mp4, outro_mp4 = build_dir / "intro_5s.mp4", build_dir / "outro_5s.mp4"
    body_mp4 = build_dir / "clip_body_10s.mp4"

    make_transparent_card_overlay(width, height, logo_path, "WELCOME TO", None, intro_png)
    make_transparent_card_overlay(width, height, logo_path, None, "Thank you for watching", outro_png)
    render_transparent_card(clip, intro_png, 0.0, intro_mp4)
    render_transparent_card(clip, outro_png, 5.0, outro_mp4)
    render_body_with_corner_logo(
        clip, logo_path, width, height, body_mp4,
        halo_style=args.halo_style, halo_color=args.halo_color,
    )

    # 2. Encode 60s master audio once to AAC 192k
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(audio_wav), "-c:a", "aac", "-b:a", "192k", str(audio_aac)],
        check=True,
    )

    # 3. Concat [5s transparent Welcome] + [10s body with top-right logo * N] + [5s transparent Outro]
    body_loops = max(1, (seconds - 10) // 10)
    concat_file = build_dir / "concat_list.txt"
    with open(concat_file, "w", encoding="utf-8") as f:
        f.write(f"file '{intro_mp4.resolve().as_posix()}'\n")
        for _ in range(body_loops):
            f.write(f"file '{body_mp4.resolve().as_posix()}'\n")
        f.write(f"file '{outro_mp4.resolve().as_posix()}'\n")

    print(f"[assemble] Muxing {seconds}s {width}x{height} video via stream-copy...")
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
