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


def make_glowing_halo_frame(size: int, rad: float, color_rgb: tuple[int, int, int], style: str) -> Image.Image:
    """Render one soft, dreamy, neon-colored blurry SleepTube-style halo frame (no harsh white ring)."""
    r, g, b = color_rgb
    cx = cy = size / 2.0

    # Layer 1: Soft radial center/horizon glow flare in pure neon color
    flare = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    df = ImageDraw.Draw(flare)
    fr = rad * 0.78
    df.ellipse((cx - fr, cy - fr, cx + fr, cy + fr), fill=(r, g, b, 46))
    flare = flare.filter(ImageFilter.GaussianBlur(radius=max(36, int(size * 0.12))))

    # Layer 2: Wide dreamy outer neon aura
    aura = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    da = ImageDraw.Draw(aura)
    da.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(r, g, b, 190), width=max(22, int(size * 0.048)))
    if style == "double_halo":
        rad2 = rad * 0.78
        da.ellipse((cx - rad2, cy - rad2, cx + rad2, cy + rad2), outline=(r, g, b, 120), width=max(12, int(size * 0.025)))
    aura = aura.filter(ImageFilter.GaussianBlur(radius=max(28, int(size * 0.062))))

    # Layer 3: Mid saturated neon bloom
    bloom = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    db = ImageDraw.Draw(bloom)
    db.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(r, g, b, 245), width=max(12, int(size * 0.024)))
    if style == "double_halo":
        rad2 = rad * 0.78
        db.ellipse((cx - rad2, cy - rad2, cx + rad2, cy + rad2), outline=(r, g, b, 175), width=max(7, int(size * 0.014)))
    bloom = bloom.filter(ImageFilter.GaussianBlur(radius=max(10, int(size * 0.020))))

    # Layer 4: Soft blurry neon-tinted inner glow (NO sharp white outline)
    core = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    dc = ImageDraw.Draw(core)
    cr = int(r + (255 - r) * 0.35)
    cg = int(g + (255 - g) * 0.35)
    cb = int(b + (255 - b) * 0.35)
    dc.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(cr, cg, cb, 175), width=max(5, int(size * 0.009)))
    if style == "double_halo":
        rad2 = rad * 0.78
        dc.ellipse((cx - rad2, cy - rad2, cx + rad2, cy + rad2), outline=(cr, cg, cb, 120), width=max(3, int(size * 0.005)))
    core = core.filter(ImageFilter.GaussianBlur(radius=max(4, int(size * 0.006))))

    out = Image.alpha_composite(flare, aura)
    out = Image.alpha_composite(out, bloom)
    return Image.alpha_composite(out, core)


def _vibrant_rgb_from_image(im: Image.Image) -> tuple[int, int, int]:
    """Return the most vibrant dominant neon (R, G, B) from an image's upper-center region."""
    im = im.convert("RGB").resize((96, 54), Image.Resampling.BILINEAR)
    crop = im.crop((10, 4, 86, 40))
    best_score = -1.0
    best_rgb = (217, 107, 255)
    for r, g, b in crop.get_flattened_data() if hasattr(crop, "get_flattened_data") else crop.getdata():
        mx, mn = max(r, g, b), min(r, g, b)
        sat = mx - mn
        if mx < 45 or sat < 25:
            continue
        score = sat * (0.6 + 0.4 * (mx / 255.0))
        if score > best_score:
            best_score = score
            best_rgb = (r, g, b)
    mx = max(best_rgb)
    if mx > 0:
        scale = min(255.0 / mx, 1.45)
        best_rgb = tuple(min(255, int(c * scale)) for c in best_rgb)  # type: ignore[assignment]
    return best_rgb


def sample_per_frame_neon_colors(clip: Path, num_frames: int = 300) -> list[tuple[int, int, int]]:
    """Sample dominant neon color across the entire clip and smoothly interpolate for every frame."""
    import shutil
    probe_dir = clip.parent / "_color_probes"
    shutil.rmtree(probe_dir, ignore_errors=True)
    probe_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(clip), "-vf", "fps=3,scale=96:54", str(probe_dir / "p_%03d.png")],
        check=False,
    )
    files = sorted(probe_dir.glob("p_*.png"))
    if not files:
        shutil.rmtree(probe_dir, ignore_errors=True)
        return [(217, 107, 255)] * num_frames

    key_rgbs = [_vibrant_rgb_from_image(Image.open(f)) for f in files]
    shutil.rmtree(probe_dir, ignore_errors=True)

    # Smooth keyframes cyclically so 10s loop wrap-around has zero color jump
    k_len = len(key_rgbs)
    smoothed = []
    for idx in range(k_len):
        p_rgb = key_rgbs[(idx - 1) % k_len]
        c_rgb = key_rgbs[idx]
        n_rgb = key_rgbs[(idx + 1) % k_len]
        smoothed.append((
            (p_rgb[0] + 2 * c_rgb[0] + n_rgb[0]) // 4,
            (p_rgb[1] + 2 * c_rgb[1] + n_rgb[1]) // 4,
            (p_rgb[2] + 2 * c_rgb[2] + n_rgb[2]) // 4,
        ))

    out: list[tuple[int, int, int]] = []
    for i in range(num_frames):
        pos = (i / num_frames) * k_len
        i0 = int(pos) % k_len
        i1 = (i0 + 1) % k_len
        frac = pos - int(pos)
        c0, c1 = smoothed[i0], smoothed[i1]
        out.append((
            int(c0[0] + (c1[0] - c0[0]) * frac),
            int(c0[1] + (c1[1] - c0[1]) * frac),
            int(c0[2] + (c1[2] - c0[2]) * frac),
        ))
    return out


def make_breathing_halo_sequence(
    height: int,
    color_hex: str,
    style: str,
    seq_dir: Path,
    num_frames: int = 300,
    per_frame_rgbs: list[tuple[int, int, int]] | None = None,
) -> bool:
    """Pre-render 300 jitter-free, multi-pass neon breathing halo PNGs with dynamic per-frame color tracking."""
    import math
    if style == "none":
        return False
    fallback_rgb = (217, 107, 255)
    h_str = (color_hex or "").strip().lstrip("#")
    if len(h_str) == 6:
        try:
            fallback_rgb = (int(h_str[0:2], 16), int(h_str[2:4], 16), int(h_str[4:6], 16))
        except ValueError:
            pass

    seq_dir.mkdir(parents=True, exist_ok=True)
    size = int(height * 0.84)
    base_rad = size * 0.35

    for i in range(num_frames):
        phase = math.sin(2.0 * math.pi * i / num_frames)
        rad = base_rad * (1.0 + 0.045 * phase)
        rgb = per_frame_rgbs[i] if (per_frame_rgbs and i < len(per_frame_rgbs)) else fallback_rgb
        frame = make_glowing_halo_frame(size, rad, rgb, style)
        frame.save(seq_dir / f"h_{i:04d}.png")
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
    """Overlay SleepTube dreamy bloom/vignette/hue-drift + smooth neon breathing halo + top-right logo."""
    import shutil
    use_dark = is_clip_corner_bright(clip, width)
    logo_img = make_trimmed_white_logo(logo_black, target_width=int(width * 0.115), dark=use_dark)
    per_frame_rgbs = sample_per_frame_neon_colors(clip, num_frames=300) if halo_style != "none" else None
    seq_dir = out_mp4.parent / "_halo_seq"
    has_halo = make_breathing_halo_sequence(height, halo_color, halo_style, seq_dir, num_frames=300, per_frame_rgbs=per_frame_rgbs)

    if not logo_img and not has_halo:
        out_mp4.write_bytes(clip.read_bytes())
        return

    inputs = ["-i", str(clip)]
    filters = []
    cur = "[0:v]"
    idx = 1

    if has_halo:
        # Dreamy SleepTube dark-illustration treatment: darkened moody edges + soft bloom + color-locked neon halo
        filters.append(
            f"{cur}split[bg_raw][bg_blur_in];"
            f"[bg_blur_in]gblur=sigma=14[bg_blur];"
            f"[bg_raw][bg_blur]blend=all_mode=screen:all_opacity=0.20,"
            f"eq=brightness=-0.07:contrast=1.06,"
            f"vignette=angle=PI/3.5[bg_dreamy]"
        )
        cur = "[bg_dreamy]"
        inputs += ["-framerate", "30", "-i", str(seq_dir / "h_%04d.png")]
        filters.append(
            f"{cur}[{idx}:v]overlay=x='(W-w)/2':y='(H-h)/2':shortest=1:format=auto,"
            f"hue=h='5*sin(2*PI*t/10)':s=1.06[bg_halo]"
        )
        cur = "[bg_halo]"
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
    shutil.rmtree(seq_dir, ignore_errors=True)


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
    render_transparent_card(clip, outro_png, 2.5, outro_mp4)
    render_body_with_corner_logo(
        clip, logo_path, width, height, body_mp4,
        halo_style=args.halo_style, halo_color=args.halo_color,
    )

    # 2. Encode 60s master audio once to AAC 192k
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(audio_wav), "-c:a", "aac", "-b:a", "192k", str(audio_aac)],
        check=True,
    )

    # 3. Concat [5s transparent Welcome] + [8s/10s body with top-right logo * N] + [5s transparent Outro]
    body_loops = max(1, (seconds - 10) // 8 + 1)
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
