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


def probe_video_duration(clip: Path) -> float:
    """Detect duration in seconds of a clip using ffmpeg stderr."""
    info = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(clip)],
        capture_output=True, text=True, encoding="utf-8", errors="ignore",
    ).stderr
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
    if m:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    return 10.0


def probe_video_size(clip: Path) -> tuple[int, int]:
    """Detect width and height of clip_10s.mp4."""
    info = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(clip)],
        capture_output=True, text=True, encoding="utf-8", errors="ignore",
    ).stderr
    m = re.search(r"Video:.*?(\d{3,5})x(\d{3,5})", info)
    return (int(m.group(1)), int(m.group(2))) if m else (2560, 1440)


def make_trimmed_white_logo(logo_black: Path, target_width: int, dark: bool = False) -> Image.Image | None:
    """Trim transparent padding and punch out internal light details cleanly on white conversion."""
    if not logo_black.exists():
        return None
    import numpy as np
    logo = Image.open(logo_black).convert("RGBA")
    bbox = logo.getbbox()
    if bbox:
        logo = logo.crop(bbox)
    if not dark:
        arr = np.asarray(logo, dtype=np.float32)
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        cut_a = np.clip(arr[:, :, 3] * np.clip(1.0 - lum / 255.0, 0.0, 1.0), 0.0, 255.0).astype(np.uint8)
        logo = Image.new("RGBA", logo.size, (255, 255, 255, 0))
        logo.putalpha(Image.fromarray(cut_a))
        bb2 = logo.getbbox()
        if bb2:
            logo = logo.crop(bb2)
    ratio = target_width / max(1, logo.width)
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


def render_transparent_card(
    clip: Path,
    overlay_png: Path,
    start_sec: float,
    out_mp4: Path,
    blur_fade_in: bool = False,
    width: int = 2560,
    height: int = 1440,
) -> None:
    """Overlay transparent card with smooth fade-in/out onto real video (with optional blurry bokeh transition)."""
    if blur_fade_in:
        bw = max(64, (width // 6) // 2 * 2)
        bh = max(64, (height // 6) // 2 * 2)
        f_complex = (
            f"[0:v]split=2[v_sharp][v_toblur];"
            f"[v_toblur]scale={bw}:{bh}:flags=area,gblur=sigma=8,scale={width}:{height}:flags=bilinear,"
            f"eq=brightness=-0.08:saturation=1.08,format=yuva420p,fade=t=in:st=0:d=1.2:alpha=1[v_blur_a];"
            f"[v_sharp][v_blur_a]overlay=0:0:format=auto[bg_blur];"
            f"[1:v]format=rgba,fade=t=in:st=0.25:d=0.95:alpha=1,fade=t=out:st=4.0:d=0.95:alpha=1[ov];"
            f"[bg_blur][ov]overlay=0:0:format=auto,format=yuv420p[v]"
        )
    else:
        f_complex = (
            "[1:v]format=rgba,fade=t=in:st=0:d=1.0:alpha=1,fade=t=out:st=4.0:d=1.0:alpha=1[ov];"
            "[0:v][ov]overlay=0:0:format=auto,format=yuv420p[v]"
        )
    subprocess.run(
        [
            "ffmpeg", "-y", "-ss", str(start_sec), "-t", "5", "-i", str(clip),
            "-loop", "1", "-t", "5", "-i", str(overlay_png),
            "-filter_complex", f_complex,
            "-map", "[v]", "-r", "30",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-maxrate", "10000k", "-bufsize", "20000k", "-an",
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


def render_sleeptube_intro(
    clip: Path,
    width: int,
    height: int,
    title: str,
    freq_str: str,
    color_hex: str,
    out_mp4: Path,
    logo_path: Path | None = None,
) -> None:
    """Render authentic SleepTube 12s intro: Logo + PRESENTS -> Dual Binaural Wave (with subtle wave dust) -> NOW -> JUST BREATHE."""
    import math
    import re
    import cv2
    import numpy as np

    m_f = re.search(r"(\d+(?:\.\d+)?)\s*hz", freq_str or "", re.IGNORECASE)
    beat_val = float(m_f.group(1)) if m_f else 3.2
    beat_val = min(40.0, max(0.5, beat_val))
    left_hz = 74.0
    right_hz = left_hz + beat_val

    m_q = re.search(r'"([^"]{3,36})"', title or "")
    theme_title = (m_q.group(1) if m_q else re.sub(r"[^\w\s-]", "", title or "Deep Sleep")[:28]).strip() or "Deep Sleep"

    wave_word = "DELTA WAVES" if beat_val <= 4.5 else ("THETA WAVES" if beat_val <= 8.5 else ("ALPHA WAVES" if beat_val <= 14.0 else "HEALING WAVES"))
    beat_label = f"{beat_val:g} Hz"

    # Parse neon accent color for right-tone wave
    h_str = (color_hex or "").strip().lstrip("#")
    if len(h_str) == 6:
        try:
            r_c, g_c, b_c = int(h_str[0:2], 16), int(h_str[2:4], 16), int(h_str[4:6], 16)
            col_right_bgr = (b_c, g_c, r_c)
        except ValueError:
            col_right_bgr = (240, 120, 220)
    else:
        col_right_bgr = (240, 120, 220)
    col_left_bgr = (95, 190, 250)  # warm golden amber BGR

    def _font(sz: int, light: bool = True):
        cands = (
            [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-ExtraLight.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "C:/Windows/Fonts/segoeuil.ttf",
                "C:/Windows/Fonts/segoeui.ttf",
            ]
            if light
            else [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "C:/Windows/Fonts/segoeui.ttf",
                "C:/Windows/Fonts/arial.ttf",
            ]
        )
        for c in cands:
            if os.path.exists(c):
                return ImageFont.truetype(c, sz)
        return ImageFont.load_default()

    f_small = _font(max(18, int(height * 0.022)), light=True)
    f_med = _font(max(24, int(height * 0.028)), light=False)
    f_big = _font(max(36, int(height * 0.048)), light=False)
    f_hero = _font(max(44, int(height * 0.062)), light=False)

    cap = cv2.VideoCapture(str(clip))
    # Use the clean open-landscape portion (first ~1.5s before ring draws in) ping-ponged cleanly so no ghost ring appears behind wave/NOW text
    frames_raw = []
    max_open = 46
    while len(frames_raw) < max_open:
        ok, fr = cap.read()
        if not ok:
            break
        if fr.shape[1] != width or fr.shape[0] != height:
            fr = cv2.resize(fr, (width, height), interpolation=cv2.INTER_LINEAR)
        frames_raw.append(fr)
    cap.release()
    if not frames_raw:
        raise RuntimeError(f"Cannot read frames from {clip}")
    frames_bg = frames_raw + frames_raw[-2:0:-1] if len(frames_raw) > 3 else frames_raw

    logo_intro = make_trimmed_white_logo(logo_path, target_width=int(width * 0.21)) if (logo_path and logo_path.exists()) else None

    rng = np.random.default_rng(42)
    n_dust = 38
    dust_x = rng.uniform(0.18, 0.82, n_dust)
    dust_y_off = rng.uniform(-0.11, 0.11, n_dust)
    dust_vx = rng.uniform(-0.015, 0.015, n_dust)
    dust_vy = rng.uniform(-0.012, 0.012, n_dust)
    dust_rad = rng.integers(max(1, height // 600), max(3, height // 360), n_dust)

    def _draw_centered_text(im: Image.Image, text: str, y_px: int, font, alpha: int, tracked: bool = False) -> None:
        if alpha <= 2:
            return
        draw = ImageDraw.Draw(im)
        render_txt = "  ".join(text) if tracked else text
        bb = draw.textbbox((0, 0), render_txt, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = (width - tw) // 2 - bb[0]
        ty = y_px - th // 2 - bb[1]
        draw.text((tx, ty), render_txt, font=font, fill=(255, 255, 255, int(alpha)))

    def _draw_reticle(draw: ImageDraw.ImageDraw, x: int, y: int, s: int, alpha: int) -> None:
        col = (255, 255, 255, int(alpha))
        draw.line([(x - s, y), (x + s, y)], fill=col, width=2)
        draw.line([(x, y - s), (x, y + s)], fill=col, width=2)

    fps = 30
    total_f = 360  # exact 12.0s intro
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-v", "error", "-nostats",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-maxrate", "10000k", "-bufsize", "20000k",
        "-an", str(out_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    def _envelope(t_sec: float, a: float, b: float, fade: float = 0.55) -> float:
        if t_sec < a or t_sec > b:
            return 0.0
        if t_sec < a + fade:
            return max(0.0, min(1.0, (t_sec - a) / fade))
        if t_sec > b - fade:
            return max(0.0, min(1.0, (b - t_sec) / fade))
        return 1.0

    xs_wave = np.linspace(0.22 * width, 0.78 * width, 340)
    u_wave = (xs_wave - 0.22 * width) / (0.56 * width)
    wave_window = np.sin(math.pi * u_wave) ** 0.75

    try:
        for i in range(total_f):
            t_s = i / fps
            bg_src = frames_bg[i % len(frames_bg)]
            # Smooth blur fade-out in last 1.2s so intro transitions seamlessly into razor-sharp body landscape
            blur_mix = max(0.0, min(1.0, (11.8 - t_s) / 1.4)) if t_s > 10.2 else 1.0
            if blur_mix > 0.05:
                small_b = cv2.resize(bg_src, (width // 6, height // 6), interpolation=cv2.INTER_AREA)
                small_b = cv2.GaussianBlur(small_b, (21, 21), 0)
                blur_full = cv2.resize(small_b, (width, height), interpolation=cv2.INTER_LINEAR)
                dark_bg = (blur_full.astype(np.float32) * 0.52)
                if blur_mix < 0.99:
                    frame_f = bg_src.astype(np.float32) * (1.0 - blur_mix) + dark_bg * blur_mix
                else:
                    frame_f = dark_bg
            else:
                frame_f = bg_src.astype(np.float32)

            # Segment A (0.0..2.7s): FILMSTOCK PRESENTS + Theme Title
            a_title = _envelope(t_s, 0.15, 2.75, fade=0.55)
            # Segment B (2.8..8.8s): Binaural Beats Left/Right Wave Visualizer (subtle particles ONLY along waves)
            a_bin = _envelope(t_s, 2.85, 8.75, fade=0.55)
            # Segment C (8.8..10.2s): — NOW —
            a_now = _envelope(t_s, 8.75, 10.25, fade=0.35)
            # Segment D (10.2..11.8s): JUST BREATHE
            a_br = _envelope(t_s, 10.15, 11.85, fade=0.40)

            if a_bin > 0.02:
                # Subtle micro stardust hovering gently ONLY along the dual sine curve during 3..8.5s explainer
                dust_canvas = np.zeros_like(frame_f)
                for dk in range(n_dust):
                    dx = int(((dust_x[dk] + dust_vx[dk] * (t_s - 2.8)) % 0.64 + 0.18) * width)
                    dy = int((0.5 + dust_y_off[dk] + dust_vy[dk] * math.sin(t_s * 0.9 + dk)) * height)
                    cv2.circle(dust_canvas, (dx, dy), int(dust_rad[dk]), (210 * a_bin, 225 * a_bin, 255 * a_bin), -1, cv2.LINE_AA)
                frame_f += dust_canvas * 0.48

                # Draw dual crossing glowing sine waves
                amp = height * 0.088
                cy_mid = height * 0.50
                l_fade = a_bin * min(1.0, max(0.0, (t_s - 2.95) / 0.8))
                r_fade = a_bin * min(1.0, max(0.0, (t_s - 4.05) / 0.8))

                wave_layer = np.zeros_like(frame_f)
                if l_fade > 0.02:
                    ys_l = cy_mid - amp * wave_window * np.sin(2.5 * 2.0 * math.pi * u_wave - t_s * 3.1)
                    pts_l = np.column_stack([xs_wave, ys_l]).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(wave_layer, [pts_l], False, tuple(c * l_fade for c in col_left_bgr), max(3, height // 240), cv2.LINE_AA)
                if r_fade > 0.02:
                    ys_r = cy_mid - amp * wave_window * np.sin(2.5 * 2.0 * math.pi * u_wave + t_s * 3.4 + 0.9)
                    pts_r = np.column_stack([xs_wave, ys_r]).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(wave_layer, [pts_r], False, tuple(c * r_fade for c in col_right_bgr), max(3, height // 240), cv2.LINE_AA)
                glow_w = cv2.GaussianBlur(wave_layer, (0, 0), sigmaX=max(4.0, height * 0.006))
                frame_f += wave_layer * 0.85 + glow_w * 0.95

            # Typography pass on PIL RGBA overlay composited cleanly
            ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            if a_title > 0.02:
                if logo_intro is not None:
                    lw, lh = logo_intro.size
                    lx = (width - lw) // 2
                    ly = int(height * 0.31) - lh // 2
                    l_scaled = logo_intro.copy()
                    r_l, g_l, b_l, al_l = l_scaled.split()
                    al_l = al_l.point(lambda v: int(v * a_title))
                    l_scaled = Image.merge("RGBA", (r_l, g_l, b_l, al_l))
                    ov.alpha_composite(l_scaled, dest=(lx, ly))
                    _draw_centered_text(ov, "PRESENTS", int(height * 0.445), f_small, int(215 * a_title), tracked=True)
                    _draw_centered_text(ov, theme_title.upper(), int(height * 0.545), f_hero, int(250 * a_title), tracked=True)
                else:
                    _draw_centered_text(ov, "FILMSTOCK  PRESENTS", int(height * 0.42), f_small, int(215 * a_title), tracked=True)
                    _draw_centered_text(ov, theme_title.upper(), int(height * 0.51), f_hero, int(250 * a_title), tracked=True)

            if a_bin > 0.02:
                draw_ov = ImageDraw.Draw(ov)
                pad_x, pad_y = int(width * 0.06), int(height * 0.14)
                for rx, ry in ((pad_x, pad_y), (width - pad_x, pad_y), (pad_x, height - pad_y), (width - pad_x, height - pad_y)):
                    _draw_reticle(draw_ov, rx, ry, int(height * 0.012), int(120 * a_bin))
                _draw_centered_text(ov, "BINAURAL BEATS", int(height * 0.25), f_med, int(235 * a_bin), tracked=True)
                l_txt_a = int(230 * a_bin * min(1.0, max(0.0, (t_s - 3.1) / 0.6)))
                r_txt_a = int(230 * a_bin * min(1.0, max(0.0, (t_s - 4.1) / 0.6)))
                if l_txt_a > 5:
                    draw_ov.text((pad_x, int(height * 0.22)), f"{left_hz:.0f} Hz", font=f_big, fill=(255, 255, 255, l_txt_a))
                    draw_ov.text((pad_x, int(height * 0.275)), "LEFT TONE", font=f_small, fill=(225, 225, 235, int(l_txt_a * 0.85)))
                if r_txt_a > 5:
                    bb_r = draw_ov.textbbox((0, 0), f"{right_hz:g} Hz", font=f_big)
                    draw_ov.text((width - pad_x - (bb_r[2] - bb_r[0]), int(height * 0.22)), f"{right_hz:g} Hz", font=f_big, fill=(255, 255, 255, r_txt_a))
                    bb_rs = draw_ov.textbbox((0, 0), "RIGHT TONE", font=f_small)
                    draw_ov.text((width - pad_x - (bb_rs[2] - bb_rs[0]), int(height * 0.275)), "RIGHT TONE", font=f_small, fill=(225, 225, 235, int(r_txt_a * 0.85)))
                res_a = int(240 * a_bin * min(1.0, max(0.0, (t_s - 5.9) / 0.7)))
                if res_a > 5:
                    _draw_centered_text(ov, beat_label, int(height * 0.50), f_big, res_a, tracked=False)
                    _draw_centered_text(ov, wave_word, int(height * 0.74), f_med, res_a, tracked=True)

            if a_now > 0.02:
                draw_ov = ImageDraw.Draw(ov)
                line_col = (255, 255, 255, int(190 * a_now))
                draw_ov.line([(int(width * 0.36), height // 2), (int(width * 0.43), height // 2)], fill=line_col, width=2)
                draw_ov.line([(int(width * 0.57), height // 2), (int(width * 0.64), height // 2)], fill=line_col, width=2)
                _draw_centered_text(ov, "NOW", height // 2, f_med, int(245 * a_now), tracked=True)

            if a_br > 0.02:
                _draw_centered_text(ov, "JUST BREATHE", height // 2, f_med, int(245 * a_br), tracked=True)

            ov_np = np.asarray(ov, dtype=np.float32)
            alpha_ov = ov_np[:, :, 3:4] / 255.0
            ov_bgr = ov_np[:, :, [2, 1, 0]]
            frame_out = frame_f * (1.0 - alpha_ov) + ov_bgr * alpha_ov
            proc.stdin.write(np.clip(frame_out, 0, 255).astype(np.uint8).tobytes())

        proc.stdin.close()
        stderr_txt = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed rendering intro (rc={rc}): {stderr_txt[-400:]}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def make_clean_corner_logo_png(width: int, height: int, logo_black: Path, out_png: Path) -> None:
    """Place a small, discreet white cutout Filmstock HD logo slightly below the top-right corner (after intro, before outro)."""
    ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    logo_im = make_trimmed_white_logo(logo_black, target_width=max(95, int(width * 0.068)))
    if logo_im is not None:
        r, g, b, a = logo_im.split()
        fg = Image.merge("RGBA", (r, g, b, a.point(lambda v: int(v * 0.74))))
        sh_a = a.point(lambda v: int(v * 0.38)).filter(ImageFilter.GaussianBlur(radius=3))
        shadow = Image.merge("RGBA", (Image.new("L", a.size, 0), Image.new("L", a.size, 0), Image.new("L", a.size, 0), sh_a))
        pad_x, pad_y = int(width * 0.028), int(height * 0.052)
        dx = max(12, width - pad_x - fg.width)
        dy = max(16, pad_y)
        ov.alpha_composite(shadow, dest=(dx + 1, dy + 2))
        ov.alpha_composite(fg, dest=(dx, dy))
    else:
        draw = ImageDraw.Draw(ov)
        font = None
        for c in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
            if os.path.exists(c):
                font = ImageFont.truetype(c, max(16, int(height * 0.017)))
                break
        if font is None:
            font = ImageFont.load_default()
        mark = "F I L M S T O C K"
        bb = draw.textbbox((0, 0), mark, font=font)
        draw.text((width - int(width * 0.028) - (bb[2] - bb[0]), int(height * 0.052)), mark, font=font, fill=(255, 255, 255, 145))
    ov.save(out_png)


def render_sleeptube_outro(
    clip: Path,
    width: int,
    height: int,
    logo_path: Path | None,
    out_mp4: Path,
) -> None:
    """Render ring-free, intro-matching dreamy blurred 5s Outro with Filmstock HD cutout logo + THANK YOU FOR WATCHING."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(clip))
    frames_raw = []
    # Strictly stay inside u < 0.056 (~first 26 frames at 30fps) so ZERO breathing ring appears behind the outro!
    while len(frames_raw) < 26:
        ok, fr = cap.read()
        if not ok:
            break
        if fr.shape[1] != width or fr.shape[0] != height:
            fr = cv2.resize(fr, (width, height), interpolation=cv2.INTER_LINEAR)
        frames_raw.append(fr)
    cap.release()
    if not frames_raw:
        raise RuntimeError(f"Cannot read frames from {clip}")
    frames_bg = frames_raw + frames_raw[-2:0:-1] if len(frames_raw) > 3 else frames_raw

    logo_outro = make_trimmed_white_logo(logo_path, target_width=int(width * 0.21)) if (logo_path and logo_path.exists()) else None
    f_out = None
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-ExtraLight.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/segoeuil.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if os.path.exists(cand):
            f_out = ImageFont.truetype(cand, max(22, int(height * 0.025)))
            break
    if f_out is None:
        f_out = ImageFont.load_default()

    # Pre-render static logo + THANK YOU FOR WATCHING plate once, then modulate alpha cleanly per frame
    plate = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    dr_p = ImageDraw.Draw(plate)
    thanks_line = "T H A N K   Y O U   F O R   W A T C H I N G"
    bb_t = dr_p.textbbox((0, 0), thanks_line, font=f_out)
    tw_t, th_t = bb_t[2] - bb_t[0], bb_t[3] - bb_t[1]
    if logo_outro is not None:
        lw_o, lh_o = logo_outro.size
        plate.alpha_composite(logo_outro, dest=((width - lw_o) // 2, int(height * 0.40) - lh_o // 2))
        ty_o = int(height * 0.55) - th_t // 2 - bb_t[1]
    else:
        ty_o = int(height * 0.50) - th_t // 2 - bb_t[1]
    dr_p.text(((width - tw_t) // 2 - bb_t[0], ty_o), thanks_line, font=f_out, fill=(255, 255, 255, 240))
    plate_np = np.asarray(plate, dtype=np.float32)
    plate_bgr = plate_np[:, :, [2, 1, 0]]
    plate_alpha_base = plate_np[:, :, 3:4] / 255.0

    fps = 30
    total_f = 150  # 5.0s outro
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-v", "error", "-nostats",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-maxrate", "10000k", "-bufsize", "20000k",
        "-an", str(out_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(total_f):
            t_s = i / fps
            bg_src = frames_bg[i % len(frames_bg)]
            small_b = cv2.resize(bg_src, (max(64, width // 6), max(36, height // 6)), interpolation=cv2.INTER_AREA)
            small_b = cv2.GaussianBlur(small_b, (21, 21), 0)
            blur_full = cv2.resize(small_b, (width, height), interpolation=cv2.INTER_LINEAR)
            dark_blur = blur_full.astype(np.float32) * 0.50

            # Smoothly dissolve sharp->intro bokeh over first 0.9s, then hold and gently dim last 0.8s
            blur_mix = min(1.0, max(0.0, t_s / 0.90))
            frame_f = bg_src.astype(np.float32) * (1.0 - blur_mix) + dark_blur * blur_mix
            if t_s > 4.2:
                end_dim = max(0.15, 1.0 - (t_s - 4.2) / 0.80 * 0.85)
                frame_f *= end_dim

            if t_s < 0.35:
                ov_a = 0.0
            elif t_s < 1.15:
                ov_a = (t_s - 0.35) / 0.80
            elif t_s > 4.0:
                ov_a = max(0.0, 1.0 - (t_s - 4.0) / 0.90)
            else:
                ov_a = 1.0

            if ov_a > 0.01:
                a_eff = plate_alpha_base * ov_a
                frame_f = frame_f * (1.0 - a_eff) + plate_bgr * a_eff
            proc.stdin.write(np.clip(frame_f, 0, 255).astype(np.uint8).tobytes())

        proc.stdin.close()
        stderr_txt = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed rendering outro (rc={rc}): {stderr_txt[-400:]}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def render_body_with_corner_logo(
    clip: Path,
    logo_black: Path,
    width: int,
    height: int,
    out_mp4: Path,
    halo_style: str = "single_pulse",
    halo_color: str = "#D96BFF",
) -> None:
    """Overlay clean SleepTube-style bottom-left 'FILMSTOCK' wordmark (and halo if not already rendered by VFX)."""
    import shutil
    vfx_already_done = clip.with_suffix(".vfx.json").exists()
    has_halo = False
    seq_dir = out_mp4.parent / "_halo_seq"
    if not vfx_already_done and halo_style != "none":
        per_frame_rgbs = sample_per_frame_neon_colors(clip, num_frames=300)
        has_halo = make_breathing_halo_sequence(height, halo_color, halo_style, seq_dir, num_frames=300, per_frame_rgbs=per_frame_rgbs)

    wordmark_png = out_mp4.with_suffix(".wordmark.png")
    make_clean_corner_logo_png(width, height, logo_black, wordmark_png)

    inputs = ["-i", str(clip)]
    filters = []
    cur = "[0:v]"
    idx = 1

    if has_halo:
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

    inputs += ["-i", str(wordmark_png)]
    filters.append(f"{cur}[{idx}:v]overlay=0:0:format=auto,format=yuv420p[v]")

    subprocess.run(
        [
            "ffmpeg", "-y", *inputs,
            "-filter_complex", ";".join(filters),
            "-map", "[v]", "-r", "30",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-maxrate", "10000k", "-bufsize", "20000k", "-an",
            str(out_mp4),
        ],
        check=True,
    )
    wordmark_png.unlink(missing_ok=True)
    shutil.rmtree(seq_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", default="build")
    parser.add_argument("--duration", default="1h")
    parser.add_argument("--title", default="Deep Sleep Binaural Beats")
    parser.add_argument("--frequencies", default="3.2 Hz")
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
    clip_dur = probe_video_duration(clip)
    logo_path = Path(args.logo)

    # 1. Authentic SleepTube 12s Living Binaural Intro + Clean Bottom-Left Body + Outro
    intro_mp4, outro_mp4 = build_dir / "intro_5s.mp4", build_dir / "outro_5s.mp4"
    outro_png = build_dir / "outro_overlay.png"
    body_mp4 = build_dir / "clip_body_10s.mp4"

    render_sleeptube_intro(
        clip, width, height,
        title=args.title, freq_str=args.frequencies, color_hex=args.halo_color, out_mp4=intro_mp4,
        logo_path=logo_path,
    )
    # Ring-free intro-matching blurry bokeh Outro with Filmstock HD logo + THANK YOU FOR WATCHING
    outro_png.unlink(missing_ok=True)
    render_sleeptube_outro(clip, width, height, logo_path, outro_mp4)
    render_body_with_corner_logo(
        clip, logo_path, width, height, body_mp4,
        halo_style=args.halo_style, halo_color=args.halo_color,
    )

    # 2. Encode long non-repeating master audio once to AAC 192k
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(audio_wav), "-c:a", "aac", "-b:a", "192k", str(audio_aac)],
        check=True,
    )

    # 3. Concat [12s Living SleepTube Intro] + [body loop * N] + [exact remainder tail] + [5s Blurry Outro]
    body_dur = max(4.0, probe_video_duration(body_mp4))
    intro_dur = probe_video_duration(intro_mp4)
    outro_dur = probe_video_duration(outro_mp4)
    body_target = max(0.0, float(seconds) - intro_dur - outro_dur)
    full_loops = int(body_target // body_dur)
    rem = body_target - (full_loops * body_dur)
    if full_loops == 0 and rem < 0.5:
        full_loops = 1
        rem = 0.0

    tail_mp4 = build_dir / "clip_body_tail.mp4"
    tail_mp4.unlink(missing_ok=True)
    if rem >= 0.40:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(body_mp4),
                "-t", f"{rem:.3f}",
                "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-maxrate", "10000k", "-bufsize", "20000k", "-an",
                str(tail_mp4),
            ],
            check=True,
        )

    concat_file = build_dir / "concat_list.txt"
    with open(concat_file, "w", encoding="utf-8") as f:
        f.write(f"file '{intro_mp4.resolve().as_posix()}'\n")
        for _ in range(full_loops):
            f.write(f"file '{body_mp4.resolve().as_posix()}'\n")
        if tail_mp4.exists():
            f.write(f"file '{tail_mp4.resolve().as_posix()}'\n")
        f.write(f"file '{outro_mp4.resolve().as_posix()}'\n")

    print(
        f"[assemble] Muxing {seconds}s {width}x{height} video via stream-copy "
        f"(intro={intro_dur:.1f}s + {full_loops}x{body_dur:.1f}s + tail={rem if tail_mp4.exists() else 0.0:.1f}s + outro={outro_dur:.1f}s)..."
    )
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-stream_loop", "-1", "-i", str(audio_aac),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "copy",
            "-shortest",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    tail_mp4.unlink(missing_ok=True)
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[assemble] Finished {out_mp4} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
