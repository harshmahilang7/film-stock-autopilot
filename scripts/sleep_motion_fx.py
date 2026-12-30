"""Python Atmospheric Motion VFX Engine for Film Stock (SleepTube-grade seamless loops from a single 2K image).

Turns any static 16:9 image into a living, seamless looping video clip using vectorized NumPy + OpenCV:
  1. Scene-aware environmental effects (automatically matched to title/prompts):
     - Fireflies / bioluminescent forest spores with smooth pulsing bokeh & water reflections
     - Gentle diagonal rain streaks + misty window bokeh + dark glass mood
     - Liquid water surface ripples in lower reflective lake/ocean/river zones (mountains/trees stay crisp)
     - Drifting night clouds / mist layers + shimmering aurora borealis glow in upper sky
     - Twinkling night starfield + drifting volumetric dust motes
     - Warm fireplace flicker + lazy rising glowing embers
  2. Crisp SleepTube-style Breathing Ring + rotating neon comet arcs (when halo_style != 'none'),
     with subtle 'IN / OUT' + '3 • 2 • 1' breath guidance typography cleanly centered.
  3. Subtle twilight grade, edge vignette & smooth micro-dither to prevent dark gradient banding.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def detect_fx_profile(context_text: str) -> dict[str, bool]:
    """Infer strictly scene-authentic atmospheric motion layers (never forcing clouds or sun onto every video)."""
    t = context_text.lower()
    is_rain = any(k in t for k in ("rain", "drizzle", "storm", "downpour", "thunder", "windshield", "monsoon", "window rain"))
    is_fire = any(k in t for k in ("fireplace", "hearth", "embers", "bonfire", "woodstove", "campfire"))
    is_aurora = any(k in t for k in ("aurora", "northern lights", "borealis", "nebula", "cosmos", "galaxy"))
    is_water = any(k in t for k in ("lake", "ocean", "water", "waterfall", "stream", "river", "pond", "sea", "boat", "reflection", "fjord"))
    is_indoor = any(k in t for k in ("cabin", "room", "bedroom", "window", "study", "desk", "library", "cozy interior"))
    is_sky_landscape = any(k in t for k in ("cloud", "hill", "mountain", "valley", "lavender", "meadow", "sunset", "sunrise", "horizon", "twilight", "ocean", "sea", "fjord", "lake", "dusk", "dawn"))
    # Sun horizon flare ONLY on sunset/sunrise/dawn/dusk/golden horizon scenes (never midnight, cabin, aurora, or rain!)
    is_night_only = any(k in t for k in ("midnight", "night sky", "starry night", "milky way", "aurora", "winter night"))
    is_sun = any(k in t for k in ("sunset", "sunrise", "dawn", "dusk", "golden hour", "sunlight", "solar", "amber horizon")) and not (is_night_only or is_rain or is_fire)
    # Moving clouds ONLY on open sky landscapes (NOT forced inside cozy cabins, rainy windows, or waterfalls!)
    is_clouds = is_sky_landscape and not (is_indoor or is_fire or is_rain)
    # Tiny subtle fireflies ONLY when explicitly mentioned
    is_firefly = any(k in t for k in ("firefly", "fireflies", "bioluminescent glow"))
    is_stars = any(k in t for k in ("starry", "night sky", "milky way", "aurora", "cosmos", "nebula", "midnight"))
    # Gentle floating light dust motes ONLY on indoor/window/forest sunbeam scenes when not raining
    is_dust = (is_indoor or is_fire or "forest" in t or "temple" in t) and not is_clouds and not is_rain
    return {
        "clouds": is_clouds,
        "sun_glow": is_sun,
        "fireflies": is_firefly,
        "rain": is_rain,
        "water": is_water,
        "aurora": is_aurora,
        "fire": is_fire,
        "stars": is_stars,
        "dust": is_dust,
    }


def _make_seamless_noise_tile(h: int, w: int, seed: int, sigma_min: float = 18.0) -> np.ndarray:
    """Create a periodically tiling fractal 2D mist field (`[0, 1]`) so wrap-around scrolling has zero seam."""
    rng = np.random.default_rng(seed)
    low_h, low_w = max(24, h // 12), max(40, w // 12)
    base = rng.normal(0.0, 1.0, (low_h, low_w)).astype(np.float32)
    # Periodic FFT low-pass produces guaranteed seamless tile edges in X and Y
    spec = np.fft.rfft2(base)
    fy = np.fft.fftfreq(low_h)[:, None]
    fx = np.fft.rfftfreq(low_w)[None, :]
    r2 = fx * fx + fy * fy
    cutoff = 1.0 / max(4.0, sigma_min)
    spec *= np.exp(-r2 / (2.0 * cutoff * cutoff))
    smooth_small = np.fft.irfft2(spec, s=(low_h, low_w)).astype(np.float32)
    smooth_small -= smooth_small.min()
    mx = float(smooth_small.max())
    if mx > 1e-6:
        smooth_small /= mx
    return cv2.resize(smooth_small, (w, h), interpolation=cv2.INTER_CUBIC)


def _vibrant_tint_bgr(img_bgr: np.ndarray) -> tuple[int, int, int]:
    """Extract a serene natural accent BGR tint from the image so particles and arcs harmonize with artwork."""
    small = cv2.resize(img_bgr, (96, 54), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    best_score = -1.0
    best_bgr = (225, 190, 110)
    for y in range(4, 42):
        for x in range(8, 88):
            h_v, s_v, v_v = int(hsv[y, x, 0]), int(hsv[y, x, 1]), int(hsv[y, x, 2])
            if s_v < 35 or v_v < 50:
                continue
            sc = s_v * (0.5 + 0.5 * (v_v / 255.0))
            if sc > best_score:
                best_score = sc
                b, g, r = small[y, x]
                best_bgr = (int(b), int(g), int(r))
    mx = max(best_bgr) or 1
    scale = min(255.0 / mx, 1.45)
    return tuple(min(255, int(c * scale)) for c in best_bgr)  # type: ignore[return-value]


def _draw_bokeh_stamp(radius: int, color_bgr: tuple[int, int, int]) -> np.ndarray:
    """Precompute an anti-aliased radial bokeh glow sprite `(H, W, 3)` float32."""
    sz = radius * 2 + 1
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float32)
    dist = np.sqrt(xx * xx + yy * yy) / max(1.0, float(radius))
    core = np.clip(1.0 - dist * 1.4, 0.0, 1.0) ** 2.0
    halo = np.exp(-(dist * dist) * 3.8)
    alpha = np.clip(0.65 * core + 0.35 * halo, 0.0, 1.0)[..., None]
    col = np.array(color_bgr, dtype=np.float32).reshape(1, 1, 3)
    white = np.array([255.0, 255.0, 255.0], dtype=np.float32).reshape(1, 1, 3)
    return (col * 0.65 + white * 0.35 * core[..., None]) * alpha


def _stamp_add(canvas: np.ndarray, sprite: np.ndarray, cx: int, cy: int, weight: float) -> None:
    """Additively blend a glowing sprite onto canvas cleanly clipped at boundaries."""
    sh, sw = sprite.shape[:2]
    r_y, r_x = sh // 2, sw // 2
    ch, cw = canvas.shape[:2]
    x0, y0 = cx - r_x, cy - r_y
    x1, y1 = x0 + sw, y0 + sh
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(cw, x1), min(ch, y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
    canvas[dy0:dy1, dx0:dx1] += sprite[sy0:sy1, sx0:sx1] * weight


def _find_star_points(img_bgr: np.ndarray, max_stars: int = 80) -> np.ndarray:
    """Detect crisp bright pinpoint pixels in upper sky for subtle organic star twinkle."""
    h, w = img_bgr.shape[:2]
    sky_gray = cv2.cvtColor(img_bgr[: int(h * 0.52), :], cv2.COLOR_BGR2GRAY).astype(np.float32)
    local_bg = cv2.GaussianBlur(sky_gray, (15, 15), 0)
    diff = sky_gray - local_bg
    ys, xs = np.where((diff > 26.0) & (sky_gray > 110.0))
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.int32)
    strengths = diff[ys, xs]
    order = np.argsort(strengths)[::-1][: max_stars * 2]
    pts: list[tuple[int, int]] = []
    for idx in order:
        x, y = int(xs[idx]), int(ys[idx])
        if all((x - px) ** 2 + (y - py) ** 2 > 144 for px, py in pts):
            pts.append((x, y))
        if len(pts) >= max_stars:
            break
    return np.array(pts, dtype=np.int32)


def _find_water_band(img_bgr: np.ndarray) -> tuple[float, float]:
    """Locate lower reflective water zone Y bounds `[y_start_norm, y_end_norm]` safely below horizon."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    # Water regions generally have stronger horizontal stripes vs vertical texture in lower half
    row_h = np.mean(np.abs(gy), axis=1)
    row_v = np.mean(np.abs(gx), axis=1)
    # Look for horizon jump in rows 45%..72%
    mid_lo, mid_hi = int(0.48 * h), int(0.70 * h)
    # Default safe lower water band starts at 62% down to bottom
    best_y = int(0.62 * h)
    smooth_band = cv2.GaussianBlur((row_h / (row_v + 1.0)).reshape(-1, 1), (1, 21), 0).ravel()
    seg = smooth_band[mid_lo:mid_hi]
    if len(seg) > 0:
        best_y = mid_lo + int(np.argmax(seg))
    return max(0.54, min(0.72, best_y / h)), 0.98


def _parse_hex_bgr(color_hex: str, fallback_bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    h = (color_hex or "").strip().lstrip("#")
    if len(h) == 6:
        try:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            return (b, g, r)
        except ValueError:
            pass
    return fallback_bgr


def _draw_sleeptube_ring_frame(
    canvas: np.ndarray,
    u: float,
    color_bgr: tuple[int, int, int],
    style: str,
    font_cue: ImageFont.FreeTypeFont | None,
    show_cue_text: bool = True,
) -> None:
    """Render authentic SleepTube breathing circle: twin arcs -> full bright halo ring (INHALE -> HOLD -> EXHALE -> split)."""
    if style == "none":
        return

    # Lifecycle segments over normalized cycle u in [0.0, 1.0):
    #   0.00..0.06: pure serene landscape rest (alpha=0)
    #   0.06..0.18: twin comet arcs trace smoothly around circle until meeting
    #   0.18..0.46: full crisp glowing neon ring expands calmly (INHALE)
    #   0.46..0.54: peak expansion stillness (HOLD)
    #   0.54..0.80: full crisp glowing neon ring contracts smoothly (EXHALE)
    #   0.80..0.92: ring splits into twin fading comet arcs -> HOLD
    #   0.92..1.00: calm landscape rest
    if u < 0.06 or u >= 0.92:
        return

    h, w = canvas.shape[:2]
    cx, cy = w // 2, h // 2
    base_rad = min(h, w * 0.85) * 0.215

    if 0.06 <= u < 0.18:
        p = (u - 0.06) / 0.12
        ease = 0.5 - 0.5 * math.cos(math.pi * p)
        span_deg = 12.0 + 168.0 * ease
        rad = int(base_rad * 0.92)
        alpha = min(1.0, p * 2.2)
        rot_deg = -90.0 + p * 75.0
        cue_label = "INHALE" if p > 0.55 else "BREATHE WITH ME"
        cue_alpha = math.sin(math.pi * p) * 0.85
    elif 0.18 <= u < 0.46:
        b_p = (u - 0.18) / 0.28
        ease = 0.5 - 0.5 * math.cos(math.pi * b_p)
        rad = int(base_rad * (0.92 + 0.22 * ease))
        span_deg = 180.0
        alpha = 1.0
        rot_deg = -15.0 + b_p * 20.0
        cue_label = "INHALE"
        cue_alpha = math.sin(math.pi * b_p) ** 0.65
    elif 0.46 <= u < 0.54:
        b_p = (u - 0.46) / 0.08
        rad = int(base_rad * 1.14)
        span_deg = 180.0
        alpha = 1.0
        rot_deg = 5.0
        cue_label = "HOLD"
        cue_alpha = math.sin(math.pi * b_p) ** 0.65
    elif 0.54 <= u < 0.80:
        b_p = (u - 0.54) / 0.26
        ease = 0.5 - 0.5 * math.cos(math.pi * b_p)
        rad = int(base_rad * (1.14 - 0.22 * ease))
        span_deg = 180.0
        alpha = 1.0
        rot_deg = 5.0 + b_p * 25.0
        cue_label = "EXHALE"
        cue_alpha = math.sin(math.pi * b_p) ** 0.65
    else:
        p = (u - 0.80) / 0.12
        ease = 0.5 - 0.5 * math.cos(math.pi * p)
        span_deg = 180.0 * (1.0 - ease * 0.92)
        rad = int(base_rad * 0.92)
        alpha = max(0.0, 1.0 - p * 1.15)
        rot_deg = 30.0 + p * 85.0
        cue_label = "HOLD"
        cue_alpha = (1.0 - p) * 0.80

    if alpha <= 0.02:
        return

    roi_r = max(int(base_rad * 2.1), rad + int(h * 0.24))
    x0, y0 = max(0, cx - roi_r), max(0, cy - roi_r)
    x1, y1 = min(w, cx + roi_r), min(h, cy + roi_r)
    rh, rw = y1 - y0, x1 - x0
    lcx, lcy = cx - x0, cy - y0

    # Wide atmospheric radial neon glow illuminating surrounding horizon + clouds (Lavender Hill look)
    sh, sw = max(64, rh // 2), max(64, rw // 2)
    aura = np.zeros((sh, sw, 3), dtype=np.float32)
    scx, scy, srad = lcx // 2, lcy // 2, max(8, rad // 2)
    col_f = np.array(color_bgr, dtype=np.float32)

    wide_col = tuple(float(c * 0.72 * alpha) for c in col_f)
    bright_col = tuple(min(255.0, float((c * 0.40 + 150.0) * alpha)) for c in col_f)

    if span_deg >= 179.5:
        cv2.circle(aura, (scx, scy), srad, wide_col, max(6, h // 95), cv2.LINE_AA)
        if style == "double_halo":
            cv2.circle(aura, (scx, scy), int(srad * 0.78), tuple(float(v * 0.48) for v in wide_col), max(3, h // 150), cv2.LINE_AA)
    else:
        cv2.ellipse(aura, (scx, scy), (srad, srad), 0.0, rot_deg, rot_deg + span_deg, wide_col, max(4, h // 125), cv2.LINE_AA)
        cv2.ellipse(aura, (scx, scy), (srad, srad), 0.0, rot_deg + 180.0, rot_deg + 180.0 + span_deg, wide_col, max(4, h // 125), cv2.LINE_AA)

    aura_wide = cv2.GaussianBlur(aura, (0, 0), sigmaX=max(16.0, h * 0.032), borderType=cv2.BORDER_CONSTANT)
    aura_mid = cv2.GaussianBlur(aura, (0, 0), sigmaX=max(5.0, h * 0.011), borderType=cv2.BORDER_CONSTANT)
    yy, xx = np.ogrid[0:sh, 0:sw]
    s_edge = max(16.0, roi_r * 0.47)
    r_norm = np.sqrt(((xx - scx) ** 2 + (yy - scy) ** 2).astype(np.float32)) / s_edge
    t = np.clip((r_norm - 0.65) / 0.35, 0.0, 1.0)
    radial_taper = (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)
    aura_mix = (aura_wide * 0.95 + aura_mid * 0.85) * radial_taper[:, :, None]
    canvas[y0:y1, x0:x1] += cv2.resize(aura_mix, (rw, rh), interpolation=cv2.INTER_LINEAR)

    # Razor-crisp bright neon ring core
    crisp = np.zeros((rh, rw, 3), dtype=np.float32)
    if span_deg >= 179.5:
        cv2.circle(crisp, (lcx, lcy), rad, bright_col, max(2, h // 320), cv2.LINE_AA)
    else:
        cv2.ellipse(crisp, (lcx, lcy), (rad, rad), 0.0, rot_deg, rot_deg + span_deg, bright_col, max(2, h // 320), cv2.LINE_AA)
        cv2.ellipse(crisp, (lcx, lcy), (rad, rad), 0.0, rot_deg + 180.0, rot_deg + 180.0 + span_deg, bright_col, max(2, h // 320), cv2.LINE_AA)
    crisp_soft = cv2.GaussianBlur(crisp, (0, 0), sigmaX=max(1.5, h * 0.0025))
    canvas[y0:y1, x0:x1] += crisp * 0.92 + crisp_soft * 0.72

    # Clean centered breath cue ('BREATHE WITH ME' -> 'INHALE' -> 'HOLD' -> 'EXHALE')
    if show_cue_text and cue_alpha > 0.08 and font_cue is not None:
        pad = max(90, int(min(h, w) * 0.14))
        bw = max(pad * 5, int(w * 0.34))
        txt_im = Image.new("L", (bw, pad), 0)
        dr = ImageDraw.Draw(txt_im)
        tracked_lbl = " ".join(cue_label) if len(cue_label) <= 8 else cue_label
        bb = dr.textbbox((0, 0), tracked_lbl, font=font_cue)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        dr.text(((bw - tw) // 2 - bb[0], (pad - th) // 2 - bb[1]), tracked_lbl, font=font_cue, fill=int(215 * min(1.0, cue_alpha)))
        mask_arr = (np.asarray(txt_im, dtype=np.float32) / 255.0)[..., None]
        tx0 = cx - bw // 2
        ty0 = cy - pad // 2
        y0c, y1c = max(0, ty0), min(h, ty0 + pad)
        x0c, x1c = max(0, tx0), min(w, tx0 + bw)
        sub_mask = mask_arr[y0c - ty0 : y1c - ty0, x0c - tx0 : x1c - tx0]
        tint_txt = np.array([min(255.0, float(c) * 0.30 + 185.0) for c in col_f], dtype=np.float32).reshape(1, 1, 3)
        canvas[y0c:y1c, x0c:x1c] += sub_mask * tint_txt


def _load_thin_font(size: int) -> ImageFont.FreeTypeFont | None:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-ExtraLight.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/segoeuil.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if Path(cand).exists():
            try:
                return ImageFont.truetype(cand, size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_sleeptube_motion_clip(
    base_image: Path,
    out_mp4: Path,
    *,
    context_text: str = "",
    halo_style: str = "single_pulse",
    halo_color: str = "",
    out_width: int = 2560,
    out_height: int = 1440,
    fps: int = 30,
    duration_sec: float = 20.0,
) -> Path:
    """Render a seamless 2K living atmospheric motion loop from a single high-res AI image."""
    raw = cv2.imread(str(base_image), cv2.IMREAD_COLOR)
    if raw is None or raw.size == 0:
        raise FileNotFoundError(f"Cannot read base image: {base_image}")

    # Scale directly to native high-precision canvas so subpixel zoom-in / zoom-out has zero stair-step jitter
    src_h, src_w = raw.shape[:2]
    scale = max(out_width / src_w, out_height / src_h) * 1.04
    rw, rh = int(round(src_w * scale)), int(round(src_h * scale))
    resized = cv2.resize(raw, (rw, rh), interpolation=cv2.INTER_LANCZOS4)
    ox, oy = (rw - out_width) // 2, (rh - out_height) // 2
    base_fit = resized[oy : oy + out_height, ox : ox + out_width].astype(np.float32)

    # Strictly apply intro-style dreamy bokeh blur ONLY when background image came from Pollinations fallback;
    # premium models (Z-Image-Turbo, Qwen-Image, FLUX, Cloudflare, NVIDIA, GFlow) remain 100% razor-sharp!
    img_provider = ""
    meta_file = base_image.with_suffix(".meta.json")
    if meta_file.exists():
        try:
            img_provider = str(json.loads(meta_file.read_text(encoding="utf-8")).get("provider") or "").lower()
        except Exception:
            img_provider = ""
    if img_provider == "pollinations":
        bw, bh = max(64, out_width // 6), max(36, out_height // 6)
        small_b = cv2.resize(base_fit, (bw, bh), interpolation=cv2.INTER_AREA)
        small_b = cv2.GaussianBlur(small_b, (21, 21), 0)
        base_fit = cv2.resize(small_b, (out_width, out_height), interpolation=cv2.INTER_LINEAR)
        print("[vfx] Pollinations image detected -> applying intro-style bokeh blur across body (circle & logo stay crisp).", flush=True)

    fx = detect_fx_profile(context_text)
    seed_bytes = hashlib.sha256(f"{base_image.name}|{context_text[:120]}".encode("utf-8")).digest()
    seed = int.from_bytes(seed_bytes[:4], "big")
    rng = np.random.default_rng(seed)

    auto_tint = _vibrant_tint_bgr(base_fit.astype(np.uint8))
    accent_bgr = _parse_hex_bgr(halo_color, auto_tint)
    if accent_bgr == (255, 107, 217) and halo_color.strip().upper() == "#D96BFF":
        # Prefer natural scene-derived tint if default placeholder was passed
        accent_bgr = auto_tint

    total_frames = int(round(duration_sec * fps))
    print(
        f"[vfx] Rendering {out_width}x{out_height} @ {fps}fps ({total_frames}f / {duration_sec:.1f}s) | "
        f"layers={[k for k, v in fx.items() if v]} | halo={halo_style} tintBGR={accent_bgr}",
        flush=True,
    )

    # Precompute static masks & fields once outside frame loop
    yy_n, xx_n = np.mgrid[0:out_height, 0:out_width].astype(np.float32)
    y_frac = yy_n / out_height
    x_frac = xx_n / out_width

    # Soft deep perimeter vignette (rich black shadows around edges, crisp subject contrast in center)
    r_vig = np.sqrt(((x_frac - 0.5) * 1.18) ** 2 + ((y_frac - 0.48) * 1.22) ** 2)
    vig_mask = (0.94 - np.clip((r_vig - 0.16) * 0.56, 0.0, 0.46))[..., None]
    sky_weight = np.clip(1.0 - (y_frac / 0.62), 0.0, 1.0)[..., None]

    # Sun horizon lens flare & bokeh glow (ONLY enabled when scene has sunset/sunrise/dawn glow!)
    if fx["sun_glow"]:
        # Anchor subtle sun flare near warm brightest spot around upper-mid horizon (40%..70% Y)
        horiz_band = base_fit[int(0.32 * out_height) : int(0.68 * out_height), int(0.25 * out_width) : int(0.78 * out_width)]
        lum_band = np.mean(horiz_band, axis=2)
        sy_idx, sx_idx = np.unravel_index(int(np.argmax(lum_band)), lum_band.shape)
        sun_y = (int(0.32 * out_height) + sy_idx) / out_height
        sun_x = (int(0.25 * out_width) + sx_idx) / out_width
        sun_r2 = ((x_frac - sun_x) * 1.25) ** 2 + ((y_frac - sun_y) * 1.60) ** 2
        sun_bloom = np.exp(-sun_r2 * 14.0)[..., None]
        sun_core = np.exp(-sun_r2 * 95.0)[..., None]
        sun_col_bgr = np.array(
            [min(255.0, accent_bgr[0] * 0.70 + 75.0), min(255.0, accent_bgr[1] * 0.75 + 85.0), min(255.0, accent_bgr[2] * 0.85 + 95.0)],
            dtype=np.float32,
        ).reshape(1, 1, 3)
        flare_orb = _draw_bokeh_stamp(max(24, min(out_height, out_width) // 28), (int(accent_bgr[0]), int(accent_bgr[1]), int(accent_bgr[2])))
    else:
        sun_bloom = sun_core = sun_col_bgr = flare_orb = None
        sun_x = sun_y = 0.5

    # Seamless cloud shadow/contrast texture ONLY when fx["clouds"] is True
    if fx["clouds"]:
        cloud_field = _make_seamless_noise_tile(out_height // 2, out_width // 2, seed + 1, sigma_min=26.0)
        cloud_field_hi = cv2.resize(cloud_field, (out_width, out_height), interpolation=cv2.INTER_LINEAR)
    else:
        cloud_field_hi = None

    # Aurora mask (bright cyan/green/violet upper pixels)
    aurora_mask = np.zeros((out_height, out_width, 1), dtype=np.float32)
    if fx["aurora"]:
        hsv_f = cv2.cvtColor(base_fit.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        sat_lum = (hsv_f[:, :, 1] / 255.0) * (hsv_f[:, :, 2] / 255.0)
        aurora_mask = (np.clip(sat_lum * 2.2 - 0.12, 0.0, 1.0) * np.clip(1.0 - y_frac / 0.78, 0.0, 1.0))[..., None]

    # Fireplace glow mask on warm pixels
    fire_mask = np.zeros((out_height, out_width, 1), dtype=np.float32)
    if fx["fire"]:
        b_ch, g_ch, r_ch = cv2.split(base_fit)
        warmth = np.clip((r_ch - b_ch) / 95.0, 0.0, 1.0) * np.clip((r_ch - 75.0) / 140.0, 0.0, 1.0)
        fire_mask = cv2.GaussianBlur(warmth, (0, 0), sigmaX=max(8.0, out_width * 0.01))[..., None]

    # Water surface wave ROI indices
    water_y0, _ = _find_water_band(base_fit.astype(np.uint8)) if fx["water"] else (1.0, 1.0)
    water_start_row = int(water_y0 * out_height)
    if fx["water"] and water_start_row < out_height - 20:
        wy_n, wx_n = np.mgrid[water_start_row:out_height, 0:out_width].astype(np.float32)
        wy_frac = wy_n / out_height
        wx_frac = wx_n / out_width
        water_ramp = np.clip((wy_frac - water_y0) / 0.08, 0.0, 1.0)
        wh_local = out_height - water_start_row
    else:
        fx["water"] = False
        wh_local = 0

    # Delicate tiny pinprick fireflies ONLY when scene is explicitly bioluminescent firefly forest (never large white blobs!)
    n_flies = 18 if fx["fireflies"] else 0
    fly_x0 = rng.uniform(0.05, 0.95, n_flies)
    fly_y0 = rng.uniform(0.32, 0.85, n_flies)
    fly_ax = rng.uniform(0.010, 0.030, n_flies) * rng.choice([-1.0, 1.0], n_flies)
    fly_ay = rng.uniform(0.008, 0.025, n_flies) * rng.choice([-1.0, 1.0], n_flies)
    fly_fx = rng.integers(1, 3, n_flies)
    fly_fy = rng.integers(1, 4, n_flies)
    fly_px = rng.uniform(0, 2 * math.pi, n_flies)
    fly_py = rng.uniform(0, 2 * math.pi, n_flies)
    fly_pb = rng.uniform(0, 2 * math.pi, n_flies)
    fly_fb = rng.integers(1, 4, n_flies)
    fly_radii = rng.integers(max(3, out_height // 360), max(6, out_height // 180), n_flies)
    fly_colors = [accent_bgr if k % 2 == 0 else (110, 242, 225) for k in range(n_flies)]
    unique_sprites = { (int(r), c): _draw_bokeh_stamp(int(r), c) for r, c in set(zip(fly_radii, fly_colors)) }

    # Rain streaks ONLY if rain/window scene
    n_rain = 180 if fx["rain"] else 0
    rain_x0 = rng.uniform(-0.08, 1.08, n_rain)
    rain_y0 = rng.uniform(0.0, 1.0, n_rain)
    rain_speed = rng.integers(5, 10, n_rain).astype(np.float32)
    rain_len = rng.uniform(out_height * 0.022, out_height * 0.052, n_rain)
    rain_alpha = rng.uniform(0.12, 0.34, n_rain)

    # Delicate sky stars
    stars = _find_star_points(base_fit.astype(np.uint8), max_stars=45) if fx["stars"] else np.zeros((0, 2), dtype=np.int32)
    star_phases = rng.uniform(0, 2 * math.pi, len(stars))
    star_freqs = rng.integers(1, 4, len(stars))

    # Embers strictly restricted to hearth scenes
    n_embers = 24 if fx["fire"] else 0
    emb_x0 = rng.uniform(0.18, 0.45, n_embers)
    emb_y0 = rng.uniform(0.50, 0.85, n_embers)
    emb_spd = rng.integers(1, 3, n_embers)
    emb_sway = rng.uniform(0.005, 0.015, n_embers)
    emb_ph = rng.uniform(0, 2 * math.pi, n_embers)
    emb_sprite = _draw_bokeh_stamp(max(3, out_height // 280), (45, 165, 255))

    # Subtle sunlight / window-light motes ONLY for cozy indoor/forest scenes (never snowing on open hills!)
    n_dust = 22 if fx["dust"] else 0
    dust_x0 = rng.uniform(0.08, 0.92, n_dust)
    dust_y0 = rng.uniform(0.18, 0.86, n_dust)
    dust_ax = rng.uniform(0.008, 0.025, n_dust) * rng.choice([-1.0, 1.0], n_dust)
    dust_ay = rng.uniform(0.006, 0.018, n_dust) * rng.choice([-1.0, 1.0], n_dust)
    dust_ph = rng.uniform(0, 2 * math.pi, n_dust)
    dust_sprite = _draw_bokeh_stamp(max(3, min(out_height, out_width) // 260), (140, 210, 255))

    font_cue = _load_thin_font(max(20, int(min(out_height, out_width) * 0.024)))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-v", "error", "-nostats",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{out_width}x{out_height}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-maxrate", "10000k", "-bufsize", "20000k",
        "-an", str(out_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    grain_rng = np.random.default_rng(seed + 77)
    grain_pool = [grain_rng.uniform(-1.0, 1.0, (out_height, out_width, 1)).astype(np.float32) for _ in range(12)]

    try:
        for i in range(total_frames):
            u = i / total_frames
            theta = 2.0 * math.pi * u

            # 1) Cinema-smooth subpixel Zoom-In -> Zoom-Out float (Lavender Hill signature camera motion!)
            zoom = 1.0 + 0.055 * (0.5 - 0.5 * math.cos(theta))
            pan_x = (out_width * 0.008) * math.sin(theta)
            pan_y = (out_height * 0.005) * math.cos(theta)
            M = cv2.getRotationMatrix2D((out_width * 0.5, out_height * 0.5), 0.0, zoom)
            M[0, 2] += pan_x
            M[1, 2] += pan_y
            frame_f = cv2.warpAffine(
                base_fit, M, (out_width, out_height),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
            )

            if fx["water"]:
                dx_wave = (2.8 * np.sin(wy_frac * 58.0 - theta * 4.0) + 1.4 * np.cos(wx_frac * 28.0 + theta * 2.0)) * water_ramp
                dy_wave = (1.5 * np.cos(wy_frac * 64.0 + theta * 5.0)) * water_ramp
                map_x = np.clip(wx_n + dx_wave, 0, out_width - 1).astype(np.float32)
                map_y = np.clip((wy_n - water_start_row) + dy_wave, 0, wh_local - 1).astype(np.float32)
                frame_f[water_start_row:] = cv2.remap(frame_f[water_start_row:], map_x, map_y, interpolation=cv2.INTER_LINEAR)

            # 2) Scene-specific slow continuous cloud drift + contrast shading (ONLY if clouds scene — zero chalky wash!)
            shift_px = int(u * out_width) % out_width
            if fx["clouds"] and cloud_field_hi is not None:
                rolled_mist = np.roll(cloud_field_hi, shift_px, axis=1)
                # Contrast overlay: clouds gently brighten sunlit highlights & deepen shadow troughs instead of flat grey haze
                cloud_mod = (rolled_mist[..., None] - 0.45) * sky_weight
                frame_f *= 1.0 + cloud_mod * 0.24
                frame_f += np.clip(cloud_mod, 0.0, 1.0) * np.array(
                    [accent_bgr[0] * 0.28 + 12.0, accent_bgr[1] * 0.28 + 12.0, accent_bgr[2] * 0.28 + 12.0],
                    dtype=np.float32,
                ).reshape(1, 1, 3)

            # 2b) Optional Horizon Sun & Optical Lens Flare (ONLY when fx["sun_glow"] — matches Lavender Hill sun rays!)
            if fx["sun_glow"] and sun_bloom is not None:
                sun_pulse = 0.78 + 0.22 * math.sin(theta)
                frame_f += (sun_bloom * 0.34 + sun_core * 0.26) * sun_col_bgr * sun_pulse
                # Two soft optical bokeh reflections drifting slowly diagonally opposite center
                for d_mul, w_orb in ((-0.45, 0.14), (0.35, 0.10)):
                    ox_p = int((sun_x + d_mul * (sun_x - 0.5) + 0.012 * math.sin(theta)) * out_width)
                    oy_p = int((sun_y + d_mul * (sun_y - 0.5) + 0.008 * math.cos(theta)) * out_height)
                    _stamp_add(frame_f, flare_orb, ox_p, oy_p, w_orb * sun_pulse)

            # 3) Living Aurora / Northern Lights ribbon pulse
            if fx["aurora"]:
                shimmer_wave = 0.80 + 0.36 * np.sin(x_frac * 9.0 + y_frac * 4.0 - theta * 2.0) * np.sin(x_frac * 4.0 + theta)
                frame_f += frame_f * aurora_mask * np.clip(shimmer_wave - 0.80, -0.14, 0.24)[..., None] * 1.4

            # 4) Fireplace warm hearth pulse
            if fx["fire"]:
                flick = 0.08 * math.sin(theta * 5.0) + 0.05 * math.cos(theta * 8.0 + 0.7)
                warm_glow = np.array([12.0, 72.0, 145.0], dtype=np.float32).reshape(1, 1, 3)
                frame_f += fire_mask * max(-0.08, flick) * warm_glow * 2.2

            # 5) Subtle sky star twinkle
            if len(stars) > 0:
                for k, (sx, sy) in enumerate(stars):
                    tw = 0.5 + 0.5 * math.sin(theta * float(star_freqs[k]) + float(star_phases[k]))
                    if tw > 0.35:
                        cv2.circle(frame_f, (int(sx), int(sy)), 1, (200 * tw, 220 * tw, 240 * tw), -1, cv2.LINE_AA)

            # 6) SleepTube crisp high-contrast dark twilight grade + perimeter vignette (rich velvety darks, crisp foreground!)
            frame_f = (frame_f - 12.0) * 1.09
            frame_f = np.clip(frame_f, 0.0, 255.0) * vig_mask

            for k in range(n_dust):
                dx = int(((dust_x0[k] + dust_ax[k] * math.sin(theta + dust_ph[k])) % 1.0) * out_width)
                dy = int(((dust_y0[k] + dust_ay[k] * math.cos(theta + dust_ph[k])) % 1.0) * out_height)
                glow_d = 0.22 + 0.48 * (0.5 + 0.5 * math.sin(theta * 2.0 + dust_ph[k]))
                _stamp_add(frame_f, dust_sprite, dx, dy, glow_d * 0.45)

            for k in range(n_flies):
                px = int(((fly_x0[k] + fly_ax[k] * math.sin(theta * int(fly_fx[k]) + fly_px[k])) % 1.0) * out_width)
                py = int(((fly_y0[k] + fly_ay[k] * math.cos(theta * int(fly_fy[k]) + fly_py[k])) % 1.0) * out_height)
                glow = (0.25 + 0.75 * (0.5 + 0.5 * math.sin(theta * int(fly_fb[k]) + fly_pb[k]))) ** 1.5
                sp = unique_sprites[(int(fly_radii[k]), fly_colors[k])]
                _stamp_add(frame_f, sp, px, py, glow * 0.78)

            for k in range(n_embers):
                ex = int(((emb_x0[k] + emb_sway[k] * math.sin(theta * 2 + emb_ph[k])) % 1.0) * out_width)
                ey = int(((emb_y0[k] - u * int(emb_spd[k])) % 1.0) * out_height)
                eg = 0.4 + 0.6 * (0.5 + 0.5 * math.sin(theta * 3 + emb_ph[k]))
                _stamp_add(frame_f, emb_sprite, ex, ey, eg * 0.85)

            if n_rain > 0:
                rain_layer = np.zeros((out_height, out_width, 3), dtype=np.float32)
                for k in range(n_rain):
                    rx = int(((rain_x0[k] + u * 0.18 * rain_speed[k] * 0.25) % 1.08 - 0.04) * out_width)
                    ry = int(((rain_y0[k] + u * float(rain_speed[k])) % 1.0) * out_height)
                    dx_s = int(rain_len[k] * 0.22)
                    dy_s = int(rain_len[k])
                    col_r = (210 * rain_alpha[k], 222 * rain_alpha[k], 240 * rain_alpha[k])
                    cv2.line(rain_layer, (rx, ry), (rx + dx_s, ry + dy_s), col_r, 1, cv2.LINE_AA)
                frame_f += cv2.GaussianBlur(rain_layer, (3, 3), 0.7) * 0.88

            # 7) Authentic SleepTube Circle Cycle (Twin Arcs -> INHALE -> HOLD -> EXHALE -> Twin Arcs)
            if halo_style != "none":
                _draw_sleeptube_ring_frame(frame_f, u, accent_bgr, halo_style, font_cue)

            frame_f += grain_pool[i % len(grain_pool)]
            out_u8 = np.clip(frame_f, 0, 255).astype(np.uint8)
            proc.stdin.write(out_u8.tobytes())

        proc.stdin.close()
        stderr_txt = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed writing VFX loop (rc={rc}): {stderr_txt[-400:]}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    print(f"[vfx] Saved SleepTube-grade animated clip -> {out_mp4}", flush=True)
    out_mp4.with_suffix(".vfx.json").write_text(
        json.dumps({"halo_style": halo_style, "layers": [k for k, v in fx.items() if v], "duration_sec": duration_sec, "fps": fps}),
        encoding="utf-8",
    )
    return out_mp4
