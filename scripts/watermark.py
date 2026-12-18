"""Remove the VISIBLE Gemini / Google Flow sparkle watermark from our own generated images + videos.

Python port of the exact "reverse alpha blending" method of gemini-watermark-remover
(github.com/ishara-madu/gemini-watermark-remover, MIT, (c) 2026 Ishara Madushanka; licence and
the two sparkle alpha templates are in third_party/gemini_wm/). Runs fully local: no browser,
no network, none of that site's ad scripts.

  original = (watermarked - alpha * 255) / (1 - alpha)        alpha = max(R,G,B)/255 of the template

The overlay is only removed when it is actually detected (normalised cross-correlation of the
template with the image, luminance + edges). Threshold 0.35 is stricter than the site's 0.10:
a false "removal" would darken a sparkle shape into a clean picture.
NOT touched: SynthID (Google's invisible watermark) - the media stays identifiable as AI-made.

  python watermark.py <image.png | video.mp4>
"""
import math
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image

def ffmpeg() -> str:
    return "ffmpeg"

TEMPLATES = Path(__file__).resolve().parent.parent / "third_party" / "gemini_wm"
NATIVE = (48, 96)  # Google renders the sparkle at exactly these sizes; resampling blurs its edges
ALPHA_THRESHOLD, MAX_ALPHA, LOGO_VALUE = 0.002, 0.99, 255
MATCH = 0.35
POLISH_FROM, POLISH_GAIN = 0.12, 0.06  # see detect()


@lru_cache(maxsize=64)
def template(size: int) -> tuple[list[float], list[float]]:
    """(alphas, gradient magnitude) of the sparkle scaled to size x size."""
    src = 48 if size <= 48 else 96  # native file when exact, else downscale from the nearest larger
    t = Image.open(TEMPLATES / f"sparkle_{src}.png").convert("RGB")
    if size != src:
        t = t.resize((size, size), Image.BICUBIC)
    a = [max(p) / 255.0 for p in t.get_flattened_data()]
    g = [0.0] * (size * size)
    for r in range(1, size - 1):
        for c in range(1, size - 1):
            i = r * size + c
            gx, gy = a[i + 1] - a[i - 1], a[i + size] - a[i - size]
            g[i] = math.hypot(gx, gy)
    return a, g


def score(lum: Image.Image, x: int, y: int, size: int, residual: bool = False) -> float:
    """Port of evaluateCandidateMatch: fused luminance + gradient NCC of the box vs the template.
    residual=True scores what is LEFT after removal: a dark leftover sparkle counts as much as
    a bright one (the site's score ignores dark shapes on dark images)."""
    w, h = lum.size
    if x < 0 or y < 0 or x + size > w or y + size > h or size <= 0:
        return -1.0
    alphas, grads = template(size)
    x0, y0 = max(0, x - 1), max(0, y - 1)
    pw = min(w, x + size + 1) - x0
    px = list(lum.crop((x0, y0, x0 + pw, min(h, y + size + 1))).get_flattened_data())
    at = lambda r, c: px[(y + r - y0) * pw + (x + c - x0)]
    step = 2 if size > 80 else 1
    n = sL = sA = sL2 = sA2 = sLA = sI = sI2 = sIA = 0.0
    ng = sG = sGA = sG2 = sGA2 = sGGA = 0.0
    for r in range(0, size, step):
        for c in range(0, size, step):
            L, A = float(at(r, c)), alphas[r * size + c]
            I = 255.0 - L
            n += 1; sL += L; sA += A; sL2 += L * L; sA2 += A * A; sLA += L * A
            sI += I; sI2 += I * I; sIA += I * A
            if 0 < r < size - 1 and 0 < c < size - 1 and 0 < y + r < h - 1 and 0 < x + c < w - 1:
                G = math.hypot(at(r, c + 1) - at(r, c - 1), at(r + 1, c) - at(r - 1, c))
                GA = grads[r * size + c]
                ng += 1; sG += G; sGA += GA; sG2 += G * G; sGA2 += GA * GA; sGGA += G * GA
    mL, mA = sL / n, sA / n
    vL, vA = max(0, sL2 / n - mL * mL), max(0, sA2 / n - mA * mA)
    if vA <= 0.0001:
        return 0.0
    if residual:
        white = abs(sLA / n - mL * mA) / math.sqrt(max(vL, 1e-6) * vA)
        ngr = 0.0
        if ng > 10:
            mG, mGA = sG / ng, sGA / ng
            vG, vGA = max(0, sG2 / ng - mG * mG), max(0, sGA2 / ng - mGA * mGA)
            if vG > 1e-6 and vGA > 0.0001:
                ngr = max(0.0, (sGGA / ng - mG * mGA) / math.sqrt(vG * vGA))
        return 0.5 * white + 0.5 * ngr
    white = (sLA / n - mL * mA) / math.sqrt(vL * vA) if vL > 0.5 else 0.0
    mI = sI / n
    vI = max(0, sI2 / n - mI * mI)
    dark = (sIA / n - mI * mA) / math.sqrt(vI * vA) if vI > 0.5 and mL > 160 else 0.0
    nl = max(white, dark)
    ngr = 0.0
    if ng > 10:
        mG, mGA = sG / ng, sGA / ng
        vG, vGA = max(0, sG2 / ng - mG * mG), max(0, sGA2 / ng - mGA * mGA)
        if vG > 0.5 and vGA > 0.0001:
            ngr = max(0.0, (sGGA / ng - mG * mGA) / math.sqrt(vG * vGA))
    fused = nl * 0.65 + ngr * 0.35
    if vL < 20:
        fused = max(fused, nl * 0.40 + ngr * 0.60)
    return max(0.0, fused)


def _layouts(w: int, h: int, video: bool) -> list[tuple]:
    """(base size, position fn, gain, prior) - the site's layout families."""
    m = min(w, h)
    if video:
        vs, vm = max(24, min(round(m / 15), m)), round(m / 10)
        bx, by = max(0, w - vm - vs), max(0, h - vm - vs)
        off = round(-24 * (m / 720))
        sp = max(24, round(96 * (m / 1536)))
        spm = max(16, round(192 * (m / 1536)))
        return [(vs, lambda s: (max(0, min(w - s, bx + off)), max(0, min(h - s, by + off))), 0.6, 1.06),
                (vs, lambda s: (max(0, min(w - s, bx)), max(0, min(h - s, by))), 0.6, 1.02),
                (sp, lambda s: (max(0, w - spm - s), max(0, h - spm - s)), 0.6, 1.01)]
    ratio = m / 1536
    base = max(16, round(96 * ratio))
    m1, m2 = max(8, round(192 * ratio)), max(8, round(64 * ratio))
    m3 = 192 if m >= 1400 else round(128 * max(0.5, m / 1024))
    m4 = 64 if m >= 1024 else 32
    return [(base, lambda s: (max(0, w - m1 - s), max(0, h - m1 - s)), 0.6, 1.08),
            (base, lambda s: (max(0, w - m2 - s), max(0, h - m2 - s)), 1.0, 1.04),
            (96, lambda s: (max(0, w - m3 - s), max(0, h - m3 - s)), 0.6, 1.02),
            (96, lambda s: (max(0, w - m4 - s), max(0, h - m4 - s)), 1.0, 1.01)]


def detect(img: Image.Image, video: bool = False) -> dict | None:
    """Best watermark box {x, y, size, gain, score}, or None if no confident match."""
    lum = img.convert("L")
    w, h = lum.size
    scales = [0.65, 0.85, 1.0, 1.2, 1.45] if video else [0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.7]
    best = None
    for base, pos, gain, prior in _layouts(w, h, video):
        for k in scales:
            s = max(16, min(round(base * k), min(w, h) - 8))
            x, y = pos(s)
            sc = score(lum, x, y, s) * prior
            if best is None or sc > best["score"]:
                best = {"x": x, "y": y, "size": s, "gain": gain, "prior": prior, "score": sc}
    if not best or best["score"] <= 0.05:
        return None
    sizes = {max(16, round(best["size"] * f)) for f in ((0.92, 1.0, 1.08) if video else (0.9, 0.95, 1.0, 1.05, 1.1))}
    ref = dict(best)
    for s in sizes:  # refine position +-16 px and scale
        s = min(s, min(w, h) - 8)
        for dy in range(-16, 17, 4):
            for dx in range(-16, 17, 4):
                x, y = max(0, min(w - s, best["x"] + dx)), max(0, min(h - s, best["y"] + dy))
                sc = score(lum, x, y, s) * best["prior"]
                if sc > ref["score"]:
                    ref.update(x=x, y=y, size=s, score=sc)
    if ref["score"] < MATCH:
        return None
    # Fine-tune only when the coarse box clearly leaves sparkle behind AND tuning clearly helps.
    # Measured: real Flow image 0.161 -> 0.043 (fixes a visible outline); exact synthetic
    # blends 0.03-0.14 with at most 0.035 "gain" from busy texture (tuning there made it worse).
    r0 = _residual(img, ref)
    tuned = polish(img, dict(ref))
    if r0 >= POLISH_FROM and r0 - tuned["residual"] >= POLISH_GAIN:
        return dict(tuned, touch=True)
    return dict(ref, residual=r0, touch=False)


def _residual(img: Image.Image, box: dict) -> float:
    """How much sparkle is LEFT after unblending with this box (lower = cleaner)."""
    pad = 4
    x0, y0 = max(0, box["x"] - pad), max(0, box["y"] - pad)
    x1, y1 = min(img.width, box["x"] + box["size"] + pad), min(img.height, box["y"] + box["size"] + pad)
    crop = img.crop((x0, y0, x1, y1))
    buf = bytearray(crop.tobytes())
    local = dict(box, x=box["x"] - x0, y=box["y"] - y0)
    unblend_rows(buf, crop.width * 3, local, _alpha_box(local))
    lum = Image.frombytes("RGB", crop.size, bytes(buf)).convert("L")
    return score(lum, local["x"], local["y"], box["size"], residual=True)


def polish(img: Image.Image, box: dict) -> dict:
    """Fine-tune position (1 px), size and strength so the cleaned area shows the least sparkle.
    The coarse search moves in 4 px steps and rescales the template; on real Flow output that
    left a bright edge on one side and a dark one on the other. Native template sizes near the
    detected size are tried too, keeping the same centre."""
    cx, cy = box["x"] + box["size"] / 2, box["y"] + box["size"] / 2
    sizes = {box["size"] + d for d in (-2, -1, 0, 1, 2)}
    sizes |= {n for n in NATIVE if 0.75 <= n / box["size"] <= 1.33}
    best, best_r = dict(box), _residual(img, box)
    for s in sorted(sizes):
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                cand = dict(box, x=round(cx - s / 2) + dx, y=round(cy - s / 2) + dy, size=s)
                if cand["x"] < 0 or cand["y"] < 0 or cand["x"] + s > img.width or cand["y"] + s > img.height:
                    continue
                r = _residual(img, cand)
                if r < best_r:
                    best, best_r = cand, r
    for g in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2):
        cand = dict(best, gain=g)
        r = _residual(img, cand)
        if r < best_r:
            best, best_r = cand, r
    best["residual"] = best_r
    return best


def _alpha_box(box: dict) -> list[float]:
    alphas, _ = template(box["size"])
    out = []
    for a in alphas:
        a *= box["gain"]
        out.append(0.0 if a < ALPHA_THRESHOLD else min(a, MAX_ALPHA))
    return out


def unblend_rows(buf: bytearray, stride: int, box: dict, alphas: list[float]) -> None:
    """In-place reverse alpha blend of an RGB24 buffer (stride = bytes per row)."""
    s = box["size"]
    for r in range(s):
        row = (box["y"] + r) * stride + box["x"] * 3
        for c in range(s):
            a = alphas[r * s + c]
            if a:
                i = row + c * 3
                k = 1.0 / (1.0 - a)
                d = a * LOGO_VALUE
                buf[i] = max(0, min(255, round((buf[i] - d) * k)))
                buf[i + 1] = max(0, min(255, round((buf[i + 1] - d) * k)))
                buf[i + 2] = max(0, min(255, round((buf[i + 2] - d) * k)))


@lru_cache(maxsize=64)
def _edge_weights(size: int) -> list[float]:
    """0..1 weight along the sparkle outline (where hairline leftovers show), 0 elsewhere."""
    _, grads = template(size)
    gmax = max(grads) or 1.0
    return [min(1.0, 2.5 * g / gmax) * 0.85 for g in grads]


def touch_up(img: Image.Image, box: dict) -> Image.Image:
    """Blend the outline band toward its 5x5 median: hides hairline residue from a template that
    is a pixel off in shape (seen on real Flow output), leaves flat/inner areas untouched."""
    from PIL import ImageFilter
    s, pad = box["size"], 3
    x0, y0 = max(0, box["x"] - pad), max(0, box["y"] - pad)
    region = img.crop((x0, y0, min(img.width, box["x"] + s + pad), min(img.height, box["y"] + s + pad)))
    med = region.filter(ImageFilter.MedianFilter(5))
    rp, mp = region.load(), med.load()
    for i, w in enumerate(_edge_weights(s)):
        if w > 0.02:
            c, r = i % s + box["x"] - x0, i // s + box["y"] - y0
            a, b = rp[c, r], mp[c, r]
            rp[c, r] = tuple(round(u * (1 - w) + v * w) for u, v in zip(a, b))
    img.paste(region, (x0, y0))
    return img


def clean_image(path: Path) -> bool:
    img = Image.open(path).convert("RGB")
    box = detect(img)
    if not box:
        print(f"[wm] {path.name}: no visible watermark found - unchanged")
        return False
    buf = bytearray(img.tobytes())
    unblend_rows(buf, img.width * 3, box, _alpha_box(box))
    out = Image.frombytes("RGB", img.size, bytes(buf))
    (touch_up(out, box) if box["touch"] else out).save(path)
    print(f"[wm] {path.name}: removed sparkle at {box['x']},{box['y']} {box['size']}px (match {box['score']:.2f})")
    return True


def clean_video(path: Path) -> bool:
    """Detect on the middle frame (the overlay is static), unblend every frame, re-encode H.264."""
    ff = ffmpeg()
    info = subprocess.run([ff, "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                          encoding="utf-8", errors="ignore").stderr
    w, h = map(int, re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", info).groups())
    fps = re.search(r"(\d+(?:\.\d+)?) fps", info).group(1)
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    mid = (int(dur[1]) * 3600 + int(dur[2]) * 60 + float(dur[3])) / 2 if dur else 1.0
    frame = subprocess.run([ff, "-v", "error", "-ss", f"{mid:.2f}", "-i", str(path), "-frames:v", "1",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    box = detect(Image.frombytes("RGB", (w, h), frame[: w * h * 3]), video=True)
    if not box:
        print(f"[wm] {path.name}: no visible watermark found - unchanged")
        return False
    alphas, size = _alpha_box(box), w * h * 3
    out = path.with_name(path.stem + "_clean.mp4")
    dec = subprocess.Popen([ff, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           stdout=subprocess.PIPE)
    enc = subprocess.Popen([ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                            "-r", fps, "-i", "-", "-i", str(path), "-map", "0:v", "-map", "1:a?", "-c:a", "copy",
                            "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p", str(out)],
                           stdin=subprocess.PIPE)
    frames = 0
    while True:
        chunk = dec.stdout.read(size)
        if len(chunk) < size:
            break
        buf = bytearray(chunk)
        unblend_rows(buf, w * 3, box, alphas)
        enc.stdin.write(touch_up(Image.frombytes("RGB", (w, h), bytes(buf)), box).tobytes()
                        if box["touch"] else buf)
        frames += 1
    enc.stdin.close()
    dec.wait()
    if enc.wait() or not frames:
        raise RuntimeError(f"video re-encode failed for {path.name}")
    out.replace(path)
    print(f"[wm] {path.name}: removed sparkle at {box['x']},{box['y']} {box['size']}px "
          f"(match {box['score']:.2f}) on {frames} frames")
    return True


if __name__ == "__main__":
    p = Path(sys.argv[1])
    (clean_video if p.suffix.lower() in (".mp4", ".mov", ".webm") else clean_image)(p)
