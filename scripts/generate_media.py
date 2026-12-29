"""100% Cloud $0 SleepTube-style media generator supporting 3 modes:

1. stock     : Pexels 1080p/4K real nature/cosmic video + Freesound studio audio + binaural beats (No card)
2. ai_motion : Crisp 1080p AI image + smooth ffmpeg motion (zero flicker) + musical pad/HF audio + binaural (No card)
3. modal     : Modal ($30/mo free GPU) full-precision Wan 2.1 + Stable Audio Open 1.0 + binaural (Card verify)
"""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path

import numpy as np
import requests
from gradio_client import Client
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from scipy.io import wavfile


def get_hf_client(space_id: str) -> Client:
    """Create a Gradio Client using HF_TOKEN if available."""
    token = os.environ.get("HF_TOKEN") or None
    return Client(space_id, token=token) if token else Client(space_id)


def parse_binaural_hz(text: str) -> tuple[float, float]:
    """Return (carrier_hz, beat_hz) parsed from title or frequency spec."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*hz", text, flags=re.IGNORECASE)
    beat = float(m.group(1)) if m else 3.2
    if beat >= 100.0:
        return beat, 3.2
    if beat <= 4.5:
        return 100.0, beat
    if beat <= 14.0:
        return 140.0, beat
    return 160.0, min(beat, 40.0)


def center_crop_16_9(img: Image.Image, target_w: int = 2048, target_h: int = 1152) -> Image.Image:
    """Crop/fit cleanly to 16:9 at native 2K (or target dimensions) and apply subtle crispness polish."""
    img = img.convert("RGB")
    target_ratio = 16 / 9
    w, h = img.size
    if abs((w / max(1, h)) - target_ratio) > 0.02:
        if w / max(1, h) < target_ratio:
            new_h = int(w / target_ratio)
            top = (h - new_h) // 2
            img = img.crop((0, top, w, top + new_h))
        else:
            new_w = int(h * target_ratio)
            left = (w - new_w) // 2
            img = img.crop((left, 0, left + new_w, h))
    out_w = max(target_w, img.width if img.width >= 1920 else target_w)
    out_w = min(2560, out_w)
    out_h = round(out_w * 9 / 16)
    if (img.width, img.height) != (out_w, out_h):
        img = img.resize((out_w, out_h), Image.Resampling.LANCZOS)
    return ImageEnhance.Sharpness(img).enhance(1.10)


def _extract_gradio_image(result) -> str | None:
    """Unwrap nested Gradio gallery/list/dict output into a local file path."""
    cur = result[0] if isinstance(result, (list, tuple)) and result else result
    if isinstance(cur, list) and cur:
        cur = cur[0]
    if isinstance(cur, dict):
        if isinstance(cur.get("image"), dict):
            cur = cur["image"]
        elif isinstance(cur.get("image"), str):
            return cur["image"]
        return cur.get("path") or cur.get("url")
    return str(cur) if cur else None


def _try_zimage_turbo(prompt: str, out_path: Path) -> bool:
    """Generate native 2048x1152 (or 1536x864) 16:9 art via Tongyi-MAI/Z-Image-Turbo Space."""
    for res_preset in ("2048x1152 ( 16:9 )", "1536x864 ( 16:9 )"):
        try:
            print(f"[image] Trying Tongyi-MAI/Z-Image-Turbo ({res_preset})...")
            client = get_hf_client("Tongyi-MAI/Z-Image-Turbo")
            result = client.predict(
                prompt,
                res_preset,
                random.randint(1, 2_147_483_647),
                8,
                3.0,
                True,
                [],
                api_name="/generate",
            )
            img_path = _extract_gradio_image(result)
            if img_path and os.path.exists(str(img_path)):
                center_crop_16_9(Image.open(str(img_path)), 2048, 1152).save(out_path)
                print(f"[image] Saved via Z-Image-Turbo ({res_preset})")
                return True
        except Exception as exc:
            print(f"[image] Z-Image-Turbo ({res_preset}) skipped ({exc})")
            if "ZeroGPU" in str(exc) or "quota" in str(exc).lower():
                break
    return False


def _try_cloudflare_flux2(prompt: str, out_path: Path) -> bool:
    """Generate native 16:9 HD/2K image via Cloudflare Workers AI FLUX.2 models."""
    cf_account = (os.environ.get("CF_ACCOUNT_ID") or "").strip()
    cf_token = (os.environ.get("CF_API_TOKEN") or "").strip()
    if not (cf_account and cf_token):
        return False

    import base64
    from io import BytesIO

    candidates = [
        ("@cf/black-forest-labs/flux-2-dev", {"prompt": (None, prompt), "width": (None, "1536"), "height": (None, "864"), "steps": (None, "18")}, True),
        ("@cf/black-forest-labs/flux-2-klein-9b", {"prompt": (None, prompt), "width": (None, "1920"), "height": (None, "1088")}, True),
        ("@cf/black-forest-labs/flux-2-klein-4b", {"prompt": (None, prompt), "width": (None, "1536"), "height": (None, "864")}, True),
    ]
    headers = {"Authorization": f"Bearer {cf_token}"}
    for model, form_payload, is_multipart in candidates:
        try:
            print(f"[image] Trying Cloudflare Workers AI ({model})...")
            url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account}/ai/run/{model}"
            resp = (
                requests.post(url, headers=headers, files=form_payload, timeout=150)
                if is_multipart
                else requests.post(url, headers=headers, json=form_payload, timeout=120)
            )
            resp.raise_for_status()
            b64 = (resp.json().get("result") or {}).get("image")
            if b64:
                img = Image.open(BytesIO(base64.b64decode(b64)))
                center_crop_16_9(img, 2048, 1152).save(out_path)
                print(f"[image] Saved via Cloudflare ({model})")
                return True
        except Exception as exc:
            print(f"[image] Cloudflare {model.split('/')[-1]} skipped ({exc})")
    return False


def _try_qwen_image(prompt: str, out_path: Path) -> bool:
    """Generate native 1664x928 (16:9) art via Qwen/Qwen-Image-2512 Space."""
    try:
        print("[image] Trying Qwen/Qwen-Image-2512 (16:9)...")
        client = get_hf_client("Qwen/Qwen-Image-2512")
        result = client.predict(
            prompt,
            random.randint(1, 2_147_483_647),
            True,
            "16:9",
            4.0,
            28,
            True,
            api_name="/infer",
        )
        img_path = _extract_gradio_image(result)
        if img_path and os.path.exists(str(img_path)):
            center_crop_16_9(Image.open(str(img_path)), 2048, 1152).save(out_path)
            print("[image] Saved via Qwen/Qwen-Image-2512 (16:9)")
            return True
    except Exception as exc:
        print(f"[image] Qwen-Image-2512 skipped ({exc})")
    return False


def _try_nvidia_flux(prompt: str, out_path: Path) -> bool:
    """Generate 1344x768 (16:9) image via NVIDIA NIM FLUX.1-dev if NVIDIA_API_KEY is set."""
    nv_key = (os.environ.get("NVIDIA_API_KEY") or "").strip()
    if not nv_key:
        return False
    import base64
    from io import BytesIO
    try:
        print("[image] Trying NVIDIA NIM (black-forest-labs/flux.1-dev 1344x768)...")
        resp = requests.post(
            "https://integrate.api.nvidia.com/v1/genai/black-forest-labs/flux.1-dev",
            headers={"Authorization": f"Bearer {nv_key}", "Accept": "application/json", "Content-Type": "application/json"},
            json={"prompt": prompt, "mode": "base", "cfg_scale": 5, "width": 1344, "height": 768, "seed": 0, "steps": 28},
            timeout=120,
        )
        resp.raise_for_status()
        arts = resp.json().get("artifacts") or []
        b64 = arts[0].get("base64") if arts and isinstance(arts[0], dict) else None
        if b64:
            img = Image.open(BytesIO(base64.b64decode(b64)))
            center_crop_16_9(img, 2048, 1152).save(out_path)
            print("[image] Saved via NVIDIA NIM (flux.1-dev)")
            return True
    except Exception as exc:
        print(f"[image] NVIDIA NIM skipped ({exc})")
    return False


def generate_image(prompt: str, out_path: Path) -> None:
    """Generate a crisp 16:9 2K/HD watermark-free image (Z-Image-Turbo 2K -> Cloudflare FLUX.2 -> Qwen-Image -> NIM -> SDXL -> Pollinations)."""
    full_prompt = f"{prompt}, wide 16:9 landscape, ultra sharp cinematic lighting, rich atmospheric depth, crisp textures, peaceful"

    for fn in (_try_zimage_turbo, _try_cloudflare_flux2, _try_qwen_image, _try_nvidia_flux):
        if fn(full_prompt, out_path):
            return

    try:
        print("[image] Trying fallback AP123/SDXL-Lightning (8-Step)...")
        client = get_hf_client("AP123/SDXL-Lightning")
        result = client.predict(full_prompt, "8-Step", api_name="/generate_image")
        img_path = _extract_gradio_image(result)
        if img_path and os.path.exists(str(img_path)):
            center_crop_16_9(Image.open(str(img_path)), 2048, 1152).save(out_path)
            print("[image] Saved via AP123/SDXL-Lightning")
            return
    except Exception as exc:
        print(f"[image] SDXL-Lightning skipped ({exc}), using Pollinations...")

    encoded = urllib.parse.quote(f"{prompt}, cinematic landscape, crisp textures, peaceful, 16:9 widescreen")
    resp = requests.get(
        f"https://image.pollinations.ai/prompt/{encoded}?width=1536&height=864&nologo=true",
        timeout=90,
    )
    resp.raise_for_status()
    tmp = out_path.with_suffix(".tmp.jpg")
    tmp.write_bytes(resp.content)
    raw = Image.open(tmp).convert("RGB")
    center_crop_16_9(raw, 2048, 1152).save(out_path)
    tmp.unlink(missing_ok=True)
    print("[image] Saved via Pollinations")


def make_white_logo(logo_black_path: Path, target_width: int = 215, dark: bool = False) -> Image.Image | None:
    """Trim transparent padding and return pure white (or original dark) logo."""
    if not logo_black_path.exists():
        return None
    logo = Image.open(logo_black_path).convert("RGBA")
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


def is_region_bright(img: Image.Image, box: tuple[int, int, int, int], threshold: float = 145.0) -> bool:
    """Return True if the given (x0, y0, x1, y1) region is bright/white so a dark logo reads better."""
    crop = img.crop(box).convert("L")
    pixels = list(crop.getdata())
    return (sum(pixels) / max(1, len(pixels))) > threshold


def parse_hex_color(color_hex: str, default: tuple[int, int, int] = (217, 107, 255)) -> tuple[int, int, int]:
    """Parse #RRGGBB hex string into (R, G, B) tuple."""
    h = (color_hex or "").strip().lstrip("#")
    if len(h) == 6:
        try:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        except ValueError:
            pass
    return default


def draw_glowing_halo(img: Image.Image, color_hex: str, style: str) -> Image.Image:
    """Composite a rich multi-pass SleepTube-style neon halo ring behind thumbnail text."""
    if style == "none":
        return img
    r, g, b = parse_hex_color(color_hex)
    w, h = img.size
    cx, cy = w // 2, h // 2
    rad = int(h * 0.34)

    flare = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    df = ImageDraw.Draw(flare)
    fr = int(rad * 0.72)
    df.ellipse((cx - fr, cy - fr, cx + fr, cy + fr), fill=(r, g, b, 50))
    flare = flare.filter(ImageFilter.GaussianBlur(radius=65))

    aura = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    da = ImageDraw.Draw(aura)
    da.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(r, g, b, 175), width=28)
    if style == "double_halo":
        rad2 = int(rad * 0.78)
        da.ellipse((cx - rad2, cy - rad2, cx + rad2, cy + rad2), outline=(r, g, b, 110), width=16)
    aura = aura.filter(ImageFilter.GaussianBlur(radius=32))

    bloom = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    db = ImageDraw.Draw(bloom)
    db.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(r, g, b, 235), width=14)
    if style == "double_halo":
        rad2 = int(rad * 0.78)
        db.ellipse((cx - rad2, cy - rad2, cx + rad2, cy + rad2), outline=(r, g, b, 165), width=8)
    bloom = bloom.filter(ImageFilter.GaussianBlur(radius=11))

    core = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dc = ImageDraw.Draw(core)
    cr = int(r + (255 - r) * 0.35)
    cg = int(g + (255 - g) * 0.35)
    cb = int(b + (255 - b) * 0.35)
    dc.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(cr, cg, cb, 175), width=6)
    if style == "double_halo":
        rad2 = int(rad * 0.78)
        dc.ellipse((cx - rad2, cy - rad2, cx + rad2, cy + rad2), outline=(cr, cg, cb, 120), width=4)
    core = core.filter(ImageFilter.GaussianBlur(radius=4.5))

    img = Image.alpha_composite(img, flare)
    img = Image.alpha_composite(img, aura)
    img = Image.alpha_composite(img, bloom)
    return Image.alpha_composite(img, core)


def create_thumbnail(
    base_image: Path,
    thumb_text: str,
    subtitle_text: str,
    logo_path: Path,
    out_path: Path,
    halo_style: str = "single_pulse",
    halo_color: str = "#D96BFF",
) -> None:
    """Create a 1280x720 YouTube thumbnail matching the Filmstock HD centered serif style."""
    img = Image.open(base_image).convert("RGBA").resize((1280, 720), Image.Resampling.LANCZOS)
    img = draw_glowing_halo(img, halo_color, halo_style)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    band_top, band_bottom, fade = 220, 500, 55
    for y in range(band_top, band_bottom):
        if y < band_top + fade:
            alpha = int(125 * ((y - band_top) / fade))
        elif y > band_bottom - fade:
            alpha = int(125 * ((band_bottom - y) / fade))
        else:
            alpha = 125
        draw.line([(0, y), (1280, y)], fill=(0, 0, 0, alpha))

    img = Image.alpha_composite(img, overlay)
    use_dark = is_region_bright(img, (1280 - 250, 15, 1265, 115))
    corner_logo = make_white_logo(logo_path, target_width=215, dark=use_dark)
    if corner_logo:
        img.alpha_composite(corner_logo, dest=(1280 - corner_logo.width - 28, 22))

    img = img.convert("RGB")
    draw = ImageDraw.Draw(img)

    title_font = sub_font = None
    for candidate in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "C:/Windows/Fonts/georgia.ttf",
        "C:/Windows/Fonts/times.ttf",
    ]:
        if os.path.exists(candidate):
            title_font = ImageFont.truetype(candidate, 86)
            sub_font = ImageFont.truetype(candidate, 36)
            break
    if title_font is None:
        title_font = sub_font = ImageFont.load_default()

    main_txt = thumb_text.strip()[:34]
    sub_txt = subtitle_text.strip()[:46]

    tb = draw.textbbox((0, 0), main_txt, font=title_font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx, ty = (1280 - tw) // 2, 325 - th // 2

    draw.text((tx + 2, ty + 3), main_txt, font=title_font, fill=(0, 0, 0))
    draw.text((tx, ty), main_txt, font=title_font, fill=(255, 255, 255))

    if sub_txt:
        sb = draw.textbbox((0, 0), sub_txt, font=sub_font)
        sw = sb[2] - sb[0]
        sx, sy = (1280 - sw) // 2, ty + th + 28
        draw.text((sx + 2, sy + 2), sub_txt, font=sub_font, fill=(0, 0, 0))
        draw.text((sx, sy), sub_txt, font=sub_font, fill=(240, 240, 240))

    img.save(out_path, quality=94)
    print(f"[thumb] Saved: {out_path}")


def fetch_pexels_video(query: str, out_path: Path, base_image_out: Path) -> bool:
    """Option 1: Fetch a real 1080p/4K landscape nature/cosmic video from Pexels API."""
    api_key = os.environ.get("PEXELS_API_KEY")
    if not api_key:
        print("[stock] PEXELS_API_KEY not set.")
        return False
    try:
        resp = requests.get(
            "https://api.pexels.com/videos/search",
            headers={"Authorization": api_key},
            params={"query": query, "orientation": "landscape", "per_page": 5},
            timeout=30,
        )
        resp.raise_for_status()
        videos = resp.json().get("videos", [])
        for v in videos:
            files = sorted(
                [f for f in v.get("video_files", []) if (f.get("width") or 0) >= 1280],
                key=lambda x: x.get("width", 0),
                reverse=True,
            )
            if files:
                raw_mp4 = out_path.with_suffix(".raw.mp4")
                raw_mp4.write_bytes(requests.get(files[0]["link"], timeout=90).content)
                # Extract crisp frame for thumbnail + make seamless 10s 1080p30 ping-pong loop
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(raw_mp4), "-vframes", "1", str(base_image_out)],
                    check=True,
                )
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-i", str(raw_mp4),
                        "-filter_complex",
                        "[0:v]trim=0:5,setpts=PTS-STARTPTS,scale=1920:1080:force_original_aspect_ratio=increase,"
                        "crop=1920:1080,fps=30,split[fwd][rev];[rev]reverse[r];"
                        "[fwd][r]concat=n=2:v=1:a=0,format=yuv420p[v]",
                        "-map", "[v]", "-t", "10", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-an",
                        str(out_path),
                    ],
                    check=True,
                )
                raw_mp4.unlink(missing_ok=True)
                print("[stock] Saved real 1080p Pexels loop")
                return True
    except Exception as exc:
        print(f"[stock] Pexels failed ({exc})")
    return False


def generate_clean_motion_clip(base_image: Path, out_path: Path, logo_path: Path) -> None:
    """Zero-shake, seamless-loop 2K (2560x1440) 10s gentle breathing-zoom clip from crisp AI image."""
    print("[video] Generating seamless 2K (2560x1440) gentle breathing-motion clip...")
    vf = (
        "scale=5120:2880:flags=lanczos:force_original_aspect_ratio=increase,"
        "crop=5120:2880,"
        "zoompan=z='1+0.032*(0.5-0.5*cos(2*PI*on/300))':"
        "x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        "d=300:s=2560x1440:fps=30,"
        "unsharp=5:5:0.35:5:5:0.0,format=yuv420p"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(base_image),
            "-vf", vf,
            "-t", "10", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-maxrate", "8000k", "-bufsize", "16000k", "-an", str(out_path),
        ],
        check=True,
    )
    print(f"[video] Saved seamless 2K clip: {out_path}")


def _parse_gflow_json(text: str) -> dict | None:
    """Extract JSON payload printed by gflow --json (tolerating log lines around it)."""
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _summarize_gflow_error(stdout: str, stderr: str) -> tuple[str, str]:
    """Return (error_class, readable_summary) from gflow CLI output."""
    combined = ((stderr or "") + "\n" + (stdout or "")).strip()
    payload = _parse_gflow_json(stderr or "") or _parse_gflow_json(stdout or "") or _parse_gflow_json(combined)
    if payload:
        err = payload.get("error") if isinstance(payload.get("error"), dict) else payload
        cls = str(err.get("class") or err.get("type") or err.get("code") or "")
        title = str(err.get("title") or err.get("message") or "")
        detail = str(err.get("detail") or "")
        action = str(err.get("next_action") or "")
        parts = [p for p in [cls, title, detail] if p]
        if action:
            parts.append(f"next_action={action}")
        if parts:
            return cls, " | ".join(parts)
    tail = combined[-400:].replace("\n", " ").strip()
    return "", tail


_WAF_TOKENS = ("WafRejectionError", "PUBLIC_ERROR_UNUSUAL_ACTIVITY", "account-safety")


def _gflow_has_display() -> bool:
    """Return True when a desktop/Xvfb display is available for headed Chrome."""
    return sys.platform != "linux" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _gflow_env() -> dict[str, str]:
    """Build gflow subprocess env favoring real headed Chrome + conservative pacing."""
    env = dict(os.environ)
    env["GFLOW_CLI_WIRE_READS"] = "1"
    env.setdefault("GFLOW_CLI_JITTER_RANGE", "10-30")
    if _gflow_has_display():
        env["GFLOW_CLI_BROWSER_VISIBILITY"] = "headed"
    return env


def _gflow_vis_args() -> list[str]:
    """Return explicit CLI visibility flags when a display is present."""
    return ["--browser-visibility", "headed"] if _gflow_has_display() else []


def _is_gflow_waf(returncode: int, stdout: str, stderr: str) -> bool:
    """Detect Flow WAF / unusual-activity refusals cleanly without hammering."""
    combined = (stdout or "") + "\n" + (stderr or "")
    return returncode == 10 or any(tok in combined for tok in _WAF_TOKENS)


def _mark_gflow_waf_hit() -> None:
    """Signal workflow lock client to escalate global cooldown to 45m on WAF refusal."""
    marker = Path("/tmp/gflow_waf_hit")
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("waf_403\n", encoding="utf-8")
    except Exception:
        pass


def _pick_existing_flow_project(gflow_bin: str, env: dict[str, str]) -> str:
    """Reuse an existing Flow project to avoid daily project-creation bot churn."""
    try:
        res = subprocess.run(
            [gflow_bin, "project", "list", "--limit", "5", "--json"],
            capture_output=True, text=True, timeout=20, env=env,
        )
        if res.returncode == 0 and res.stdout:
            payload = _parse_gflow_json(res.stdout) or {}
            for pr in payload.get("projects") or []:
                pid = str(pr.get("project_id") or "").strip()
                if pid:
                    return pid
    except Exception:
        pass
    return ""


def _check_gflow_credits(gflow_bin: str) -> int | None:
    """Query remaining Google Flow credits via gflow credits list --json (best-effort)."""
    env = _gflow_env()
    try:
        res = subprocess.run(
            [gflow_bin, "credits", "list", "--json"],
            capture_output=True, text=True, timeout=60, env=env,
        )
    except Exception:
        return None
    if res.returncode != 0:
        return None
    payload = _parse_gflow_json(res.stdout or "")
    if not payload:
        return None

    def _find_int(node: object) -> int | None:
        if isinstance(node, dict):
            for key in ("remaining", "credits_remaining", "available_credits", "balance", "credits"):
                val = node.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    return int(val)
            for v in node.values():
                found = _find_int(v)
                if found is not None:
                    return found
        elif isinstance(node, list):
            for item in node:
                found = _find_int(item)
                if found is not None:
                    return found
        return None

    return _find_int(payload)


def _crop_to_16_9(src: Path, dest: Path, min_width: int = 1920) -> None:
    """Center-crop image to 16:9 and save at native resolution >= min_width (up to 2560x1440)."""
    im = Image.open(src).convert("RGB")
    w, h = im.size
    target_ratio = 16 / 9
    if w / h < target_ratio:
        new_h = int(w / target_ratio)
        top = (h - new_h) // 2
        im = im.crop((0, top, w, top + new_h))
    else:
        new_w = int(h * target_ratio)
        left = (w - new_w) // 2
        im = im.crop((left, 0, left + new_w, h))
    out_w = 2560 if im.width >= 2400 else max(min_width, im.width)
    out_h = round(out_w * 9 / 16)
    im.resize((out_w, out_h), Image.Resampling.LANCZOS).save(dest)


def generate_via_gflow(
    image_prompt: str,
    motion_prompt: str,
    base_image: Path,
    out_video: Path,
    logo_path: Path,
    video_model: str = "omni-1.2-flash",
) -> bool:
    """Primary: Google Flow (0-credit nano2 + free 2K upscale; omni-1.2-flash/veo-lite if credits>=15 else seamless 2K loop)."""
    try:
        import watermark
    except ImportError:
        watermark = None

    gflow_bin = shutil.which("gflow")
    if not gflow_bin:
        print("[gflow] gflow CLI not found on PATH.")
        return False

    env = _gflow_env()
    vis_args = _gflow_vis_args()
    project_id = _pick_existing_flow_project(gflow_bin, env)
    if project_id:
        print(f"[gflow] Reusing existing Flow project {project_id}.")

    try:
        print(f"[gflow] Generating 16:9 image via nano2 (daily quota, 0 credits, vis={'headed' if vis_args else 'auto'})...")
        t2i_cmd = [
            gflow_bin, "image", "t2i", image_prompt,
            "--model", "nano2", "--aspect", "16:9", *vis_args,
            "--out-file", str(base_image), "--json",
        ]
        if project_id:
            t2i_cmd.extend(["--project", project_id])
        r_img = subprocess.run(t2i_cmd, capture_output=True, text=True, timeout=600, env=env)
        if r_img.returncode != 0 or not base_image.exists():
            err_cls, summary = _summarize_gflow_error(r_img.stdout, r_img.stderr)
            print(f"[gflow] Image failed (exit {r_img.returncode}, class={err_cls or 'unknown'}): {summary}")
            if _is_gflow_waf(r_img.returncode, r_img.stdout, r_img.stderr):
                _mark_gflow_waf_hit()
                print("[gflow] WAF refusal detected; stopping Flow calls and switching cleanly to fallback.")
            return False

        # Try credit-free Flow 2K image upscale when media_name is returned
        img_meta = _parse_gflow_json(r_img.stdout or "") or {}
        img_list = img_meta.get("images") or []
        media_name = img_list[0].get("media_name") if isinstance(img_list, list) and img_list and isinstance(img_list[0], dict) else None
        eff_pid = str(img_meta.get("project_id") or project_id or "").strip()
        if media_name:
            time.sleep(random.uniform(8.0, 14.0))
            with tempfile.TemporaryDirectory() as up_dir:
                up_cmd = [gflow_bin, "image", "upscale", str(media_name), "--scale", "2k", *vis_args, "--out", up_dir, "--json"]
                if eff_pid:
                    up_cmd.extend(["--project", eff_pid])
                r_up = subprocess.run(up_cmd, capture_output=True, text=True, timeout=300, env=env)
                if _is_gflow_waf(r_up.returncode, r_up.stdout, r_up.stderr):
                    _mark_gflow_waf_hit()
                    print("[gflow] WAF warning during 2K upscale; keeping 1K Flow image and stopping extra Flow requests.")
                elif r_up.returncode == 0:
                    up_files = sorted(
                        p for p in Path(up_dir).rglob("*")
                        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
                    )
                    if up_files:
                        shutil.copyfile(up_files[0], base_image)
                        print(f"[gflow] Upscaled Flow base image to 2K ({up_files[0].name}).")

        if watermark:
            watermark.clean_image(base_image)
        _crop_to_16_9(base_image, base_image, min_width=1920)

        if Path("/tmp/gflow_waf_hit").exists():
            generate_clean_motion_clip(base_image, out_video, logo_path)
            return True

        # Pre-check Flow video credits: omni/veo i2v requires credits (0-credit nano2 image stays preserved on fallback!)
        credits = _check_gflow_credits(gflow_bin)
        if credits is not None:
            print(f"[gflow] Flow credits available: {credits}")
            if credits < 15:
                print(
                    f"[gflow] Insufficient credits ({credits} < 15) for {video_model}; "
                    "keeping Flow 2K image and rendering seamless 2K motion loop instead of failing."
                )
                generate_clean_motion_clip(base_image, out_video, logo_path)
                return True

        time.sleep(random.uniform(8.0, 14.0))
        clip_dur = "8" if video_model == "veo-lite" else "10"
        print(f"[gflow] Generating {clip_dur}s seamless video via {video_model}...")
        # Pass a 1920x1080 input frame to i2v while keeping high-res base_image for thumbnail/fallback
        i2v_frame = base_image.with_suffix(".i2v.png")
        Image.open(base_image).convert("RGB").resize((1920, 1080), Image.Resampling.LANCZOS).save(i2v_frame)
        try:
            cmd = [
                gflow_bin, "video", "i2v",
                "--initial-frame", str(i2v_frame), "--end-frame", str(i2v_frame),
                motion_prompt, "--aspect", "16:9", "--model", video_model,
                "--duration", clip_dur, "--resolution", "720p", "--max-credits", "50",
                *vis_args, "--out-file", str(out_video), "--json",
            ]
            if eff_pid:
                cmd.extend(["--project", eff_pid])
            r_vid = subprocess.run(cmd, capture_output=True, text=True, timeout=1200, env=env)
            vid_out = (r_vid.stderr or "") + "\n" + (r_vid.stdout or "")
            if _is_gflow_waf(r_vid.returncode, r_vid.stdout, r_vid.stderr):
                _mark_gflow_waf_hit()
            elif r_vid.returncode in (11, 23, 28) and '"charged": "no"' in vid_out:
                print("[gflow] Retrying with start-frame only...")
                cmd_fb = [
                    gflow_bin, "video", "i2v",
                    "--initial-frame", str(i2v_frame),
                    motion_prompt, "--aspect", "16:9", "--model", video_model,
                    "--duration", clip_dur, "--resolution", "720p", "--max-credits", "50",
                    *vis_args, "--out-file", str(out_video), "--json",
                ]
                if eff_pid:
                    cmd_fb.extend(["--project", eff_pid])
                r_vid = subprocess.run(cmd_fb, capture_output=True, text=True, timeout=1200, env=env)
                vid_out = (r_vid.stderr or "") + "\n" + (r_vid.stdout or "")
                if _is_gflow_waf(r_vid.returncode, r_vid.stdout, r_vid.stderr):
                    _mark_gflow_waf_hit()
        finally:
            i2v_frame.unlink(missing_ok=True)

        if r_vid.returncode != 0 or not out_video.exists():
            err_cls, summary = _summarize_gflow_error(r_vid.stdout, r_vid.stderr)
            print(f"[gflow] Video failed (exit {r_vid.returncode}, class={err_cls or 'unknown'}): {summary}")
            # Exit 37 = InsufficientCreditsError (or free quota exhausted): never discard a good nano2 image!
            if r_vid.returncode == 37 or "credit" in err_cls.lower() or "credit" in summary.lower():
                print("[gflow] Flow credits exhausted; keeping nano2 Flow image and rendering seamless 2K motion clip.")
                generate_clean_motion_clip(base_image, out_video, logo_path)
                return True
            if Path("/tmp/gflow_waf_hit").exists():
                print("[gflow] Flow WAF hit on video; keeping nano2 Flow image and rendering seamless 2K motion clip.")
                generate_clean_motion_clip(base_image, out_video, logo_path)
                return True
            return False

        # Free 1080p video upscale using parsed JSON media_name + explicit --out dir so upscaled MP4 is actually kept!
        vid_meta = _parse_gflow_json(r_vid.stdout or "") or {}
        vid_list = vid_meta.get("videos") or []
        vid_media = vid_list[0].get("media_name") if isinstance(vid_list, list) and vid_list and isinstance(vid_list[0], dict) else None
        if not vid_media:
            m_uuid = re.search(r'"media_name"\s*:\s*"([0-9a-f-]{36})"', vid_out)
            vid_media = m_uuid.group(1) if m_uuid else None
        if vid_media:
            time.sleep(random.uniform(6.0, 10.0))
            with tempfile.TemporaryDirectory() as vup_dir:
                print(f"[gflow] Upscaling video {vid_media} to 1080p (free)...")
                vup_cmd = [gflow_bin, "video", "upscale", vid_media, "--scale", "1080p", *vis_args, "--out", vup_dir, "--json"]
                if eff_pid:
                    vup_cmd.extend(["--project", eff_pid])
                r_vup = subprocess.run(vup_cmd, capture_output=True, text=True, timeout=600, env=env)
                if _is_gflow_waf(r_vup.returncode, r_vup.stdout, r_vup.stderr):
                    _mark_gflow_waf_hit()
                elif r_vup.returncode == 0:
                    mp4s = sorted(Path(vup_dir).rglob("*.mp4"))
                    if mp4s:
                        shutil.copyfile(mp4s[0], out_video)
                        print(f"[gflow] Replaced 720p clip with 1080p Flow upscale ({mp4s[0].name}).")

        if watermark:
            watermark.clean_video(out_video)

        # Encode clean 2K (2560x1440) 10s loop (logo & transparent intro/outro cards applied in assemble_video.py)
        norm = out_video.with_suffix(".norm.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(out_video),
             "-vf", "scale=2560:1440:flags=lanczos:force_original_aspect_ratio=increase,crop=2560:1440,unsharp=5:5:0.35:5:5:0.0,fps=30,format=yuv420p",
             "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-maxrate", "8000k", "-bufsize", "16000k",
             "-an", str(norm)],
            check=True,
        )
        norm.replace(out_video)
        print(f"[gflow] Saved clean 2K (2560x1440) Flow video: {out_video}")
        return True
    except Exception as exc:
        print(f"[gflow] Error: {exc}")
        return False


def fetch_freesound_audio(query: str, out_wav: Path) -> bool:
    """Option 1: Fetch real studio ambient/nature audio from Freesound.org API."""
    api_key = os.environ.get("FREESOUND_API_KEY")
    if not api_key:
        return False
    try:
        resp = requests.get(
            "https://freesound.org/apiv2/search/text/",
            params={
                "query": query,
                "filter": "duration:[30 TO 300]",
                "fields": "id,name,previews",
                "token": api_key,
            },
            timeout=30,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        if results:
            mp3_url = results[0]["previews"]["preview-hq-mp3"]
            tmp_mp3 = out_wav.with_suffix(".mp3")
            tmp_mp3.write_bytes(requests.get(mp3_url, timeout=60).content)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(tmp_mp3),
                    "-filter_complex",
                    "[0:a]aresample=44100,aformat=channel_layouts=stereo,"
                    "afade=t=in:st=0:d=2,afade=t=out:st=58:d=2,atrim=0:60[a]",
                    "-map", "[a]", str(out_wav),
                ],
                check=True,
            )
            tmp_mp3.unlink(missing_ok=True)
            print(f"[audio-stock] Fetched Freesound track: {results[0]['name']}")
            return True
    except Exception as exc:
        print(f"[audio-stock] Freesound failed ({exc})")
    return False


def try_stable_audio(prompt: str, out_wav: Path, duration: int = 45) -> bool:
    """Try Stable Audio Open ZeroGPU Space (works best with HF_TOKEN)."""
    try:
        client = get_hf_client("artificialguybr/Stable-Audio-Open-Zero")
        result = client.predict(prompt=prompt, seconds_total=duration, steps=100, cfg_scale=7, api_name="/predict")
        audio_path = result[0] if isinstance(result, (list, tuple)) else result
        if isinstance(audio_path, dict) and "path" in audio_path:
            audio_path = audio_path["path"]
        if audio_path and os.path.exists(str(audio_path)):
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(audio_path),
                    "-filter_complex",
                    "[0:a]aresample=44100,aformat=channel_layouts=stereo,aloop=loop=1:size=44100*45,"
                    "afade=t=in:st=0:d=2,afade=t=out:st=58:d=2,atrim=0:60[a]",
                    "-map", "[a]", str(out_wav),
                ],
                check=True,
            )
            return True
    except Exception as exc:
        print(f"[audio-ai] Stable Audio skipped ({exc})")
    return False


# Infinite Logical Music Theory Engine: 12 keys x 5 logical mood families x multiple progressions & timbres
MOOD_FAMILIES = {
    "deep_sleep": {
        "progressions": [
            [[0, 7, 12, 15, 19, 26], [8, 15, 20, 24, 27, 31], [3, 10, 15, 19, 22, 26], [10, 17, 22, 26, 29, 34]],
            [[0, 7, 12, 14, 15, 19], [5, 12, 17, 20, 24, 26], [8, 15, 20, 24, 27, 31], [7, 14, 19, 22, 26, 29]],
            [[0, 12, 15, 19, 22, 26], [10, 17, 22, 26, 29, 34], [8, 15, 20, 24, 27, 31], [5, 12, 17, 20, 24, 27]],
        ],
        "harm2": 0.13, "shimmer": 0.04, "bell": 0.02, "breath_cycles": 4.0, "detune": 0.0022,
    },
    "cozy_warm": {
        "progressions": [
            [[0, 7, 12, 16, 19, 23], [9, 16, 21, 24, 28, 31], [5, 12, 17, 21, 24, 28], [7, 14, 19, 23, 26, 31]],
            [[2, 9, 14, 17, 21, 24], [7, 14, 19, 23, 26, 29], [0, 7, 12, 16, 19, 26], [9, 16, 21, 24, 28, 33]],
            [[0, 12, 16, 19, 26, 28], [5, 12, 17, 21, 24, 28], [2, 9, 14, 17, 21, 26], [7, 14, 19, 21, 26, 28]],
        ],
        "harm2": 0.21, "shimmer": 0.03, "bell": 0.06, "breath_cycles": 6.0, "detune": 0.0030,
    },
    "rainy_chill": {
        "progressions": [
            [[0, 7, 12, 15, 19, 26], [5, 12, 17, 21, 24, 28], [10, 17, 22, 26, 29, 34], [0, 7, 12, 15, 19, 22]],
            [[0, 12, 15, 19, 22, 26], [8, 15, 20, 24, 27, 31], [5, 12, 17, 20, 24, 29], [7, 14, 19, 22, 26, 29]],
            [[2, 9, 14, 17, 21, 26], [0, 7, 12, 15, 19, 22], [10, 17, 22, 26, 29, 33], [7, 14, 19, 22, 26, 31]],
        ],
        "harm2": 0.17, "shimmer": 0.07, "bell": 0.04, "breath_cycles": 5.0, "detune": 0.0034,
    },
    "lucid_dream": {
        "progressions": [
            [[0, 7, 12, 16, 23, 26], [2, 9, 14, 18, 21, 26], [9, 16, 21, 24, 28, 31], [7, 14, 19, 24, 26, 31]],
            [[0, 12, 19, 24, 26, 31], [8, 15, 20, 24, 27, 32], [3, 10, 15, 19, 22, 27], [10, 17, 22, 26, 29, 34]],
            [[0, 7, 12, 17, 19, 26], [5, 12, 17, 21, 24, 28], [7, 14, 19, 23, 26, 31], [9, 16, 21, 24, 28, 33]],
        ],
        "harm2": 0.11, "shimmer": 0.11, "bell": 0.05, "breath_cycles": 6.0, "detune": 0.0028,
    },
    "healing_zen": {
        "progressions": [
            [[0, 7, 12, 16, 19, 26], [5, 12, 17, 21, 24, 28], [7, 14, 19, 24, 26, 31], [0, 7, 12, 16, 19, 24]],
            [[0, 12, 16, 19, 23, 26], [9, 16, 21, 24, 28, 31], [5, 12, 17, 21, 24, 28], [2, 9, 14, 17, 21, 26]],
            [[0, 7, 14, 19, 24, 28], [5, 12, 19, 24, 29, 33], [7, 14, 21, 26, 31, 35], [0, 7, 14, 19, 24, 26]],
        ],
        "harm2": 0.09, "shimmer": 0.09, "bell": 0.11, "breath_cycles": 5.0, "detune": 0.0018,
    },
}


def select_mood_family(profile_hint: str, context_text: str) -> str:
    """Logically select mood family from hint or scene keywords (never mismatched)."""
    if profile_hint in MOOD_FAMILIES:
        return profile_hint
    txt = context_text.lower()
    if any(k in txt for k in ("432", "528", "zen", "temple", "healing", "chakra", "singing")):
        return "healing_zen"
    if any(k in txt for k in ("theta", "lucid", "aurora", "lavender", "dream", "bloom", "nebula")):
        return "lucid_dream"
    if any(k in txt for k in ("car", "neon", "city", "storm", "thunder", "rainy days", "rain")):
        return "rainy_chill"
    if any(k in txt for k in ("cabin", "fireplace", "autumn", "bedroom", "cozy", "embers", "winter")):
        return "cozy_warm"
    return "deep_sleep"


def build_infinite_chords(seed_text: str, mood_name: str, ref_a4: float = 440.0) -> tuple[list[list[float]], dict]:
    """Procedurally generate a unique, consonant 4-chord progression from 12 keys x mood progressions."""
    import hashlib
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    mood = MOOD_FAMILIES[mood_name]

    # Pick one of 12 musical root keys (MIDI 33=A1 .. 44=G#2)
    root_midi = 33 + (digest[0] % 12)
    prog_idx = digest[1] % len(mood["progressions"])
    rotate = digest[2] % 4
    raw_prog = mood["progressions"][prog_idx]
    prog = raw_prog[rotate:] + raw_prog[:rotate]

    # Slight logical variation in harmonic warmth & breath rate per video
    params = dict(mood)
    params["harm2"] = max(0.06, mood["harm2"] + ((digest[3] % 7) - 3) * 0.015)
    params["shimmer"] = max(0.02, mood["shimmer"] + ((digest[4] % 5) - 2) * 0.012)
    params["breath_cycles"] = float(max(4, min(8, int(mood["breath_cycles"]) + ((digest[5] % 3) - 1))))

    chords = []
    for intervals in prog:
        chords.append([ref_a4 * (2.0 ** ((root_midi + iv - 69) / 12.0)) for iv in intervals])
    return chords, params


def synthesize_musical_sleep_pad(
    carrier_hz: float,
    beat_hz: float,
    out_wav: Path,
    include_bed: bool,
    nature_prompt: str = "",
    audio_profile: str = "auto",
    duration_sec: int = 60,
    sr: int = 44100,
) -> None:
    """Synthesize an infinite-variety, logically-matched SleepTube-style evolving synth + nature + binaural."""
    mood_name = select_mood_family(audio_profile, nature_prompt)
    ref_a4 = 432.0 if "432" in nature_prompt else 440.0
    chords, prof = build_infinite_chords(f"{nature_prompt}|{audio_profile}|{beat_hz}", mood_name, ref_a4=ref_a4)
    print(f"[audio-synth] Mood={mood_name} | Ref={ref_a4}Hz | Beat={beat_hz}Hz | Root~={chords[0][0]:.1f}Hz")

    n = duration_sec * sr
    t = np.linspace(0, duration_sec, n, endpoint=False, dtype=np.float64)

    harm2 = prof["harm2"]
    shimmer_amt = prof["shimmer"]
    bell_amt = prof["bell"]
    det = prof["detune"]

    pad_l = np.zeros(n, dtype=np.float64)
    pad_r = np.zeros(n, dtype=np.float64)
    seg = duration_sec / len(chords)

    for c_idx, freqs in enumerate(chords):
        center = (c_idx + 0.5) * seg
        dist = np.abs(t - center)
        dist = np.minimum(dist, duration_sec - dist)
        env = np.where(dist < seg * 0.85, 0.5 * (1.0 + np.cos(np.pi * dist / (seg * 0.85))), 0.0)
        env = env ** 1.3

        c_l = np.zeros(n, dtype=np.float64)
        c_r = np.zeros(n, dtype=np.float64)
        for n_idx, f in enumerate(freqs):
            f_snap = round(f * duration_sec) / duration_sec
            det_l = round((f * (1.0 - det)) * duration_sec) / duration_sec
            det_r = round((f * (1.0 + det)) * duration_sec) / duration_sec
            weight = 0.22 if n_idx == 0 else (0.12 / (1.0 + 0.15 * n_idx))
            tone_l = np.sin(2.0 * np.pi * det_l * t) + harm2 * np.sin(2.0 * np.pi * (2.0 * det_l) * t)
            tone_r = np.sin(2.0 * np.pi * det_r * t) + harm2 * np.sin(2.0 * np.pi * (2.0 * det_r) * t)
            if n_idx >= 3 and shimmer_amt > 0:
                shimmer = shimmer_amt * np.sin(2.0 * np.pi * (3.0 * f_snap) * t)
                tone_l += shimmer
                tone_r -= shimmer
            c_l += weight * tone_l
            c_r += weight * tone_r

        # Optional soft crystalline chime/bell bloom at each chord transition
        if bell_amt > 0:
            bell_f = round((freqs[-1] * 2.0) * duration_sec) / duration_sec
            bell_env = np.exp(-dist * 0.85) * (0.5 + 0.5 * np.cos(np.pi * np.minimum(dist, 4.0) / 4.0))
            bell_sig = bell_amt * bell_env * np.sin(2.0 * np.pi * bell_f * t)
            c_l += bell_sig * (0.8 if c_idx % 2 == 0 else 0.5)
            c_r += bell_sig * (0.5 if c_idx % 2 == 0 else 0.8)

        pad_l += env * c_l
        pad_r += env * c_r

    # Micro-varied non-repeating detune, gentle organic sub-bed, and slow LFO warmth (resists Content ID false-positives)
    import hashlib
    unique_seed = int.from_bytes(hashlib.sha256(f"{nature_prompt}|{carrier_hz}|{beat_hz}".encode("utf-8")).digest()[:4], "big")
    cents_shift = ((unique_seed % 11) - 5) * 0.0025
    breath = 0.82 + 0.18 * np.sin(2.0 * np.pi * (prof["breath_cycles"] / duration_sec) * t)
    pad_l *= breath
    pad_r *= breath

    # Subtle true stereo binaural beat tucked warmly underneath (phase-locked across the full loop)
    f_l = round((carrier_hz * (1.0 + cents_shift)) * duration_sec) / duration_sec
    f_r = round(((carrier_hz * (1.0 + cents_shift)) + beat_hz) * duration_sec) / duration_sec
    slow_drift = 0.88 + 0.12 * np.sin(2.0 * np.pi * (3.0 / duration_sec) * t + (unique_seed % 6))
    left = (pad_l * slow_drift) + 0.032 * np.sin(2.0 * np.pi * f_l * t)
    right = (pad_r * slow_drift) + 0.032 * np.sin(2.0 * np.pi * f_r * t)

    if include_bed:
        rng = np.random.default_rng(108)
        prompt_l = nature_prompt.lower()
        is_rain = any(k in prompt_l for k in ("rain", "storm", "drizzle", "downpour", "thunder"))
        is_thunder = any(k in prompt_l for k in ("thunder", "storm"))
        is_fire = any(k in prompt_l for k in ("fire", "fireplace", "hearth", "crackle", "bonfire"))
        is_ocean = any(k in prompt_l for k in ("ocean", "waves", "surf", "sea"))
        is_water = any(k in prompt_l for k in ("water", "waterfall", "falls", "stream", "river", "white noise"))

        def shaped_noise(seed_offset: int, power: float, lo_cut: float, hi_cut: float) -> np.ndarray:
            local_rng = np.random.default_rng(108 + seed_offset)
            spec = np.fft.rfft(local_rng.standard_normal(n))
            freqs = np.fft.rfftfreq(n, d=1.0 / sr)
            freqs[0] = 1.0
            shaped = spec / (freqs ** power)
            shaped[freqs < lo_cut] *= 0.2
            shaped[freqs > hi_cut] *= 0.1
            sig = np.fft.irfft(shaped, n=n)
            return sig / (np.max(np.abs(sig)) + 1e-9)

        if is_rain or is_water:
            wash_l = shaped_noise(1, 0.72 if is_rain else 0.90, 220, 5800 if is_rain else 3200)
            wash_r = shaped_noise(2, 0.72 if is_rain else 0.90, 220, 5800 if is_rain else 3200)
            left += wash_l * 0.22
            right += wash_r * 0.22

        if is_ocean:
            surf_l = shaped_noise(7, 1.05, 80, 1800)
            surf_r = shaped_noise(8, 1.05, 80, 1800)
            swell = 0.45 + 0.55 * np.sin(2.0 * np.pi * (6.0 / duration_sec) * t)
            left += surf_l * 0.24 * swell
            right += surf_r * 0.24 * swell

        if is_rain:
            drop_len = int(0.018 * sr)
            dt = np.linspace(0, 0.018, drop_len, endpoint=False)
            for pos in rng.integers(0, n - drop_len, size=duration_sec * 38):
                freq = rng.uniform(900, 3400)
                amp = rng.uniform(0.025, 0.085)
                pan = rng.uniform(0.15, 0.85)
                drop = amp * np.exp(-dt * rng.uniform(180, 360)) * np.sin(2.0 * np.pi * freq * dt)
                left[pos:pos + drop_len] += drop * (1.0 - pan)
                right[pos:pos + drop_len] += drop * pan

        if is_thunder:
            th_l = shaped_noise(9, 1.55, 32, 160)
            th_r = shaped_noise(10, 1.55, 32, 160)
            roll = (0.5 + 0.5 * np.sin(2.0 * np.pi * (2.0 / duration_sec) * t + 0.8)) ** 3.0
            left += th_l * 0.26 * roll
            right += th_r * 0.26 * roll

        if is_fire:
            flame_l = shaped_noise(3, 1.35, 60, 420)
            flame_r = shaped_noise(4, 1.35, 60, 420)
            flicker = 0.65 + 0.35 * np.sin(2.0 * np.pi * (9.0 / duration_sec) * t)
            left += flame_l * 0.20 * flicker
            right += flame_r * 0.20 * flicker

            pop_len = int(0.026 * sr)
            pt = np.linspace(0, 0.026, pop_len, endpoint=False)
            for pos in rng.integers(0, n - pop_len, size=duration_sec * 18):
                snap = rng.uniform(0.16, 0.42) * np.exp(-pt * rng.uniform(140, 320)) * rng.standard_normal(pop_len)
                wood = 0.35 * np.sin(2.0 * np.pi * rng.uniform(600, 1800) * pt) * np.exp(-pt * 240)
                crackle = snap + (wood * rng.uniform(0.12, 0.28))
                pan = rng.uniform(0.3, 0.7)
                left[pos:pos + pop_len] += crackle * (1.0 - pan)
                right[pos:pos + pop_len] += crackle * pan

        if not (is_rain or is_fire or is_water or is_ocean):
            air_l = shaped_noise(5, 1.38, 40, 1100)
            air_r = shaped_noise(6, 1.38, 40, 1100)
            left += air_l * 0.13
            right += air_r * 0.13

    stereo = np.stack([left, right], axis=1)
    pcm16 = (np.clip(stereo, -0.88, 0.88) * 32767.0).astype(np.int16)
    wavfile.write(str(out_wav), sr, pcm16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ai_hd", "gflow", "stock", "ai_motion", "modal"], default="ai_hd")
    parser.add_argument("--strict-gflow", action="store_true", help="Fail instead of falling back if Google Flow fails")
    parser.add_argument("--title", required=True)
    parser.add_argument("--image-prompt", required=True)
    parser.add_argument("--video-prompt", default="misty forest lake night")
    parser.add_argument("--music-prompt", default="ethereal warm ambient sleep pad")
    parser.add_argument("--nature-prompt", default="gentle night rain forest")
    parser.add_argument("--thumb-text", default="432Hz Deep Sleep")
    parser.add_argument("--thumb-subtitle", default="")
    parser.add_argument("--logo", default=str(Path(__file__).resolve().parent.parent / "assets" / "logo_black.png"))
    parser.add_argument("--frequencies", default="")
    parser.add_argument("--audio-profile", default="auto")
    parser.add_argument("--halo-style", default="single_pulse")
    parser.add_argument("--halo-color", default="#D96BFF")
    parser.add_argument("--video-model", default="omni-1.2-flash")
    parser.add_argument("--out-dir", default="build")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_img = out_dir / "base.png"
    thumb_img = out_dir / "thumbnail.jpg"
    clip_vid = out_dir / "clip_10s.mp4"
    audio_wav = out_dir / "audio_60s.wav"

    if args.mode == "modal":
        modal_url = os.environ["MODAL_WEBHOOK_URL"]
        print(f"[modal] Calling {modal_url}...")
        resp = requests.post(modal_url, json=vars(args), timeout=600)
        resp.raise_for_status()
        data = resp.json()
        base_img.write_bytes(requests.get(data["image_url"], timeout=60).content)
        clip_vid.write_bytes(requests.get(data["video_url"], timeout=120).content)
        audio_wav.write_bytes(requests.get(data["audio_url"], timeout=120).content)
        create_thumbnail(base_img, args.thumb_text, args.thumb_subtitle, Path(args.logo), thumb_img)
        return

    got_visuals = False
    if args.mode == "gflow":
        got_visuals = generate_via_gflow(
            args.image_prompt, args.video_prompt, base_img, clip_vid, Path(args.logo),
            video_model=args.video_model,
        )
        if not got_visuals and args.strict_gflow:
            raise SystemExit("Google Flow failed and --strict-gflow is enabled (no fallback).")
    elif args.mode == "stock":
        got_visuals = fetch_pexels_video(args.video_prompt, clip_vid, base_img)

    if not got_visuals:
        generate_image(args.image_prompt, base_img)
        generate_clean_motion_clip(base_img, clip_vid, Path(args.logo))

    create_thumbnail(
        base_img, args.thumb_text, args.thumb_subtitle, Path(args.logo), thumb_img,
        halo_style=args.halo_style, halo_color=args.halo_color,
    )

    # Audio layers: reserve free ZeroGPU quota for 2K images unless ENABLE_HF_AUDIO=1
    music_wav = out_dir / "layer_music.wav"
    nature_wav = out_dir / "layer_nature.wav"
    pad_wav = out_dir / "layer_pad.wav"

    hf_audio = os.environ.get("ENABLE_HF_AUDIO") == "1"
    has_music = (args.mode == "stock" and fetch_freesound_audio(args.music_prompt, music_wav)) or (hf_audio and try_stable_audio(args.music_prompt, music_wav))
    has_nature = (args.mode == "stock" and fetch_freesound_audio(args.nature_prompt, nature_wav)) or (hf_audio and try_stable_audio(args.nature_prompt, nature_wav))

    carrier_hz, beat_hz = parse_binaural_hz(args.frequencies or args.title)
    synthesize_musical_sleep_pad(
        carrier_hz, beat_hz, pad_wav, include_bed=(not has_nature),
        nature_prompt=f"{args.title} {args.nature_prompt}", audio_profile=args.audio_profile,
        duration_sec=180,
    )

    inputs = ["-i", str(pad_wav)]
    filter_parts = ["[0:a]volume=0.75[p]"]
    mix_labels = ["[p]"]
    idx = 1
    if has_music:
        inputs += ["-i", str(music_wav)]
        filter_parts.append(f"[{idx}:a]volume=0.80[m]")
        mix_labels.append("[m]")
        idx += 1
    if has_nature:
        inputs += ["-i", str(nature_wav)]
        filter_parts.append(f"[{idx}:a]volume=0.50[n]")
        mix_labels.append("[n]")
        idx += 1

    mix_expr = "".join(mix_labels) + f"amix=inputs={len(mix_labels)}:duration=first:normalize=0,loudnorm=I=-18:TP=-1.5:LRA=11[out]"
    filter_parts.append(mix_expr)
    subprocess.run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(filter_parts), "-map", "[out]", "-ar", "44100", str(audio_wav)], check=True)
    print(f"[audio] Master ready ({args.mode}): {audio_wav}")


if __name__ == "__main__":
    main()
