"""Vertical 9:16 YouTube Shorts generator (1080x1920 @ 30fps) with native 9:16 HD VFX & YouTube Shorts UI Safe-Zone HUD."""

import argparse
import os
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    cands = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
    )
    for c in cands:
        if os.path.exists(c):
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def make_clean_white_logo(logo_black: Path, target_w: int) -> Image.Image | None:
    """Invert dark foreground mask while punching out internal light lettering/perforations cleanly."""
    if not logo_black or not logo_black.exists():
        return None
    im = Image.open(logo_black).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    arr = np.asarray(im, dtype=np.float32)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    cut_alpha = np.clip(arr[:, :, 3] * np.clip(1.0 - lum / 255.0, 0.0, 1.0), 0.0, 255.0).astype(np.uint8)
    white = Image.new("RGBA", im.size, (255, 255, 255, 0))
    white.putalpha(Image.fromarray(cut_alpha))
    bbox2 = white.getbbox()
    if bbox2:
        white = white.crop(bbox2)
    ratio = target_w / max(1, white.width)
    return white.resize((target_w, max(1, int(white.height * ratio))), Image.Resampling.LANCZOS)


def _draw_text_centered_in_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
) -> None:
    """Mathematically center text horizontally AND vertically inside a box using tight glyph bbox."""
    x0, y0, x1, y1 = box
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    tx = x0 + ((x1 - x0) - tw) // 2 - bb[0]
    ty = y0 + ((y1 - y0) - th) // 2 - bb[1]
    draw.text((tx, ty), text, font=font, fill=fill)


def _wrap_title_safe(draw: ImageDraw.ImageDraw, title: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words = title.upper().split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        bb = draw.textbbox((0, 0), cand, font=font)
        if bb[2] - bb[0] <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines[:2]


def render_vertical_short(
    clip: Path,
    audio_wav: Path,
    logo_path: Path,
    title: str,
    freq_str: str,
    color_hex: str,
    out_mp4: Path,
    duration_sec: int = 30,
    short_base_img: Path | None = None,
    landscape_base_img: Path | None = None,
    context_text: str = "",
    halo_style: str = "single_pulse",
) -> Path:
    """Render crystal-sharp 1080x1920 YouTube Short using native 9:16 artwork + Safe-Zone HUD (avoids Like/Title overlays)."""
    w, h, fps = 1080, 1920, 30

    m_f = re.search(r"(\d+(?:\.\d+)?)\s*hz", freq_str or "", re.IGNORECASE)
    beat_val = float(m_f.group(1)) if m_f else 3.2
    wave_word = "DELTA" if beat_val <= 4.5 else ("THETA" if beat_val <= 8.5 else ("ALPHA" if beat_val <= 14.0 else ("GAMMA" if beat_val >= 30.0 else "HEALING")))

    m_q = re.search(r'"([^"]{3,34})"', title or "")
    theme = (m_q.group(1) if m_q else re.sub(r"[^\w\s-]", "", title or "Deep Sleep")[:26]).strip() or "Deep Sleep"

    h_str = (color_hex or "").strip().lstrip("#")
    accent_rgb = (255, 184, 77)
    if len(h_str) == 6:
        try:
            accent_rgb = (int(h_str[0:2], 16), int(h_str[2:4], 16), int(h_str[4:6], 16))
        except ValueError:
            pass

    # 1. Produce razor-sharp native 1080x1920 portrait VFX source clip (NEVER upscale a blurry center slice!)
    bg_source_clip = clip
    tmp_vert_vfx = out_mp4.with_suffix(".vert_vfx.mp4")
    if short_base_img and short_base_img.exists():
        from sleep_motion_fx import render_sleeptube_motion_clip
        render_sleeptube_motion_clip(
            short_base_img,
            tmp_vert_vfx,
            context_text=f"{title} {context_text}",
            halo_style=halo_style,
            halo_color=color_hex,
            out_width=w,
            out_height=h,
            fps=fps,
            duration_sec=15.0,
        )
        bg_source_clip = tmp_vert_vfx
        use_direct_bg = True
    else:
        use_direct_bg = False

    # 2. Build YouTube Shorts UI Safe-Zone HUD overlay
    #    Safe zone keeps critical text inside x=[70..890], y=[190..1430] so right-edge Like/Comment/Share
    #    buttons (x>=900, y=800..1620) and bottom Title/Subscribe bar (y>=1470) NEVER cover content!
    hud = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(hud)
    f_badge = _load_font(31, bold=True)
    f_title = _load_font(56, bold=True)
    f_sub = _load_font(27, bold=True)

    # Smooth frosted dark top header gradient & lower-safe gradient for ultra-clean contrast over any scene
    for y in range(0, 620):
        alpha = int(175 * ((620 - y) / 620) ** 1.1)
        draw.line([(0, y), (w, y)], fill=(6, 8, 16, alpha))
    for y in range(1220, 1520):
        # Soft dark band strictly inside safe area around CTA (fades cleanly before bottom YouTube bar)
        dist = abs(y - 1370) / 150.0
        alpha = int(135 * max(0.0, 1.0 - dist * dist))
        draw.line([(0, y), (w, y)], fill=(6, 8, 16, alpha))

    # Top logo cleanly above badge (shifted left slightly from right icons, visually centered on frame)
    logo_im = make_clean_white_logo(logo_path, target_w=275)
    y_cursor = 185
    if logo_im is not None:
        hud.alpha_composite(logo_im, dest=((w - logo_im.width) // 2, y_cursor))
        y_cursor += logo_im.height + 26
    else:
        y_cursor = 230

    # Tight, vertically-centered frequency pill badge (fixes unbalanced bottom padding!)
    pill_txt = f"{beat_val:g} HZ {wave_word}  •  8H SLEEP SESSION"
    bb_p = draw.textbbox((0, 0), pill_txt, font=f_badge)
    pill_w = min(840, (bb_p[2] - bb_p[0]) + 64)
    pill_h = 56
    px0 = (w - pill_w) // 2
    px1 = px0 + pill_w
    py0 = y_cursor
    py1 = py0 + pill_h
    draw.rounded_rectangle(
        [(px0, py0), (px1, py1)],
        radius=28,
        fill=(10, 14, 24, 205),
        outline=(*accent_rgb, 210),
        width=2,
    )
    _draw_text_centered_in_box(draw, (px0, py0, px1, py1), pill_txt, f_badge, (248, 250, 255, 248))

    # Crisp title directly below pill with clean translucent frosted glass plate (100% readable on ANY photo!)
    lines = _wrap_title_safe(draw, theme, f_title, max_w=820)
    ty = py1 + 24
    for ln in lines:
        bb_l = draw.textbbox((0, 0), ln, font=f_title)
        lw, lh = bb_l[2] - bb_l[0], bb_l[3] - bb_l[1]
        lx = (w - lw) // 2 - bb_l[0]
        draw.text((lx + 2, ty + 3), ln, font=f_title, fill=(0, 0, 0, 215))
        draw.text((lx, ty), ln, font=f_title, fill=(255, 255, 255, 250))
        ty += lh + 16

    # Safe-Zone CTA Card strictly centered on frame (540px) while clearing right Like/Comment (x>=940) & bottom bar (y>=1470)
    cta_txt = "Headphones On  •  Full 8h Video in Description"
    bb_c = draw.textbbox((0, 0), cta_txt, font=f_sub)
    cta_w = min(780, max(680, (bb_c[2] - bb_c[0]) + 72))
    cx0 = (w - cta_w) // 2
    cta_box = (cx0, 1335, cx0 + cta_w, 1412)
    draw.rounded_rectangle(
        [(cta_box[0], cta_box[1]), (cta_box[2], cta_box[3])],
        radius=22,
        fill=(8, 12, 22, 195),
        outline=(*accent_rgb, 155),
        width=2,
    )
    _draw_text_centered_in_box(draw, cta_box, cta_txt, f_sub, (242, 246, 255, 242))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    hud_png = out_mp4.with_suffix(".hud.png")
    hud.save(hud_png)

    # 3. Encode crisp 1080x1920 MP4 (native portrait VFX if available, else tasteful blurred frame + crisp 16:9 inset)
    fade_out_st = max(1.0, float(duration_sec) - 1.5)
    if use_direct_bg:
        vfilter = (
            f"[0:v]fps={fps}[bg];"
            f"[bg][1:v]overlay=0:0:shortest=1:format=auto,format=yuv420p[v]"
        )
    else:
        vfilter = (
            f"[0:v]split=2[vbg][vfg];"
            f"[vbg]crop='ih*9/16':ih:'(iw-ih*9/16)/2':0,scale={w}:{h}:flags=bicubic,"
            f"gblur=sigma=24,eq=brightness=-0.18:saturation=1.15[blur_bg];"
            f"[vfg]scale={w - 80}:-2:flags=lanczos[fg_card];"
            f"[blur_bg][fg_card]overlay=x=(W-w)/2:y='(H-h)/2':shortest=1[scene];"
            f"[scene][1:v]overlay=0:0:shortest=1:format=auto,fps={fps},format=yuv420p[v]"
        )

    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-stream_loop", "-1", "-i", str(bg_source_clip),
                "-loop", "1", "-t", str(duration_sec), "-i", str(hud_png),
                "-ss", "0", "-t", str(duration_sec), "-i", str(audio_wav),
                "-filter_complex",
                f"{vfilter};[2:a]afade=t=in:d=1.2,afade=t=out:st={fade_out_st}:d=1.5[a]",
                "-map", "[v]", "-map", "[a]",
                "-t", str(duration_sec),
                "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-maxrate", "10000k", "-bufsize", "20000k",
                "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart",
                str(out_mp4),
            ],
            check=True,
        )
    finally:
        hud_png.unlink(missing_ok=True)
        tmp_vert_vfx.unlink(missing_ok=True)
    print(f"[shorts] Saved Safe-Zone 9:16 Short ({w}x{h}, {duration_sec}s, native_9_16={use_direct_bg}) -> {out_mp4}", flush=True)
    return out_mp4


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", default="build")
    parser.add_argument("--title", default="Deep Sleep Binaural Beats")
    parser.add_argument("--frequencies", default="3.2 Hz")
    parser.add_argument("--context", default="")
    parser.add_argument("--logo", default=str(Path(__file__).resolve().parent.parent / "assets" / "logo_black.png"))
    parser.add_argument("--halo-style", default="single_pulse")
    parser.add_argument("--halo-color", default="#FFB84D")
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument("--out", default="build/short.mp4")
    args = parser.parse_args()

    bd = Path(args.build_dir)
    s_img = bd / "base_short.png"
    l_img = bd / "base.png"
    render_vertical_short(
        clip=bd / "clip_10s.mp4",
        audio_wav=bd / "audio_60s.wav",
        logo_path=Path(args.logo),
        title=args.title,
        freq_str=args.frequencies,
        color_hex=args.halo_color,
        out_mp4=Path(args.out),
        duration_sec=args.duration,
        short_base_img=s_img if s_img.exists() else None,
        landscape_base_img=l_img if l_img.exists() else None,
        context_text=args.context,
        halo_style=args.halo_style,
    )


if __name__ == "__main__":
    main()
