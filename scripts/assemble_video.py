"""Cloud ffmpeg assembler: loops 10s 1080p clip + 60s 3-layer audio into final.mp4 via -c:v copy."""

import argparse
import re
import subprocess
from pathlib import Path


def parse_duration_seconds(spec: str) -> int:
    """Parse '1h', '3h', '30m', '1h30m', or raw seconds into integer seconds."""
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", default="build")
    parser.add_argument("--duration", default="1h")
    parser.add_argument("--out", default="build/final.mp4")
    args = parser.parse_args()

    build_dir = Path(args.build_dir)
    clip = build_dir / "clip_10s.mp4"
    audio_wav = build_dir / "audio_60s.wav"
    audio_aac = build_dir / "audio_60s.m4a"
    out_mp4 = Path(args.out)

    seconds = parse_duration_seconds(args.duration)

    # Encode 60s master audio once to AAC 192k, then stream-copy loops for ultra-fast CPU build
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(audio_wav),
            "-c:a", "aac", "-b:a", "192k", str(audio_aac),
        ],
        check=True,
    )

    print(f"[assemble] Muxing {seconds}s video via stream-copy...")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-stream_loop", "-1", "-i", str(clip),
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
