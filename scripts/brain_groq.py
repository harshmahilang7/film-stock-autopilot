"""Standalone Groq AI Brain for GitHub Actions cron runs (creates fresh 8h SleepTube/Nature ideas + SEO)."""

import json
import os
import random
import requests


def generate_idea(api_key: str) -> dict:
    """Call Groq free API to generate a unique 8h sleep/ambient video idea and SEO metadata."""
    themes = [
        "3.2Hz delta waves floating in deep cosmic space nebula for REM sleep",
        "2.8Hz delta waves northern lights aurora borealis over snowy mountains",
        "528Hz miracle love frequency golden temple meditation and healing",
        "432Hz deep healing full body detox glowing starry night sky",
        "35Hz gamma waves futuristic quiet study room deep concentration",
        "10Hz alpha waves misty emerald forest stream calm focus",
        "8 hours cozy cabin rain and crackling fireplace sleep ambience",
        "8 hours powerful forest waterfall white noise for deep sleep",
        "calm moonlit ocean waves gentle tide night sleep",
    ]
    seed = random.choice(themes)

    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "openai/gpt-oss-120b",
            "temperature": 0.85,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": "You are a top YouTube Sleep & Ambient producer (like SleepTube & ProArtInc). Output ONLY valid JSON.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Create ONE fresh 8-hour sleep/ambience video concept inspired by: '{seed}'.\n"
                        "Return strict JSON with keys:\n"
                        "title (catchy YouTube title <= 70 chars), duration ('8h'), "
                        "frequencies (e.g. '3.2 Hz' or '4 Hz' or '432 Hz'), "
                        "thumb_text (short 2-4 words, e.g. '4Hz Cabin Rain'), "
                        "thumb_subtitle (short 2-4 words, e.g. '8 Hours Deep Sleep'), "
                        "image_prompt (photorealistic 35mm DSLR / RED cinema camera photograph, natural lighting, raw realistic textures, NO CGI, NO fantasy glow, NO text or logos), "
                        "video_prompt (realistic natural motion—real water physics, real rain streaks, gentle wind in leaves, steady tripod shot, calm seamless loop), "
                        "music_prompt (ambient pad/music prompt), "
                        "nature_prompt (exact nature sounds matching the scene, e.g. rain/waterfall/fireplace or pure space), "
                        "description (SEO YouTube description with benefits & hashtags), "
                        "tags (comma-separated SEO tags)."
                    ),
                },
            ],
        },
        timeout=45,
    )
    resp.raise_for_status()
    return json.loads(resp.json()["choices"][0]["message"]["content"])


if __name__ == "__main__":
    raw_keys = os.environ.get("GROQ_API_KEYS") or os.environ.get("GROQ_API_KEY", "")
    keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
    if not keys:
        raise SystemExit("No GROQ_API_KEY or GROQ_API_KEYS provided.")

    idea = None
    last_err = None
    for idx, key in enumerate(keys, 1):
        try:
            idea = generate_idea(key)
            break
        except Exception as exc:
            last_err = exc
            print(f"[groq] Key {idx}/{len(keys)} failed ({exc}), trying next...")

    if idea is None:
        raise SystemExit(f"All Groq API keys failed: {last_err}")

    gh_env = os.environ.get("GITHUB_ENV")
    if gh_env:
        with open(gh_env, "a", encoding="utf-8") as f:
            for k in [
                "title", "description", "tags", "duration", "thumb_text", "thumb_subtitle",
                "image_prompt", "video_prompt", "music_prompt", "nature_prompt", "frequencies",
            ]:
                val = str(idea.get(k, "")).replace("\n", " ")
                if val:
                    f.write(f"JOB_{k.upper()}={val}\n")
    print(json.dumps(idea, indent=2))
