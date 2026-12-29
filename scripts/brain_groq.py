"""Smart Groq AI Brain: YouTube Analytics winner analysis + channel deduplication + YouTube Suggest SEO."""

import json
import os
import random
from datetime import datetime, timedelta, timezone

import requests
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build


def get_yt_credentials() -> Credentials | None:
    """Build OAuth2 credentials if YouTube secrets are available."""
    cid = os.environ.get("YT_CLIENT_ID")
    csec = os.environ.get("YT_CLIENT_SECRET")
    rtok = os.environ.get("YT_REFRESH_TOKEN")
    if not (cid and csec and rtok):
        return None
    return Credentials(
        token=None,
        refresh_token=rtok,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=cid,
        client_secret=csec,
        scopes=[
            "https://www.googleapis.com/auth/youtube",
            "https://www.googleapis.com/auth/yt-analytics.readonly",
        ],
    )


def fetch_recent_titles_and_winners(creds: Credentials | None) -> tuple[list[str], list[dict]]:
    """Fetch last 50 uploaded titles (to avoid repeats) and top Analytics winners."""
    if not creds:
        return [], []
    recent_titles: list[str] = []
    winners: list[dict] = []
    try:
        yt = build("youtube", "v3", credentials=creds)
        ch = yt.channels().list(part="contentDetails", mine=True).execute()
        uploads_id = ch["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
        pl = yt.playlistItems().list(part="snippet", playlistId=uploads_id, maxResults=50).execute()
        title_by_id = {}
        for item in pl.get("items", []):
            vid = item["snippet"]["resourceId"]["videoId"]
            t = item["snippet"]["title"]
            recent_titles.append(t)
            title_by_id[vid] = t

        try:
            yta = build("youtubeAnalytics", "v2", credentials=creds)
            end = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            start = (datetime.now(timezone.utc) - timedelta(days=90)).strftime("%Y-%m-%d")
            rep = yta.reports().query(
                ids="channel==MINE",
                startDate=start,
                endDate=end,
                metrics="views,estimatedMinutesWatched,averageViewDuration",
                dimensions="video",
                sort="-estimatedMinutesWatched",
                maxResults=8,
            ).execute()
            for row in rep.get("rows", []):
                vid_id, views, mins, avg_dur = row
                winners.append({
                    "title": title_by_id.get(vid_id, vid_id),
                    "views": views,
                    "watch_minutes": mins,
                    "avg_sec": avg_dur,
                })
        except Exception as exc:
            print(f"[brain] Analytics note: {exc}")
    except Exception as exc:
        print(f"[brain] Channel history note: {exc}")
    return recent_titles, winners


def fetch_youtube_trends(seed: str) -> list[str]:
    """Pull live YouTube autocomplete keyword suggestions."""
    try:
        resp = requests.get(
            "https://suggestqueries.google.com/complete/search",
            params={"client": "youtube", "ds": "yt", "q": seed},
            timeout=10,
        )
        text = resp.text
        start = text.find("[")
        if start != -1:
            data = json.loads(text[start:])
            return [item[0] for item in data[1][:8]]
    except Exception:
        pass
    return []


def format_youtube_description(idea: dict) -> str:
    """Guarantee a clean, multi-section SleepTube-style formatted YouTube description."""
    import re
    raw = str(idea.get("description", "")).replace("\\n", "\n").strip()
    freq = str(idea.get("frequencies", "3.2 Hz")).strip()
    title = str(idea.get("title", "Deep Sleep Music")).strip()

    # Extract hashtags from raw or build clean defaults
    found_tags = re.findall(r"#[A-Za-z0-9_]+", raw)
    if len(found_tags) < 5:
        found_tags = [
            "#SleepMusic", "#BinauralBeats", "#DeltaWaves", "#InsomniaRelief",
            "#DeepSleep", "#HealingFrequencies", "#AmbientMusic", "#FilmstockHD",
        ]
    hashtags_line = " ".join(dict.fromkeys(found_tags[:10]))

    # Strip trailing hashtag line & inline chapter soup from body so sections stay crisp
    body = re.sub(r"(?:#[A-Za-z0-9_]+\s*){2,}$", "", raw).strip()
    body = re.sub(r"\s*(\d{2}:\d{2}:\d{2}\s*[–—-]?\s*)", r"\n\1", body).strip()
    # Ensure double line breaks between paragraphs if model returned single-spaced or dense text
    paras = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
    if len(paras) <= 1 and len(body) > 220:
        sentences = re.split(r"(?<=[.!?])\s+", body)
        mid = max(1, len(sentences) // 2)
        paras = [" ".join(sentences[:mid]), " ".join(sentences[mid:])]

    # Separate chapters if present, otherwise generate clean 8h vertical chapters
    chapter_lines = [ln.strip() for ln in body.splitlines() if re.match(r"^\d{1,2}:\d{2}:\d{2}\b", ln.strip())]
    if len(chapter_lines) < 3:
        chapter_lines = [
            f"00:00:00 — Welcome & Gentle Drift Off ({freq})",
            "00:30:00 — Deep Immersion & Mind Quieting",
            "02:00:00 — Restorative Non-REM Sleep Phase",
            "04:00:00 — Mid-Night Deep Delta Continuity",
            "06:00:00 — Pre-Dawn Tranquil Ambient Flow",
            "07:59:55 — Gentle Awakening & Outro",
        ]

    clean_paras = []
    for p in paras:
        lines = [ln.strip() for ln in p.splitlines() if not re.match(r"^\d{1,2}:\d{2}:\d{2}\b", ln.strip()) and ln.strip().lower() != "chapters:"]
        if lines:
            clean_paras.append(" ".join(lines))
    intro_block = "\n\n".join(clean_paras[:2]) if clean_paras else f"Drift into deep, restorative sleep with {title}."

    sections = [
        intro_block,
        (
            "🎧 HOW TO LISTEN\n"
            "• Headphones recommended for full stereo binaural beat entrainment (works softly on speakers too).\n"
            "• Keep volume comfortable and low to avoid ear fatigue overnight.\n"
            "• 100% original ambient soundscape — seamless 8-hour playback with zero sudden volume spikes."
        ),
        "⏱️ CHAPTERS (8 HOURS)\n" + "\n".join(chapter_lines),
        (
            "✨ ABOUT THIS SESSION\n"
            f"Crafted around {freq} brainwave entrainment paired with warm evolving ambient pads to ease overthinking, "
            "lower stress, and support uninterrupted overnight rest."
        ),
        (
            "⚠️ DISCLAIMER\n"
            "This audio is intended for relaxation and sleep ambience only and is not a medical or clinical treatment. "
            "Stop listening immediately if you experience any discomfort."
        ),
        hashtags_line,
    ]
    return "\n\n".join(sections)[:4900]


def generate_idea(api_key: str, recent_titles: list[str], winners: list[dict]) -> dict:
    """Call Groq openai/gpt-oss-120b with Analytics + History + Trends to pick the best new 8h idea."""
    seeds = [
        "back to sleep fall asleep fast delta waves",
        "rainy days night car windshield city rain sleep",
        "cozy autumn bedroom window string lights sleep",
        "theta dreamscape 6hz lucid dreaming sleep",
        "retro neon twilight skyline binaural beats sleep",
        "starry night ocean rowboat delta waves sleep",
        "cozy winter cabin fireplace embers sleep music",
        "8 hours rain distant thunder sleep sound",
        "aurora borealis arctic lake delta waves",
        "bioluminescent forest fireflies night sleep",
        "528hz healing frequency zen temple rain",
        "432hz deep healing sleep music",
        "10hz alpha waves forest water calm focus",
        "stop overthinking deep chill insomnia relief sleep",
    ]
    seed = random.choice(seeds)
    trends = fetch_youtube_trends(seed)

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
                    "content": "You are a data-driven YouTube Sleep & Ambient strategist (like SleepTube & ProArtInc). Output ONLY valid JSON.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Seed niche: '{seed}'. Live YouTube trends: {json.dumps(trends)}.\n"
                        f"Top-performing channel winners (double down on what gets high watch time): {json.dumps(winners)}.\n"
                        f"Already published titles (DO NOT repeat or make near-duplicates of these): {json.dumps(recent_titles)}.\n\n"
                        "Pick ONE fresh, high-CTR 8-hour video idea and return strict JSON with keys:\n"
                        "title (EXACT SleepTube-style high-CTR title <= 82 chars using brackets, quoted poetic theme, and 1-2 tasteful emojis—e.g. "
                        "'DREAM WAVES 🎧 Binaural Beats [3.2Hz Delta] \"Violet Horizon\" Deep Sleep Music', "
                        "'STOP OVERTHINKING ➤ \"Midnight Rain\" 3Hz Delta Binaural Beats Sleep Music 🌧️', or "
                        "'[ Back to Sleep ] ★ FALL ASLEEP FAST \"Arctic Glow\" 4Hz Delta Binaural Beats 🌙'),\n"
                        "duration ('8h'),\n"
                        "frequencies (e.g. '3.2 Hz' or '4 Hz' or '6 Hz' or '10 Hz' or '35 Hz' or '432 Hz' or '528 Hz'),\n"
                        "playlist_name (pick ONE best fit from: 'Back to Sleep', 'Rainy Days & Storm Ambience', "
                        "'Dream Waves (Theta & Delta)', 'Deepest Sleep & Insomnia Relief', 'Healing Frequencies (432Hz & 528Hz)', 'Alpha Focus & Study'),\n"
                        "thumb_text (2-4 punchy words, e.g. '3.2Hz Cosmic Sleep'),\n"
                        "thumb_subtitle (2-4 words or empty string, e.g. '8 Hours Deep Sleep'),\n"
                        "halo_style (STRICT COMMON-SENSE RULE: use 'none' for realistic nature/cozy scenes like waterfalls, forest streams, fireplaces, cabins, rainy windows, or zen temples; use 'single_pulse' or 'double_halo' ONLY for dreamy/minimalist SleepTube-style twilight, starry ocean, cosmic nebula, or neon skyline scenes),\n"
                        "halo_color (ONLY used when halo_style != 'none'; MUST match the background's dominant color palette: '#E056FD' for pink/violet twilight, '#FF9F43' for warm orange/amber sunset, '#5CE1E6' for cyan/aurora night, '#6EE7B7' for emerald night),\n"
                        "image_prompt (HIGH-DEFINITION 16:9 VISUAL BRIEF: specify a detailed nighttime/twilight landscape or dark cozy environment with clear foreground focal elements, luminous layered background depth, volumetric mist/rain/aurora/candlelight reflections, and rich crisp textures. Match the exact mood of halo_color if halo_style != 'none'. For stylized digital-art scenes when halo_style != 'none', use deep midnight blue/indigo/violet shadows with serene dark breathing space near center; otherwise depict lush realistic twilight nature/cozy scenes. Keep description clean and affirmative—avoid negative lists),\n"
                        "video_prompt (realistic natural motion—raindrops, drifting twilight clouds, gentle ocean ripples, flickering fireplace, aurora shimmer, or waterfall mist, steady tripod shot, calm seamless loop),\n"
                        "audio_profile (pick ONE matching acoustic world: 'deep_sleep', 'cozy_warm', 'rainy_chill', 'lucid_dream', or 'healing_zen'),\n"
                        "music_prompt (lush warm ambient synth pad / sleep music prompt),\n"
                        "nature_prompt (exact matching nature sounds ONLY if the scene has them: e.g. 'gentle rain and distant rolling thunder', 'ocean waves surf', 'waterfall stream', 'cozy fireplace crackle', otherwise 'calm night twilight ambience'),\n"
                        "description (EXACT SleepTube-style rich 1500-2200 char SEO description with \\n line breaks: "
                        "1) 2-sentence natural hook with main keywords (deep sleep music, insomnia relief, binaural beats, 8 hours), "
                        "2) Ear-fatigue-free low-volume listening guide (headphones for binaural entrainment or soft speakers), "
                        "3) Clean vertical 8-hour Chapters (00:00:00 Drift Off, 00:30:00 Deep Immersion, 04:00:00 Mid-Night Rest, 07:30:00 Gentle Awakening), "
                        "4) Brief brainwave entrainment explanation (stress/anxiety relief & restorative rest), "
                        "5) Short standard non-medical wellness disclaimer + 6-8 targeted hashtags like #binauralbeats #sleepmusic #insomniarelief #deltawaves),\n"
                        "tags (24-28 comma-separated SleepTube-style long-tail SEO tags mixing broad + specific search phrases like 'binaural beats sleep,deep sleep music,insomnia relief,8 hours sleep music,delta waves sleep music,fall asleep fast,music to fall asleep to,ambient soundscape,sleep meditation', keeping total <= 460 chars)."
                    ),
                },
            ],
        },
        timeout=45,
    )
    resp.raise_for_status()
    idea = json.loads(resp.json()["choices"][0]["message"]["content"])

    # Strict rule: ONLY apply glowing breathing circle on dark stylized digital-art / illustration scenes
    scene_txt = f"{idea.get('title', '')} {idea.get('image_prompt', '')}".lower()
    is_illustrated = any(k in scene_txt for k in ("digital art", "illustration", "illustrated", "lo-fi", "lofi", "stylized"))
    is_realistic = any(k in scene_txt for k in (
        "photorealistic", "35mm", "dslr", "photograph", "cinema camera",
        "waterfall", "fireplace", "hearth", "cabin", "forest", "stream", "river", "temple",
    ))
    if not is_illustrated or is_realistic:
        idea["halo_style"] = "none"
    idea["description"] = format_youtube_description(idea)
    return idea


if __name__ == "__main__":
    raw_keys = os.environ.get("GROQ_API_KEYS") or os.environ.get("GROQ_API_KEY", "")
    keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
    if not keys:
        raise SystemExit("No GROQ_API_KEY or GROQ_API_KEYS provided.")

    creds = get_yt_credentials()
    recent_titles, winners = fetch_recent_titles_and_winners(creds)
    print(f"[brain] Loaded {len(recent_titles)} recent titles and {len(winners)} analytics winners.")

    idea = None
    last_err = None
    for idx, key in enumerate(keys, 1):
        try:
            idea = generate_idea(key, recent_titles, winners)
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
                "playlist_name", "audio_profile", "halo_style", "halo_color",
            ]:
                if k == "duration" and os.environ.get("JOB_DURATION"):
                    continue
                val = str(idea.get(k, "")).strip()
                if not val:
                    continue
                if "\n" in val:
                    delim = f"EOF_{k.upper()}"
                    f.write(f"JOB_{k.upper()}<<{delim}\n{val}\n{delim}\n")
                else:
                    f.write(f"JOB_{k.upper()}={val}\n")
    print(json.dumps(idea, indent=2))
