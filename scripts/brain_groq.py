"""Smart Groq AI Brain: High-Traffic Channel Intelligence Analyzer + YouTube Suggest SEO + Bulletproof Metadata Sanitizer."""

import json
import os
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

try:
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
except ImportError:
    Credentials = Any  # type: ignore[misc,assignment]
    build = None  # type: ignore[assignment]


DEFAULT_PLAYLISTS = [
    "Deep Sleep & Delta Waves",
    "Back to Sleep",
    "Alpha Focus & Study",
    "Healing Frequencies (432Hz & 528Hz)",
    "SLEEP SOUNDS",
]

DEFAULT_NEON_PALETTES = ["#5CE1E6", "#E056FD", "#FFB84D", "#6EE7B7", "#A78BFA"]


def sanitize_title(raw_title: str, max_len: int = 92) -> str:
    """Remove escaped newlines, markdown markers, and invalid angle brackets from YouTube titles."""
    t = str(raw_title or "")
    for pat in ("\\\\r\\\\n", "\\r\\n", "\\\\n", "\\n", "/n", "\r\n", "\r", "\n", "\t"):
        t = t.replace(pat, " ")
    t = t.replace("**", "").replace("__", "").replace("<", "").replace(">", "")
    t = re.sub(r"\s{2,}", " ", t).strip()
    if len(t) > max_len:
        t = t[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return t or "Deep Sleep Music [3.2Hz Delta Waves]"


def sanitize_tags(raw_tags: str, title: str = "", freq: str = "", max_chars: int = 465) -> list[str]:
    """Normalize, deduplicate, and strip invalid characters from comma-separated YouTube tags."""
    txt = str(raw_tags or "")
    for pat in ("\\\\n", "\\n", "/n", "\r\n", "\r", "\n"):
        txt = txt.replace(pat, ",")
    txt = txt.replace("#", "").replace("<", "").replace(">", "").replace('"', "").replace("**", "")
    seed_defaults = [
        "sleep music", "deep sleep music", "binaural beats", "delta waves",
        "insomnia relief", "fall asleep fast", "8 hours sleep music", "ambient sleep music",
    ]
    if freq:
        seed_defaults.insert(1, f"{freq.lower().replace(' ', '')} sleep music")
    candidates = [p.strip() for p in txt.split(",") if p.strip()] + seed_defaults
    tags_list: list[str] = []
    seen: set[str] = set()
    total_chars = 0
    for item in candidates:
        clean = re.sub(r"\s{2,}", " ", item).strip(" .;-_")
        low = clean.lower()
        if not clean or len(clean) < 2 or len(clean) > 60 or low in seen:
            continue
        add_len = len(clean) + (2 if " " in clean else 0) + 1
        if total_chars + add_len > max_chars:
            continue
        tags_list.append(clean)
        seen.add(low)
        total_chars += add_len
    return tags_list


def _clean_plain_text(text: str) -> str:
    """Decode accidental escaped newlines (/n or \\n) and strip markdown formatting artifacts."""
    out = str(text or "")
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    out = out.replace("\\\\n", "\n").replace("\\n", "\n")
    out = re.sub(r"(?:^|\s)/n(?=\s|$)", "\n", out)
    out = re.sub(r"/n", "\n", out)
    out = re.sub(r"^#{1,6}\s*", "", out, flags=re.MULTILINE)
    out = out.replace("**", "").replace("__", "").replace("`", "")
    out = out.replace("<", "").replace(">", "")
    out = re.sub(r"[ \t]+\n", "\n", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def get_yt_credentials() -> Credentials | None:
    """Build OAuth2 credentials if YouTube secrets are available."""
    cid = os.environ.get("YT_CLIENT_ID")
    csec = os.environ.get("YT_CLIENT_SECRET")
    rtok = os.environ.get("YT_REFRESH_TOKEN")
    if not (cid and csec and rtok) or build is None:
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


def _extract_topic_signals(title: str) -> list[str]:
    low = title.lower()
    buckets = []
    for name, keys in [
        ("focus_gamma_alpha", ("10hz", "10 hz", "40hz", "40 hz", "alpha", "gamma", "focus", "study", "concentration", "flow")),
        ("zen_rain_528", ("zen", "528hz", "528 hz", "rain", "thunder", "storm", "drizzle", "temple")),
        ("aurora_cosmic", ("aurora", "cosmic", "nebula", "starry", "stars", "galaxy", "moon", "arctic")),
        ("fireflies_forest", ("firefly", "fireflies", "forest", "bioluminescent", "lavender", "meadow")),
        ("cozy_cabin", ("cabin", "fireplace", "bedroom", "autumn", "winter", "cozy")),
        ("ocean_water", ("ocean", "lake", "waterfall", "river", "sea", "boat")),
        ("back_to_sleep", ("back to sleep", "fall asleep fast", "stop overthinking", "insomnia")),
        ("healing_solfeggio", ("432hz", "432 hz", "528hz", "528 hz", "healing")),
        ("delta_theta", ("delta", "theta", "3hz", "3.2hz", "4hz", "6hz")),
    ]:
        if any(k in low for k in keys):
            buckets.append(name)
    return buckets or ["general_ambient"]


def analyze_channel_intelligence(creds: Credentials | None) -> dict:
    """Deep YouTube Data API v3 + Analytics v2 analyzer: views, watch-time, traffic sources, search terms, playlists & hooks."""
    intel: dict = {
        "recent_titles": [],
        "winners_watch_time": [],
        "winners_by_views": [],
        "avoid_low_traffic": [],
        "traffic_sources": [],
        "top_search_queries": [],
        "winning_patterns": [],
        "existing_playlists": list(DEFAULT_PLAYLISTS),
    }
    if not creds or build is None:
        return intel

    try:
        yt = build("youtube", "v3", credentials=creds)
        ch = yt.channels().list(part="contentDetails,statistics", mine=True).execute()
        uploads_id = ch["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]

        # 1. Paginate up to 100 recent channel videos & fetch live statistics + privacy
        video_ids: list[str] = []
        title_by_id: dict[str, str] = {}
        next_page = None
        for _ in range(2):
            pl = yt.playlistItems().list(
                part="snippet", playlistId=uploads_id, maxResults=50, pageToken=next_page
            ).execute()
            for item in pl.get("items", []):
                vid = item["snippet"]["resourceId"]["videoId"]
                t = item["snippet"]["title"]
                intel["recent_titles"].append(t)
                title_by_id[vid] = t
                video_ids.append(vid)
            next_page = pl.get("nextPageToken")
            if not next_page:
                break

        video_stats: list[dict] = []
        for idx in range(0, len(video_ids), 50):
            chunk = video_ids[idx : idx + 50]
            vresp = yt.videos().list(part="snippet,statistics,status", id=",".join(chunk)).execute()
            for v in vresp.get("items", []):
                vid = v["id"]
                sn = v.get("snippet", {})
                st = v.get("statistics", {})
                privacy = v.get("status", {}).get("privacyStatus", "unknown")
                views = int(st.get("viewCount", 0) or 0)
                likes = int(st.get("likeCount", 0) or 0)
                if privacy == "public":
                    video_stats.append({
                        "video_id": vid,
                        "title": sn.get("title", title_by_id.get(vid, vid)),
                        "views": views,
                        "likes": likes,
                        "tags": sn.get("tags", [])[:8],
                    })

        if video_stats:
            by_views = sorted(video_stats, key=lambda x: x["views"], reverse=True)
            intel["winners_by_views"] = by_views[:8]
            if len(by_views) >= 6:
                intel["avoid_low_traffic"] = [v["title"] for v in by_views[-4:]]

            topic_views: dict[str, list[int]] = defaultdict(list)
            for v in video_stats:
                for sig in _extract_topic_signals(v["title"]):
                    topic_views[sig].append(v["views"])
            ranked = sorted(
                ((sig, int(sum(vs) / len(vs)), len(vs)) for sig, vs in topic_views.items()),
                key=lambda item: item[1],
                reverse=True,
            )
            intel["winning_patterns"] = [
                {"cluster": sig, "avg_views": avg_v, "videos": cnt} for sig, avg_v, cnt in ranked[:5]
            ]

        # 2. Discover channel's active ambient playlists cleanly (ignore duplicate/legacy non-sleep playlists)
        try:
            pls = yt.playlists().list(part="snippet", mine=True, maxResults=50).execute()
            ignored = ("bensound", "silent partner", "dance &", "r&b", "chakras", "free binaural", "alpha waves &", "ambient healing")
            names = [
                it["snippet"]["title"].strip()
                for it in pls.get("items", [])
                if it.get("snippet", {}).get("title") and not any(bad in it["snippet"]["title"].lower() for bad in ignored)
            ]
            if names:
                merged = list(dict.fromkeys(DEFAULT_PLAYLISTS + names))
                intel["existing_playlists"] = merged[:10]
        except Exception as exc:
            print(f"[analyzer] Playlist lookup note: {exc}")

        # 2b. Live @SleepTube hit inspiration (patterns & frequencies ONLY — never clone titles!)
        try:
            st_ch = yt.channels().list(forHandle="@SleepTube", part="contentDetails").execute()
            st_items = st_ch.get("items", [])
            if st_items:
                st_up = st_items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
                st_pl = yt.playlistItems().list(part="snippet", playlistId=st_up, maxResults=20).execute()
                st_ids = [it["snippet"]["resourceId"]["videoId"] for it in st_pl.get("items", [])]
                if st_ids:
                    st_vs = yt.videos().list(part="snippet,statistics", id=",".join(st_ids[:20])).execute()
                    st_ranked = sorted(
                        [
                            {"title": v["snippet"]["title"], "views": int(v.get("statistics", {}).get("viewCount", 0) or 0)}
                            for v in st_vs.get("items", [])
                        ],
                        key=lambda x: x["views"],
                        reverse=True,
                    )
                    intel["competitor_inspirations"] = st_ranked[:6]
        except Exception:
            pass

        # 3. YouTube Analytics API v2: watch-time winners, traffic sources & search queries
        try:
            yta = build("youtubeAnalytics", "v2", credentials=creds)
            end = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            start = (datetime.now(timezone.utc) - timedelta(days=90)).strftime("%Y-%m-%d")
            rep = yta.reports().query(
                ids="channel==MINE",
                startDate=start,
                endDate=end,
                metrics="views,estimatedMinutesWatched,averageViewDuration,subscribersGained",
                dimensions="video",
                sort="-estimatedMinutesWatched",
                maxResults=12,
            ).execute()
            for row in rep.get("rows", []):
                vid_id, views, mins, avg_dur, subs = row
                intel["winners_watch_time"].append({
                    "title": title_by_id.get(vid_id, vid_id),
                    "views": views,
                    "watch_minutes": mins,
                    "avg_sec": avg_dur,
                    "subs_gained": subs,
                })

            src_rep = yta.reports().query(
                ids="channel==MINE",
                startDate=start,
                endDate=end,
                metrics="views,estimatedMinutesWatched",
                dimensions="insightTrafficSourceType",
                sort="-views",
                maxResults=8,
            ).execute()
            for row in src_rep.get("rows", []):
                intel["traffic_sources"].append({"source": row[0], "views": row[1], "watch_minutes": row[2]})

            try:
                q_rep = yta.reports().query(
                    ids="channel==MINE",
                    startDate=start,
                    endDate=end,
                    metrics="views,estimatedMinutesWatched",
                    dimensions="insightTrafficSourceDetail",
                    filters="insightTrafficSourceType==YT_SEARCH",
                    sort="-views",
                    maxResults=10,
                ).execute()
                intel["top_search_queries"] = [
                    {"query": r[0], "views": r[1]} for r in q_rep.get("rows", []) if r and r[0]
                ]
            except Exception:
                pass
        except Exception as exc:
            print(f"[analyzer] Analytics detail note: {exc}")
    except Exception as exc:
        print(f"[analyzer] Channel history note: {exc}")
    return intel


def fetch_recent_titles_and_winners(creds: Credentials | None) -> tuple[list[str], list[dict]]:
    """Backward-compatible wrapper returning (recent_titles, winners_watch_time)."""
    intel = analyze_channel_intelligence(creds)
    return intel["recent_titles"], intel["winners_watch_time"] or intel["winners_by_views"]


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
    """Guarantee a clean, multi-section SleepTube-style formatted YouTube description with zero escaped newlines or markdown."""
    raw = _clean_plain_text(str(idea.get("description", "")))
    freq = sanitize_title(str(idea.get("frequencies", "3.2 Hz")), max_len=40)
    title = sanitize_title(str(idea.get("title", "Deep Sleep Music")))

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
    paras = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
    if len(paras) <= 1 and len(body) > 220:
        sentences = re.split(r"(?<=[.!?])\s+", body)
        mid = max(1, len(sentences) // 2)
        paras = [" ".join(sentences[:mid]), " ".join(sentences[mid:])]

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
    skip_headings = ("how to listen", "chapters", "about this session", "disclaimer")
    for p in paras:
        lines = [
            ln.strip()
            for ln in p.splitlines()
            if not re.match(r"^\d{1,2}:\d{2}:\d{2}\b", ln.strip())
            and not any(h in ln.lower() for h in skip_headings)
        ]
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
    return _clean_plain_text("\n\n".join(sections))[:4900]


def generate_idea(api_key: str, intel_or_titles: dict | list[str], winners: list[dict] | None = None) -> dict:
    """Call Groq openai/gpt-oss-120b with full Channel Traffic Intelligence + Live YouTube Trends."""
    if isinstance(intel_or_titles, list):
        intel = {
            "recent_titles": intel_or_titles,
            "winners_watch_time": winners or [],
            "winners_by_views": [],
            "avoid_low_traffic": [],
            "traffic_sources": [],
            "top_search_queries": [],
            "winning_patterns": [],
            "existing_playlists": list(DEFAULT_PLAYLISTS),
        }
    else:
        intel = intel_or_titles

    seeds = [
        "40 hz study music gamma binaural beats deep focus concentration",
        "10hz alpha waves forest stream calm study focus music",
        "zen rain 528hz temple deep sleep binaural beats",
        "sleepy special soothing gold 3hz delta brain waves sleep music",
        "back to sleep fall asleep fast arctic glow delta binaural beats",
        "insomnia healing delta 3hz autumn rain thunder sleep music",
        "theta dreamscape 5hz 6hz lucid dreaming sleep binaural beats",
        "starry night ocean horizon delta waves 8 hours sleep music",
        "cozy winter cabin fireplace embers sleep music 3.2hz",
        "432hz deep healing cosmic horizon sleep music",
        "stop overthinking deep chill insomnia relief 3hz delta",
    ]
    cluster_to_seed = {
        "focus_gamma_alpha": "40 hz gamma study focus 10hz alpha waves binaural beats",
        "zen_rain_528": "zen rain 528hz thunder deep sleep binaural beats",
        "aurora_cosmic": "arctic glow delta waves midnight aurora deep sleep",
        "fireflies_forest": "enchanted meadow lavender horizon 3hz delta sleep music",
        "cozy_cabin": "cozy hearth cabin embers winter sleep music",
        "ocean_water": "starry night ocean sunset ripples delta sleep music",
        "back_to_sleep": "fall asleep fast stop overthinking binaural beats",
        "healing_solfeggio": "432hz 528hz deep healing sleep music",
    }
    # Self-discovering live trend queries across diverse stems + winning frequency angles
    chosen_seeds = random.sample(seeds, k=2)
    auto_bases = ["sleep music ", "binaural beats ", "40hz focus ", "theta waves ", "rain sounds for ", "528hz ", "deep nervous system "]
    auto_letter = random.choice("abcdefhlmnoprstw")
    chosen_seeds.append(f"{random.choice(auto_bases)}{auto_letter}")
    top_clusters = intel.get("winning_patterns") or []
    if top_clusters:
        cl_seed = cluster_to_seed.get(top_clusters[0].get("cluster", ""))
        if cl_seed:
            chosen_seeds.append(cl_seed)
    else:
        chosen_seeds.append(random.choice(seeds))

    trends: list[str] = []
    for sd in chosen_seeds:
        trends.extend(fetch_youtube_trends(sd))
    trends = list(dict.fromkeys(trends))[:20]

    playlists_str = ", ".join(repr(p) for p in intel.get("existing_playlists", DEFAULT_PLAYLISTS)[:10])

    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "openai/gpt-oss-120b",
            "temperature": 0.90,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": "You are a data-driven YouTube Sleep & Ambient strategist (for Filmstock HD). Invent 100% original titles, scenes, and descriptions — NEVER copy titles or descriptions verbatim from any competitor or previous upload. Output ONLY valid JSON without markdown stars ** or literal /n.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Autonomous Search Explorations: {json.dumps(chosen_seeds)}. Live YouTube Search trends: {json.dumps(trends)}.\n"
                        f"Niche viral mechanics from @SleepTube (STUDY frequencies/hooks like 40Hz focus, 528Hz rain, thunder+delta — NEVER copy their exact titles!): {json.dumps(intel.get('competitor_inspirations', [])[:6])}.\n"
                        f"Channel winning topic clusters (highest avg views — PRIORITIZE these styles with fresh twists): {json.dumps(top_clusters)}.\n"
                        f"Top traffic videos by views: {json.dumps(intel.get('winners_by_views', [])[:5])}.\n"
                        f"Top retention videos by watch-time: {json.dumps(intel.get('winners_watch_time', [])[:5])}.\n"
                        f"Traffic sources: {json.dumps(intel.get('traffic_sources', [])[:5])}. Search queries driving traffic: {json.dumps(intel.get('top_search_queries', [])[:8])}.\n"
                        f"Lower-traffic topics to avoid repeating: {json.dumps(intel.get('avoid_low_traffic', [])[:4])}.\n"
                        f"Already published/queued titles (DO NOT repeat, clone, or closely paraphrase): {json.dumps(intel.get('recent_titles', [])[:45])}.\n\n"
                        "INVENT ONE genuinely fresh, high-traffic, high-CTR 8-hour video concept (explore diverse ideas beyond stock clichés—e.g. 40Hz Gamma deep focus library, zen rain bamboo courtyard, train cabin through alpine snowstorm, deep nervous-system cortisol reset, lucid dreaming bioluminescent cove, misty redwoods 528Hz, aurora fjord, etc.) and return strict JSON with keys:\n"
                        "title (ORIGINAL high-CTR title <= 82 chars, NOT copied from SleepTube or earlier uploads; use clear benefit + frequency + fresh poetic quoted theme + 1-2 tasteful emojis),\n"
                        "duration ('8h'),\n"
                        "frequencies (e.g. '3.2 Hz' or '4 Hz' or '6 Hz' or '10 Hz' or '40 Hz' or '432 Hz' or '528 Hz'),\n"
                        f"playlist_name (pick ONE best matching existing channel playlist from: {playlists_str}),\n"
                        "thumb_text (2-4 punchy words, e.g. '3.2Hz Cosmic Sleep' or '40Hz Deep Focus'),\n"
                        "thumb_subtitle (2-4 words or empty string, e.g. '8 Hours Deep Sleep'),\n"
                        "halo_style (use 'none' ONLY for indoor cozy scenes like fireplace cabins or rainy car windshields; use 'single_pulse' or 'double_halo' for SleepTube twilight landscapes, starry lakes, mountains, clouds, lavender hills, or ocean horizons),\n"
                        "halo_color (STRICT VARIETY RULE: rotate colors across runs — never repeat Lavender/Violet two videos in a row! Pick the best match from: '#FFB84D' Golden Sunset/Amber, '#5CE1E6' Arctic Cyan/Aurora, '#6EE7B7' Forest Emerald Night, '#E056FD' Twilight Lavender/Magenta, '#818CF8' Deep Midnight Indigo, '#FF7A59' Cozy Hearth Amber),\n"
                        "image_prompt (UNCLUTTERED SLEEPTUBE 16:9 SCENE BRIEF: depict ONE serene, balanced natural landscape or cozy window view matching halo_color—such as drifting twilight clouds over silhouette mountains, calm forest lake horizon, rainy cabin window looking out into mist, starry ocean cove, or blooming lavender hills at dusk. STRICT PURITY: NEVER include glowing circles/rings, floating particle blobs, people, animals, faces, text, or random props inside the prompt because clean motion VFX and the breathing circle are added separately in post-production),\n"
                        "video_prompt (slow, calm, continuous natural ambient motion—drifting clouds, shimmering lake ripples, floating fireflies, soft rainfall, or aurora ribbons),\n"
                        "audio_profile (pick ONE matching acoustic world: 'deep_sleep', 'cozy_warm', 'rainy_chill', 'lucid_dream', or 'healing_zen'),\n"
                        "music_prompt (lush warm ambient sleep pad prompt),\n"
                        "nature_prompt (matching ambience cues e.g. 'midnight moonlit lake fireflies', 'gentle rain distant thunder', 'ocean waves calm', 'warm fireplace embers'),\n"
                        "description (clean 2-paragraph SEO hook + ear-fatigue-free listening note + 8h chapters + wellness note in PLAIN TEXT with real newlines, ZERO ** bold stars, ZERO literal /n),\n"
                        "tags (22-26 comma-separated SleepTube-style high-search-volume SEO tags with ZERO hashtags # and total <= 450 chars)."
                    ),
                },
            ],
        },
        timeout=45,
    )
    resp.raise_for_status()
    idea = json.loads(resp.json()["choices"][0]["message"]["content"])

    # Normalize & harden every metadata field cleanly
    idea["title"] = sanitize_title(idea.get("title", ""))
    idea["thumb_text"] = sanitize_title(idea.get("thumb_text", "3.2Hz Deep Sleep"), max_len=40)
    idea["thumb_subtitle"] = sanitize_title(idea.get("thumb_subtitle", ""), max_len=48)
    idea["tags"] = ", ".join(sanitize_tags(idea.get("tags", ""), title=idea["title"], freq=str(idea.get("frequencies", ""))))

    # Enable SleepTube breathing halo + neon wash on dreamy/night/aurora/firefly/lavender/sky scenes; keep off on indoor rain/cabin/fireplace/waterfall
    scene_txt = f"{idea.get('title', '')} {idea.get('image_prompt', '')}".lower()
    is_indoor_or_close = any(k in scene_txt for k in ("fireplace", "hearth", "cabin", "car", "windshield", "waterfall", "bedroom", "indoor", "study desk"))
    if is_indoor_or_close:
        idea["halo_style"] = "none"
    elif idea.get("halo_style") not in ("single_pulse", "double_halo"):
        idea["halo_style"] = random.choice(["single_pulse", "double_halo"])
    if not str(idea.get("halo_color", "")).strip().startswith("#"):
        idea["halo_color"] = random.choice(DEFAULT_NEON_PALETTES)

    idea["description"] = format_youtube_description(idea)
    return idea


if __name__ == "__main__":
    raw_keys = os.environ.get("GROQ_API_KEYS") or os.environ.get("GROQ_API_KEY", "")
    keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
    if not keys:
        raise SystemExit("No GROQ_API_KEY or GROQ_API_KEYS provided.")

    creds = get_yt_credentials()
    intel = analyze_channel_intelligence(creds)
    print(
        f"[analyzer] Loaded {len(intel['recent_titles'])} titles | "
        f"top_clusters={intel['winning_patterns'][:3]} | "
        f"sources={intel['traffic_sources'][:3]} | "
        f"playlists={len(intel['existing_playlists'])}"
    )

    idea = None
    last_err = None
    for idx, key in enumerate(keys, 1):
        try:
            idea = generate_idea(key, intel)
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
