"""YouTube Data API v3 resumable uploader, thumbnail setter, and Google Sheet callback."""

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

try:
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload
except ImportError:
    Credentials = build = MediaFileUpload = None  # type: ignore[assignment]


def get_youtube_client():
    """Authenticate YouTube Data API v3 using OAuth2 refresh token from environment."""
    if Credentials is None or build is None:
        raise RuntimeError("google-api-python-client / google-auth is required for YouTube uploads.")
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YT_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_CLIENT_ID"],
        client_secret=os.environ["YT_CLIENT_SECRET"],
        scopes=[
            "https://www.googleapis.com/auth/youtube.upload",
            "https://www.googleapis.com/auth/youtube",
        ],
    )
    return build("youtube", "v3", credentials=creds)


def notify_sheet(row_id: str, video_id: str, publish_at: str) -> None:
    """Notify Google Apps Script Web App to mark the row SCHEDULED (optional)."""
    webhook = os.environ.get("SHEET_WEBHOOK_URL")
    if not webhook or not row_id:
        return
    try:
        resp = requests.post(
            webhook,
            json={"row_id": row_id, "video_id": video_id, "publish_at": publish_at, "status": "SCHEDULED"},
            timeout=20,
        )
        print(f"[sheet] Callback status: {resp.status_code}")
    except Exception as exc:
        print(f"[sheet] Callback warning: {exc}")


CANONICAL_PLAYLIST_ALIASES = {
    "deep sleep": "Deep Sleep & Delta Waves",
    "deepest sleep & insomnia relief": "Deep Sleep & Delta Waves",
    "dream waves (theta & delta)": "Deep Sleep & Delta Waves",
    "back to sleep": "Back to Sleep",
    "alpha focus & study": "Alpha Focus & Study",
    "alpha waves & binaural beats": "Alpha Focus & Study",
    "focus flow": "Alpha Focus & Study",
    "40hz gamma focus": "Alpha Focus & Study",
    "healing frequencies (432hz & 528hz)": "Healing Frequencies (432Hz & 528Hz)",
    "ambient healing sleep music": "Healing Frequencies (432Hz & 528Hz)",
    "rainy days & storm ambience": "SLEEP SOUNDS",
    "sleep sounds": "SLEEP SOUNDS",
}


def resolve_playlist_target(playlist_title: str) -> str:
    """Map near-duplicate playlist names to canonical existing @filmstockhd playlists."""
    clean = " ".join((playlist_title or "").split()).strip()
    if not clean:
        return ""
    low = clean.lower()
    if low in CANONICAL_PLAYLIST_ALIASES:
        return CANONICAL_PLAYLIST_ALIASES[low]
    if "432" in low or "528" in low or "healing" in low:
        return "Healing Frequencies (432Hz & 528Hz)"
    if "alpha" in low or "gamma" in low or "focus" in low or "study" in low:
        return "Alpha Focus & Study"
    if "rain" in low or "storm" in low or "thunder" in low or "sound" in low:
        return "SLEEP SOUNDS"
    if "back to sleep" in low or "overthinking" in low:
        return "Back to Sleep"
    if "delta" in low or "theta" in low or "insomnia" in low or "deep sleep" in low:
        return "Deep Sleep & Delta Waves"
    return clean


def _normalize_pl_key(name: str) -> str:
    return "".join(ch for ch in (name or "").lower() if ch.isalnum() or ch == " ").strip()


def get_or_create_playlist(youtube, playlist_title: str) -> tuple[str | None, str]:
    """Paginate ALL existing playlists and match exact/canonical aliases cleanly without duplicates."""
    canonical = resolve_playlist_target(playlist_title)
    if not canonical:
        return None, ""
    target_low = canonical.lower()
    target_norm = _normalize_pl_key(canonical)

    existing: list[tuple[str, str]] = []
    page_tok = None
    while True:
        resp = youtube.playlists().list(
            part="snippet", mine=True, maxResults=50, pageToken=page_tok
        ).execute()
        for item in resp.get("items", []):
            existing.append((item["id"], item["snippet"]["title"].strip()))
        page_tok = resp.get("nextPageToken")
        if not page_tok:
            break

    # 1. Exact lowercase match
    for pid, pname in existing:
        if pname.lower() == target_low:
            return pid, pname
    # 2. Normalized alphanumeric match (ignores emojis/punctuation differences)
    for pid, pname in existing:
        if _normalize_pl_key(pname) == target_norm:
            return pid, pname
    # 3. Canonical keyword fallback into existing @filmstockhd playlists
    for pid, pname in existing:
        if resolve_playlist_target(pname).lower() == target_low:
            return pid, pname

    created = youtube.playlists().insert(
        part="snippet,status",
        body={
            "snippet": {
                "title": canonical[:150],
                "description": f"Curated {canonical} collection by Filmstock HD.",
            },
            "status": {"privacyStatus": "public"},
        },
    ).execute()
    print(f"[youtube] Created new playlist: {canonical} ({created['id']})")
    return created["id"], canonical


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--thumbnail", default="")
    parser.add_argument("--title", required=True)
    parser.add_argument("--description", default="")
    parser.add_argument("--tags", default="sleep music,binaural beats,deep sleep,healing frequencies")
    parser.add_argument("--playlist", default="")
    parser.add_argument("--schedule-hours", type=int, default=48)
    parser.add_argument("--privacy-mode", choices=["scheduled", "private"], default="scheduled")
    parser.add_argument("--is-short", action="store_true")
    parser.add_argument("--related-video-id", default="")
    parser.add_argument("--out-id-file", default="")
    parser.add_argument("--row-id", default="")
    args = parser.parse_args()

    try:
        from brain_groq import format_youtube_description, sanitize_tags, sanitize_title
        clean_title = sanitize_title(args.title, max_len=95)
        if args.is_short and "#shorts" not in clean_title.lower():
            clean_title = sanitize_title(f"{clean_title[:84]} #Shorts", max_len=95)
        if args.is_short:
            main_link = f"https://www.youtube.com/watch?v={args.related_video_id}" if args.related_video_id.strip() else "https://www.youtube.com/@filmstockhd"
            clean_desc = (
                f"Full 8-Hour Sleep & Relaxation Session: {main_link}\n\n"
                "Listen with headphones on for full stereo binaural beats, or softly on speakers.\n\n"
                "#Shorts #SleepMusic #BinauralBeats #DeepSleep #DeltaWaves #FilmstockHD"
            )
            tags_list = sanitize_tags(f"shorts,youtube shorts,sleep shorts,{args.tags}", title=clean_title)
        else:
            clean_desc = format_youtube_description({"title": clean_title, "description": args.description})
            tags_list = sanitize_tags(args.tags, title=clean_title)
    except Exception:
        clean_title = str(args.title).replace("\\n", " ").replace("/n", " ").replace("\n", " ").strip()[:100]
        clean_desc = str(args.description).replace("\\\\n", "\n").replace("\\n", "\n").replace("/n", "\n").replace("**", "").strip()[:4900]
        tags_list = [t.strip().lstrip("#") for t in str(args.tags).replace("\n", ",").split(",") if t.strip()][:28]

    youtube = get_youtube_client()
    publish_at = (
        datetime.now(timezone.utc) + timedelta(hours=args.schedule_hours)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")

    print(f"[youtube] Applying {len(tags_list)} tags | Short={args.is_short} | Playlist='{args.playlist}' | Privacy={args.privacy_mode}")

    status_body: dict = {
        "privacyStatus": "private",
        "selfDeclaredMadeForKids": False,
        "containsSyntheticMedia": True,
    }
    if args.privacy_mode == "scheduled":
        status_body["publishAt"] = publish_at

    body = {
        "snippet": {
            "title": clean_title,
            "description": clean_desc,
            "tags": tags_list,
            "categoryId": "10",  # Music
        },
        "status": status_body,
    }

    def _run_insert(upload_body: dict) -> dict:
        media = MediaFileUpload(args.video, chunksize=8 * 1024 * 1024, resumable=True)
        request = youtube.videos().insert(part="snippet,status", body=upload_body, media_body=media)
        resp = None
        while resp is None:
            status, resp = request.next_chunk()
            if status:
                print(f"[youtube] Upload: {int(status.progress() * 100)}%")
        return resp

    try:
        response = _run_insert(body)
    except Exception as exc:
        if "containsSyntheticMedia" in body.get("status", {}) and "synthetic" in str(exc).lower():
            print("[youtube] Retrying upload without containsSyntheticMedia field...")
            body["status"].pop("containsSyntheticMedia", None)
            response = _run_insert(body)
        else:
            raise

    video_id = response["id"]
    print(f"[youtube] Uploaded ID={video_id} | Privacy={args.privacy_mode} | Scheduled={publish_at if args.privacy_mode == 'scheduled' else 'MANUAL_HOLD'}")
    print(f"[youtube] Copyright/Checks review link: https://studio.youtube.com/video/{video_id}/copyright")
    if args.out_id_file:
        Path(args.out_id_file).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_id_file).write_text(video_id, encoding="utf-8")

    if not args.is_short and args.thumbnail and Path(args.thumbnail).exists():
        youtube.thumbnails().set(
            videoId=video_id,
            media_body=MediaFileUpload(args.thumbnail),
        ).execute()
        print("[youtube] Thumbnail set.")

    if not args.is_short and args.playlist.strip():
        try:
            pl_id, matched_name = get_or_create_playlist(youtube, args.playlist)
            if pl_id:
                dup = youtube.playlistItems().list(part="id", playlistId=pl_id, videoId=video_id, maxResults=1).execute()
                if dup.get("items"):
                    print(f"[youtube] Video already inside playlist '{matched_name}', skipping duplicate add.")
                else:
                    youtube.playlistItems().insert(
                        part="snippet",
                        body={
                            "snippet": {
                                "playlistId": pl_id,
                                "resourceId": {"kind": "youtube#video", "videoId": video_id},
                            }
                        },
                    ).execute()
                    print(f"[youtube] Added cleanly to playlist: {matched_name}")
        except Exception as exc:
            print(f"[youtube] Playlist warning: {exc}")

    if not args.is_short:
        notify_sheet(args.row_id, video_id, publish_at)
    print(json.dumps({"video_id": video_id, "publish_at": publish_at, "is_short": args.is_short}))


if __name__ == "__main__":
    main()
