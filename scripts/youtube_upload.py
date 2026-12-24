"""YouTube Data API v3 resumable uploader, thumbnail setter, and Google Sheet callback."""

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload


def get_youtube_client():
    """Authenticate YouTube Data API v3 using OAuth2 refresh token from environment."""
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


def get_or_create_playlist(youtube, playlist_title: str) -> str | None:
    """Find an existing playlist by title or create it automatically."""
    if not playlist_title.strip():
        return None
    target = playlist_title.strip().lower()
    resp = youtube.playlists().list(part="snippet", mine=True, maxResults=50).execute()
    for item in resp.get("items", []):
        if item["snippet"]["title"].strip().lower() == target:
            return item["id"]
    created = youtube.playlists().insert(
        part="snippet,status",
        body={
            "snippet": {
                "title": playlist_title.strip()[:150],
                "description": f"Curated {playlist_title.strip()} collection by Filmstock HD.",
            },
            "status": {"privacyStatus": "public"},
        },
    ).execute()
    print(f"[youtube] Created new playlist: {playlist_title} ({created['id']})")
    return created["id"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--thumbnail", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--description", required=True)
    parser.add_argument("--tags", default="sleep music,binaural beats,deep sleep,healing frequencies")
    parser.add_argument("--playlist", default="")
    parser.add_argument("--schedule-hours", type=int, default=48)
    parser.add_argument("--row-id", default="")
    args = parser.parse_args()

    youtube = get_youtube_client()
    publish_at = (
        datetime.now(timezone.utc) + timedelta(hours=args.schedule_hours)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")

    # YouTube Data API enforces a 500-char total limit across all tags
    tags_list = []
    total_chars = 0
    for raw_tag in args.tags.split(","):
        t = raw_tag.strip()
        if not t or t.lower() in {x.lower() for x in tags_list}:
            continue
        add_len = len(t) + (2 if " " in t else 0) + 1
        if total_chars + add_len > 470:
            break
        tags_list.append(t)
        total_chars += add_len
    print(f"[youtube] Applying {len(tags_list)} tags ({total_chars} chars) | Playlist='{args.playlist}'")

    body = {
        "snippet": {
            "title": args.title[:100],
            "description": args.description[:5000],
            "tags": tags_list,
            "categoryId": "10",  # Music
        },
        "status": {
            "privacyStatus": "private",
            "publishAt": publish_at,
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": True,
        },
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
    print(f"[youtube] Uploaded ID={video_id} | Scheduled={publish_at}")

    if Path(args.thumbnail).exists():
        youtube.thumbnails().set(
            videoId=video_id,
            media_body=MediaFileUpload(args.thumbnail),
        ).execute()
        print("[youtube] Thumbnail set.")

    if args.playlist.strip():
        try:
            pl_id = get_or_create_playlist(youtube, args.playlist)
            if pl_id:
                youtube.playlistItems().insert(
                    part="snippet",
                    body={
                        "snippet": {
                            "playlistId": pl_id,
                            "resourceId": {"kind": "youtube#video", "videoId": video_id},
                        }
                    },
                ).execute()
                print(f"[youtube] Added to playlist: {args.playlist}")
        except Exception as exc:
            print(f"[youtube] Playlist warning: {exc}")

    notify_sheet(args.row_id, video_id, publish_at)
    print(json.dumps({"video_id": video_id, "publish_at": publish_at}))


if __name__ == "__main__":
    main()
