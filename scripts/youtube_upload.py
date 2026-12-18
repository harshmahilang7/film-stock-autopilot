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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--thumbnail", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--description", required=True)
    parser.add_argument("--tags", default="sleep music,binaural beats,deep sleep,healing frequencies")
    parser.add_argument("--schedule-hours", type=int, default=48)
    parser.add_argument("--row-id", default="")
    args = parser.parse_args()

    youtube = get_youtube_client()
    publish_at = (
        datetime.now(timezone.utc) + timedelta(hours=args.schedule_hours)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")

    tags_list = [t.strip() for t in args.tags.split(",") if t.strip()][:25]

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
        },
    }

    media = MediaFileUpload(args.video, chunksize=8 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"[youtube] Upload: {int(status.progress() * 100)}%")

    video_id = response["id"]
    print(f"[youtube] Uploaded ID={video_id} | Scheduled={publish_at}")

    if Path(args.thumbnail).exists():
        youtube.thumbnails().set(
            videoId=video_id,
            media_body=MediaFileUpload(args.thumbnail),
        ).execute()
        print("[youtube] Thumbnail set.")

    notify_sheet(args.row_id, video_id, publish_at)
    print(json.dumps({"video_id": video_id, "publish_at": publish_at}))


if __name__ == "__main__":
    main()
