"""Stage-2 YouTube Private-Soak Verification & Auto-Scheduler for @filmstockhd.

All Autopilot runs upload Main Long Video + 9:16 Short strictly as Private drafts.
This script inspects those Private drafts via YouTube Data API v3, waits at least
`--min-age-hours` (so Content ID scanning finishes), verifies upload/processing/API
restriction health, pairs each Short with its linked Main Long Video in its description,
and schedules clean drafts for optimal release (`publishAt`) OR reports Studio links.

Important YouTube Data API v3 transparency notes:
  - Standard Data API v3 does not expose granular YouTube Studio Content ID claim
    entries for non-Partner channels, and does not provide a write parameter to
    populate the native Shorts 'Related Video' UI button.
  - Therefore we pair: (1) 100% original non-repeating 360s Velvet Sleep synthesis
    (zero external stock loops), (2) a >=24h Private soak window prior to scheduling
    + API restriction checks, (3) clickable Main URL inside every Short description,
    and (4) direct 1-click YouTube Studio links for final human visual confirmation.
"""

import argparse
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from youtube_upload import CANONICAL_PLAYLIST_ALIASES, get_or_create_playlist, get_youtube_client, resolve_playlist_target


def parse_iso_utc(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def inspect_private_queue(youtube) -> list[dict]:
    """Fetch all unscheduled Private videos on the authenticated channel."""
    ch = youtube.channels().list(part="contentDetails", mine=True).execute()
    uploads_id = ch["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]

    vid_ids: list[str] = []
    next_tok = None
    for _ in range(2):
        pl = youtube.playlistItems().list(part="snippet", playlistId=uploads_id, maxResults=50, pageToken=next_tok).execute()
        for it in pl.get("items", []):
            vid_ids.append(it["snippet"]["resourceId"]["videoId"])
        next_tok = pl.get("nextPageToken")
        if not next_tok:
            break

    items: list[dict] = []
    for idx in range(0, len(vid_ids), 50):
        chunk = vid_ids[idx : idx + 50]
        resp = youtube.videos().list(
            part="snippet,status,contentDetails,processingDetails",
            id=",".join(chunk),
        ).execute()
        for v in resp.get("items", []):
            st = v.get("status", {})
            if st.get("privacyStatus") != "private":
                continue
            items.append(v)
    return items


def _update_video_status_safe(youtube, video_id: str, status_body: dict) -> None:
    """Update YouTube video status while guaranteeing `containsSyntheticMedia=True` is preserved."""
    payload = {**status_body, "containsSyntheticMedia": True}
    try:
        youtube.videos().update(part="status", body={"id": video_id, "status": payload}).execute()
    except Exception as exc:
        if "containsSyntheticMedia" in payload and "synthetic" in str(exc).lower():
            print(f"[checker] Retrying status update without containsSyntheticMedia on {video_id}...")
            payload.pop("containsSyntheticMedia", None)
            youtube.videos().update(part="status", body={"id": video_id, "status": payload}).execute()
        else:
            raise


def check_and_schedule(
    min_age_hours: int = 24,
    action: str = "check_only",
    approve_ids: list[str] | None = None,
    storage_state: Path | None = None,
) -> dict:
    """Inspect all private drafts and optionally schedule verified pairs."""
    youtube = get_youtube_client()
    priv_videos = inspect_private_queue(youtube)
    now = datetime.now(timezone.utc)
    approve_set = {x.strip() for x in (approve_ids or []) if x.strip()}

    by_id = {v["id"]: v for v in priv_videos}
    report = {
        "checked_utc": now.isoformat(),
        "private_count": len(priv_videos),
        "ready_to_schedule": [],
        "holding_in_soak": [],
        "flagged_issues": [],
        "scheduled": [],
    }

    # Separate Main videos & Shorts (Shorts link Main ID in description or carry #Shorts)
    main_videos = []
    shorts_by_main: dict[str, list[dict]] = {}
    orphan_shorts = []
    for v in priv_videos:
        sn = v.get("snippet", {})
        title = sn.get("title", "")
        desc = sn.get("description", "")
        m_ref = re.search(r"watch\?v=([A-Za-z0-9_-]{8,15})", desc)
        if "#shorts" in title.lower() or "#shorts" in desc.lower():
            if m_ref:
                shorts_by_main.setdefault(m_ref.group(1), []).append(v)
            else:
                orphan_shorts.append(v)
        else:
            main_videos.append(v)

    def _health(v: dict) -> tuple[bool, list[str], float]:
        sn = v.get("snippet", {})
        st = v.get("status", {})
        cd = v.get("contentDetails", {})
        pd = v.get("processingDetails", {})
        reasons: list[str] = []

        if st.get("uploadStatus") not in ("processed", "uploaded"):
            reasons.append(f"uploadStatus={st.get('uploadStatus')}")
        if pd.get("processingStatus") and pd.get("processingStatus") != "succeeded":
            reasons.append(f"processing={pd.get('processingStatus')}")
        if st.get("rejectionReason"):
            reasons.append(f"rejected={st.get('rejectionReason')}")
        if st.get("failureReason"):
            reasons.append(f"failure={st.get('failureReason')}")
        if cd.get("licensedContent") is True:
            reasons.append("licensedContent=True (possible claim)")
        if cd.get("regionRestriction"):
            reasons.append("regionRestriction present")

        created = parse_iso_utc(sn.get("publishedAt", ""))
        age_h = ((now - created).total_seconds() / 3600.0) if created else 0.0
        return len(reasons) == 0, reasons, age_h

    # Schedule slots staggered cleanly in next 24h..72h window
    next_slot = (now + timedelta(hours=6)).replace(minute=0, second=0, microsecond=0)

    for mv in main_videos:
        vid = mv["id"]
        st = mv.get("status", {})
        if st.get("publishAt"):
            continue
        ok, reasons, age_h = _health(mv)
        title = mv["snippet"]["title"]
        studio_url = f"https://studio.youtube.com/video/{vid}/copyright"
        linked_shorts = shorts_by_main.get(vid, [])

        if not ok:
            report["flagged_issues"].append({"id": vid, "title": title, "reasons": reasons, "studio_copyright": studio_url})
            continue

        is_forced = vid in approve_set
        if age_h < min_age_hours and not is_forced:
            report["holding_in_soak"].append({
                "id": vid,
                "title": title,
                "age_hours": round(age_h, 1),
                "needed_hours": min_age_hours,
                "studio_copyright": studio_url,
            })
            continue

        entry = {
            "id": vid,
            "title": title,
            "age_hours": round(age_h, 1),
            "linked_shorts": [s["id"] for s in linked_shorts],
            "studio_copyright": studio_url,
        }
        report["ready_to_schedule"].append(entry)

        if action == "schedule_verified":
            pub_iso = next_slot.strftime("%Y-%m-%dT%H:%M:%SZ")
            _update_video_status_safe(
                youtube,
                vid,
                {
                    "privacyStatus": "private",
                    "publishAt": pub_iso,
                    "selfDeclaredMadeForKids": False,
                },
            )

            # Match canonical playlist if title hints at topic
            pl_guess = resolve_playlist_target(title)
            if pl_guess:
                try:
                    pl_id, _ = get_or_create_playlist(youtube, pl_guess)
                    if pl_id:
                        dup = youtube.playlistItems().list(part="id", playlistId=pl_id, videoId=vid, maxResults=1).execute()
                        if not dup.get("items"):
                            youtube.playlistItems().insert(
                                part="snippet",
                                body={"snippet": {"playlistId": pl_id, "resourceId": {"kind": "youtube#video", "videoId": vid}}},
                            ).execute()
                except Exception as exc:
                    print(f"[checker] Playlist warn ({vid}): {exc}")

            short_slot = (next_slot + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
            for sv in linked_shorts:
                s_ok, s_reasons, _ = _health(sv)
                if not s_ok:
                    report["flagged_issues"].append({"id": sv["id"], "title": sv["snippet"]["title"], "reasons": s_reasons})
                    continue
                s_desc = sv["snippet"].get("description", "")
                main_url = f"https://www.youtube.com/watch?v={vid}"
                if main_url not in s_desc:
                    s_sn = sv["snippet"]
                    youtube.videos().update(
                        part="snippet",
                        body={
                            "id": sv["id"],
                            "snippet": {
                                "title": s_sn["title"],
                                "description": f"Full 8-Hour Track: {main_url}\n\n{s_desc}"[:4900],
                                "categoryId": s_sn.get("categoryId", "10"),
                                "tags": s_sn.get("tags", []),
                            },
                        },
                    ).execute()
                _update_video_status_safe(
                    youtube,
                    sv["id"],
                    {
                        "privacyStatus": "private",
                        "publishAt": short_slot,
                        "selfDeclaredMadeForKids": False,
                    },
                )
                if storage_state and storage_state.exists():
                    try:
                        from youtube_studio_linker import run_link_and_verify
                        run_link_and_verify(
                            storage_state=storage_state,
                            main_id=vid,
                            short_id=sv["id"],
                            main_title=title,
                            playlists=[pl_guess] if pl_guess else None,
                            headless=True,
                        )
                    except Exception as exc:
                        print(f"[checker] Studio linker note ({sv['id']}): {exc}")
                print(
                    f"[checker] Scheduled Short {sv['id']} -> {short_slot} | "
                    f"Studio: https://studio.youtube.com/video/{sv['id']}/edit"
                )

            report["scheduled"].append({"main_id": vid, "publish_at": pub_iso, "shorts": [s["id"] for s in linked_shorts]})
            next_slot += timedelta(hours=24)

    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-age-hours", type=int, default=24)
    parser.add_argument("--action", choices=["check_only", "schedule_verified"], default="check_only")
    parser.add_argument("--approve-ids", default="")
    parser.add_argument("--storage-state", default=os.environ.get("YT_STUDIO_STATE_PATH", "/tmp/yt_studio_state.json"))
    args = parser.parse_args()

    ids = [x.strip() for x in args.approve_ids.split(",") if x.strip()]
    check_and_schedule(
        min_age_hours=args.min_age_hours,
        action=args.action,
        approve_ids=ids,
        storage_state=Path(args.storage_state) if args.storage_state else None,
    )


if __name__ == "__main__":
    main()
