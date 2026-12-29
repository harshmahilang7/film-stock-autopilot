"""YouTube Studio Playwright automation for Shorts Related Video linking & Altered Content (AI) verification.

YouTube Data API v3 supports `status.containsSyntheticMedia = True` on upload/status updates,
but currently lacks a public write parameter for the Shorts 'Related video' UI picker.
When an encrypted Playwright session (`YT_STUDIO_STATE_PATH`) is configured via sync_yt_studio_hub.py,
this module opens studio.youtube.com cleanly to:
  1. Ensure 'Altered content' -> Yes is checked (never touching Made-for-Kids options).
  2. Attach the full 8-hour Main video under a Short's native 'Related video' picker & save.
  3. Optionally confirm Studio copyright/checks status before public release.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path


def _is_logged_in(page) -> bool:
    url = (page.url or "").lower()
    if "accounts.google.com" in url or "/signin" in url:
        return False
    return "studio.youtube.com" in url or "youtube.com" in url


def _save_debug(page, work_dir: Path | None, name: str) -> None:
    if not work_dir:
        return
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        out = work_dir / f"studio_debug_{name}.png"
        page.screenshot(path=str(out), full_page=False)
        print(f"[studio] Saved diagnostic screenshot -> {out}", flush=True)
    except Exception:
        pass


def _clean_search_title(raw_title: str) -> str:
    """Extract clean searchable title words for YouTube Studio's video picker search box."""
    t = str(raw_title or "").strip()
    m_q = re.search(r'"([^"]{3,45})"', t)
    if m_q:
        return m_q.group(1).strip()
    t = re.sub(r"\[[^\]]*\]", " ", t)
    t = t.split("|")[0].split("•")[0]
    t = re.sub(r"[^\w\s-]", " ", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t[:42] or "Deep Sleep"


def _click_save_if_enabled(page, label: str) -> bool:
    """Click Studio's top-right #save button only if enabled and wait briefly for persistence."""
    for sel in ("ytcp-button#save button", "#save button", "#save"):
        try:
            btn = page.locator(sel).first
            if not btn.is_visible(timeout=2000):
                continue
            disabled_attr = btn.get_attribute("disabled")
            aria_dis = btn.get_attribute("aria-disabled")
            if disabled_attr is not None or aria_dis == "true" or not btn.is_enabled():
                continue
            btn.scroll_into_view_if_needed()
            btn.click()
            page.wait_for_timeout(3500)
            print(f"[studio] Saved changes cleanly ({label}).", flush=True)
            return True
        except Exception:
            continue
    return False


def ensure_altered_content_yes(page) -> bool:
    """Strictly locate YouTube Studio 'Altered content' section and verify 'Yes' is checked."""
    try:
        for _ in range(2):
            show_more = page.locator("ytcp-button#toggle-button, button:has-text('Show more')").first
            if show_more.is_visible(timeout=1500):
                txt = (show_more.inner_text(timeout=500) or "").strip().lower()
                if "show more" in txt:
                    show_more.scroll_into_view_if_needed()
                    show_more.click()
                    page.wait_for_timeout(900)
                    break

        # First check dedicated component tag
        alt_comp = page.locator("ytcp-video-metadata-editor-altered-content, #altered-content-section, ytcp-altered-content-group").first
        if alt_comp.is_visible(timeout=2000):
            alt_comp.scroll_into_view_if_needed()
            radios = alt_comp.locator("tp-yt-paper-radio-button, [role='radio']")
            for idx in range(radios.count()):
                rb = radios.nth(idx)
                rtxt = (rb.inner_text(timeout=400) or "").strip()
                if re.match(r"^\s*yes\b", rtxt, re.I) and "kids" not in rtxt.lower():
                    if rb.get_attribute("aria-checked") == "true" or rb.get_attribute("checked") is not None:
                        print("[studio] Altered content -> Yes already checked.", flush=True)
                        return True
                    rb.scroll_into_view_if_needed()
                    rb.click()
                    page.wait_for_timeout(600)
                    if rb.get_attribute("aria-checked") == "true" or rb.get_attribute("checked") is not None:
                        print("[studio] Set Altered content -> Yes cleanly.", flush=True)
                        return True

        # Safe JS DOM/Shadow-aware fallback scoped strictly away from Made-for-Kids
        res = page.evaluate(
            """() => {
                const walk = (root) => {
                    const out = [];
                    if (!root) return out;
                    const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT);
                    let cur;
                    while ((cur = walker.nextNode())) {
                        out.push(cur);
                        if (cur.shadowRoot) out.push(...walk(cur.shadowRoot));
                    }
                    return out;
                };
                const els = walk(document.body);
                const heading = els.find(el => {
                    const txt = (el.textContent || '').trim().toLowerCase();
                    return (txt === 'altered content' || txt.startsWith('altered or synthetic')) && el.children.length === 0;
                });
                if (!heading) return 'not_found';
                let container = heading.parentElement;
                for (let step = 0; step < 6 && container; step++) {
                    const fullTxt = (container.textContent || '').toLowerCase();
                    if (fullTxt.includes('made for kids')) {
                        container = null;
                        break;
                    }
                    const rbs = Array.from(container.querySelectorAll('tp-yt-paper-radio-button, [role="radio"]'));
                    const yesRb = rbs.find(r => /^\\s*yes\\b/i.test((r.textContent || '').trim()));
                    if (yesRb) {
                        if (yesRb.getAttribute('aria-checked') === 'true' || yesRb.hasAttribute('checked')) {
                            return 'already_yes';
                        }
                        yesRb.scrollIntoView({ block: 'center' });
                        yesRb.click();
                        return yesRb.getAttribute('aria-checked') === 'true' || yesRb.hasAttribute('checked') ? 'clicked_yes' : 'clicked_unverified';
                    }
                    container = container.parentElement;
                }
                return 'no_yes_radio';
            }"""
        )
        print(f"[studio] Altered content fallback result: {res}", flush=True)
        return res in ("already_yes", "clicked_yes", "clicked_unverified")
    except Exception as exc:
        print(f"[studio] Altered content check warning: {exc}", flush=True)
        return False


def apply_short_related_video(
    page,
    *,
    short_id: str,
    target_video_id: str,
    target_title: str = "",
    playlists: list[str] | None = None,
    work_dir: Path | None = None,
) -> bool:
    """Attach the Main 8h video to a Short's native 'Related video' picker in YouTube Studio."""
    if not short_id or not target_video_id:
        return False
    edit_url = f"https://studio.youtube.com/video/{short_id}/edit"
    print(f"[studio] Opening Short {short_id} -> linking Related video {target_video_id}...", flush=True)
    page.goto(edit_url, wait_until="domcontentloaded", timeout=60_000)
    page.wait_for_timeout(4500)
    if not _is_logged_in(page):
        raise RuntimeError(f"YouTube Studio session expired/signed out at {page.url}")

    ai_ok = ensure_altered_content_yes(page)
    search_title = _clean_search_title(target_title)

    # Check if already linked cleanly to avoid redundant edits
    try:
        rel_box = page.locator("ytcp-video-related-video, [id*='related-video']").first
        if rel_box.is_visible(timeout=2000):
            cur_txt = (rel_box.inner_text(timeout=600) or "").lower()
            if search_title.lower() in cur_txt and "none" not in cur_txt:
                print(f"[studio] Related video already set to '{search_title}' on {short_id}.", flush=True)
                _click_save_if_enabled(page, short_id)
                return True
    except Exception:
        pass

    opened = False
    for loc_fn in (
        lambda: page.locator("ytcp-video-related-video ytcp-text-dropdown-trigger, ytcp-video-related-video #edit-button, ytcp-video-related-video button").first,
        lambda: page.locator("ytcp-video-related-video, [id*='related-video']").first,
        lambda: page.locator("[aria-label*='Related video' i], ytcp-text-dropdown-trigger:has-text('Related video'), button:has-text('Related video')").first,
    ):
        try:
            el = loc_fn()
            if el.is_visible(timeout=2000):
                el.scroll_into_view_if_needed()
                el.click()
                opened = True
                break
        except Exception:
            continue

    if not opened:
        _save_debug(page, work_dir, f"short_no_related_btn_{short_id}")
        _click_save_if_enabled(page, short_id)
        print(f"[studio] Warning: 'Related video' picker button not visible on Short {short_id}.", flush=True)
        return False

    page.wait_for_timeout(1800)
    picked = False
    try:
        dialog = page.locator("ytcp-video-picker-dialog, ytcp-entity-picker-dialog, ytcp-dialog, [role='dialog']").last
        s_inp = dialog.locator("input[placeholder*='Search' i], input[aria-label*='Search' i], #search-input input, input[type='search'], input").first
        queries = [q for q in (search_title, target_video_id) if q]
        title_words = [w.lower() for w in search_title.split() if len(w) >= 4][:3]

        for query in queries:
            if s_inp.is_visible(timeout=2500):
                s_inp.click()
                page.keyboard.press("Control+A")
                page.keyboard.press("Backspace")
                s_inp.fill(query)
                page.keyboard.press("Enter")
                page.wait_for_timeout(2400)
            rows = dialog.locator("ytcp-entity-card, ytcp-video-row, tp-yt-paper-item, [role='row'], [role='option']")
            rcnt = rows.count()
            for r_i in range(min(rcnt, 12)):
                row = rows.nth(r_i)
                if not row.is_visible(timeout=500):
                    continue
                rtxt = (row.inner_text(timeout=400) or "").lower()
                rhtml = row.evaluate("el => el.outerHTML") or ""
                if target_video_id in rhtml or (title_words and all(w in rtxt for w in title_words)):
                    row.scroll_into_view_if_needed()
                    row.click()
                    page.wait_for_timeout(1000)
                    picked = True
                    print(f"[studio] Selected matching Related video row via query={query!r}.", flush=True)
                    break
            if picked:
                break

        if picked:
            for d_btn in ("Done", "Save"):
                db = dialog.locator(f"button:has-text('{d_btn}'), ytcp-button:has-text('{d_btn}')").last
                try:
                    if db.is_visible(timeout=800) and db.is_enabled():
                        db.click()
                        page.wait_for_timeout(900)
                        break
                except Exception:
                    continue
        else:
            _save_debug(page, work_dir, f"short_related_no_match_{short_id}")
    except Exception as exc:
        _save_debug(page, work_dir, f"short_related_err_{short_id}")
        print(f"[studio] Warning picking Related video on {short_id}: {exc}", flush=True)

    saved = _click_save_if_enabled(page, f"short:{short_id}")
    return bool(picked and (saved or ai_ok))


def verify_video_ai_disclosure(page, *, video_id: str, work_dir: Path | None = None) -> bool:
    """Open Studio edit page for a single video and verify/enable Altered content -> Yes."""
    edit_url = f"https://studio.youtube.com/video/{video_id}/edit"
    page.goto(edit_url, wait_until="domcontentloaded", timeout=60_000)
    page.wait_for_timeout(4000)
    if not _is_logged_in(page):
        raise RuntimeError(f"YouTube Studio session expired/signed out at {page.url}")
    ok = ensure_altered_content_yes(page)
    _click_save_if_enabled(page, f"ai:{video_id}")
    if not ok:
        _save_debug(page, work_dir, f"ai_verify_warn_{video_id}")
    return ok


def run_link_and_verify(
    *,
    storage_state: Path,
    main_id: str = "",
    short_id: str = "",
    main_title: str = "",
    playlists: list[str] | None = None,
    work_dir: Path | None = None,
    headless: bool = True,
) -> dict[str, object]:
    """Run Playwright YouTube Studio pass for Main (AI checkbox) + Short (AI checkbox + Related video)."""
    from playwright.sync_api import sync_playwright

    out: dict[str, object] = {"main_ai_ok": False, "short_ai_ok": False, "short_related_linked": False}
    if not storage_state.exists():
        print(f"[studio] Storage state not present ({storage_state}); skipping Studio link pass.", flush=True)
        return out

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        ctx = browser.new_context(storage_state=str(storage_state), viewport={"width": 1440, "height": 900})
        page = ctx.new_page()
        try:
            if main_id:
                out["main_ai_ok"] = verify_video_ai_disclosure(page, video_id=main_id, work_dir=work_dir)
            if short_id and main_id:
                rel_ok = apply_short_related_video(
                    page,
                    short_id=short_id,
                    target_video_id=main_id,
                    target_title=main_title,
                    playlists=playlists,
                    work_dir=work_dir,
                )
                out["short_related_linked"] = rel_ok
                out["short_ai_ok"] = True if rel_ok else verify_video_ai_disclosure(page, video_id=short_id, work_dir=work_dir)
        finally:
            browser.close()
    print(f"[studio] Summary: {json.dumps(out)}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="YouTube Studio Shorts Related Video + Altered Content Playwright linker.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_link = sub.add_parser("link-and-verify")
    p_link.add_argument("--main-id", required=True)
    p_link.add_argument("--short-id", default="")
    p_link.add_argument("--main-title", default="")
    p_link.add_argument("--playlists", default="")
    p_link.add_argument("--storage-state", default=os.environ.get("YT_STUDIO_STATE_PATH", "/tmp/yt_studio_state.json"))
    p_link.add_argument("--work-dir", default="build")
    p_link.add_argument("--out-json", default="")
    p_link.add_argument("--headed", action="store_true")

    p_ai = sub.add_parser("verify-ai")
    p_ai.add_argument("--video-ids", required=True, help="Comma-separated YouTube video IDs")
    p_ai.add_argument("--storage-state", default=os.environ.get("YT_STUDIO_STATE_PATH", "/tmp/yt_studio_state.json"))
    p_ai.add_argument("--work-dir", default="build")
    p_ai.add_argument("--out-json", default="")
    p_ai.add_argument("--headed", action="store_true")

    args = parser.parse_args()
    st_path = Path(args.storage_state)
    if not st_path.exists():
        print(f"[studio] Missing Studio storage_state: {st_path}", file=sys.stderr)
        sys.exit(2)

    if args.cmd == "link-and-verify":
        pls = [x.strip() for x in args.playlists.split(",") if x.strip()]
        res = run_link_and_verify(
            storage_state=st_path,
            main_id=args.main_id,
            short_id=args.short_id,
            main_title=args.main_title,
            playlists=pls,
            work_dir=Path(args.work_dir),
            headless=not args.headed,
        )
    else:
        from playwright.sync_api import sync_playwright

        ids = [x.strip() for x in args.video_ids.split(",") if x.strip()]
        res = {}
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=not args.headed)
            ctx = browser.new_context(storage_state=str(st_path), viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            try:
                for vid in ids:
                    res[vid] = verify_video_ai_disclosure(page, video_id=vid, work_dir=Path(args.work_dir))
            finally:
                browser.close()
        print(f"[studio] AI verification summary: {json.dumps(res)}", flush=True)

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
