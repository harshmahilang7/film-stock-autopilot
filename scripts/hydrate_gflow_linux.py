"""Hydrate Windows-exported portable_state.json cookies into Linux Chromium/Chrome gflow profiles."""

import argparse
import json
import os
from pathlib import Path


def default_gflow_root() -> Path:
    env_dir = os.environ.get("GFLOW_DATA_DIR") or os.environ.get("XDG_DATA_HOME")
    if env_dir:
        base = Path(env_dir)
        return base if base.name == "gflow-cli" else base / "gflow-cli"
    return Path.home() / ".local" / "share" / "gflow-cli"


def hydrate_linux_profiles(gflow_root: Path) -> None:
    """Seed Windows-exported portable_state.json cleanly into Linux --password-store=basic browser profiles."""
    if not gflow_root.exists():
        print(f"[gflow-hub] No gflow root at {gflow_root}; skipping hydration.")
        return

    from playwright.sync_api import sync_playwright

    chrome_exists = Path("/opt/google/chrome/chrome").exists()
    found_portable = False

    for prof_dir in sorted(gflow_root.glob("profile_*")):
        if not prof_dir.is_dir():
            continue
        state_file = prof_dir / "portable_state.json"
        if not state_file.exists():
            print(
                f"[gflow-hub] WARNING: {prof_dir.name} has no portable_state.json "
                "(re-run sync_gflow_hub.py on Windows to export Linux-portable cookies)."
            )
            continue

        found_portable = True
        state = json.loads(state_file.read_text(encoding="utf-8"))
        cookies = state.get("cookies") or []

        # Clear Windows DPAPI cookie stores so Linux writes its own native --password-store=basic SQLite DB.
        stale_list = [
            "Local State",
            "Last Version",
            "Last Browser",
            "Default/Cookies",
            "Default/Cookies-journal",
            "Default/Cookies-wal",
            "Default/Network/Cookies",
            "Default/Network/Cookies-journal",
            "Default/Network/Cookies-wal",
        ]
        if not chrome_exists:
            stale_list.append(".gflow_browser_strategy")
        for stale_rel in stale_list:
            (prof_dir / stale_rel).unlink(missing_ok=True)
        if chrome_exists:
            (prof_dir / ".gflow_browser_strategy").write_text("chrome", encoding="utf-8")

        valid_cookies: list[dict] = []
        for c in cookies:
            item: dict = {
                "name": str(c["name"]),
                "value": str(c["value"]),
                "domain": str(c["domain"]),
                "path": str(c.get("path") or "/"),
            }
            if c.get("expires") is not None and float(c["expires"]) > 0:
                item["expires"] = float(c["expires"])
            for bkey in ("httpOnly", "secure"):
                if bkey in c:
                    item[bkey] = bool(c[bkey])
            ss = c.get("sameSite")
            if ss in ("Strict", "Lax", "None"):
                item["sameSite"] = ss
            valid_cookies.append(item)

        launch_kw: dict = {
            "user_data_dir": str(prof_dir),
            "headless": True,
            "args": [
                "--password-store=basic",
                "--disable-blink-features=AutomationControlled",
                "--disable-dev-shm-usage",
            ],
        }
        if chrome_exists:
            launch_kw["channel"] = "chrome"

        with sync_playwright() as pw:
            ctx = pw.chromium.launch_persistent_context(**launch_kw)
            try:
                if valid_cookies:
                    ctx.add_cookies(valid_cookies)
                seeded = len(ctx.cookies())
            finally:
                ctx.close()

        state_file.unlink(missing_ok=True)
        chan_lbl = "chrome" if chrome_exists else "chromium"
        print(f"[gflow-hub] Hydrated {seeded} Linux cookies via {chan_lbl} into '{prof_dir.name}'.", flush=True)

    if not found_portable:
        print("[gflow-hub] No portable_state.json files hydrated (gflow-session may still be Windows-only).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hydrate Linux Chromium/Chrome profiles from portable_state.json.")
    parser.add_argument("--gflow-root", type=Path, default=None, help="Override gflow data root directory")
    args = parser.parse_args()
    hydrate_linux_profiles(args.gflow_root or default_gflow_root())


if __name__ == "__main__":
    main()
