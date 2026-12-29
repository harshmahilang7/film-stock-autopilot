"""Capture & encrypt local YouTube Studio Playwright session per channel for GitHub Actions automation.

Supports isolated channel assets inside harshmahilang7/gflow-hub release `yt-studio-session`:
  --channel filmstock    -> uploads yt_studio_filmstock.json.enc
  --channel endlesstape  -> uploads yt_studio_endlesstape.json.enc
  --channel default      -> uploads yt_studio_state.json.enc

Usage:
  python scripts/sync_yt_studio_hub.py --login --channel filmstock
"""

from __future__ import annotations

import argparse
import getpass
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

DEFAULT_HUB_REPO = "harshmahilang7/gflow-hub"
RELEASE_TAG = "yt-studio-session"

CHANNEL_ASSET_MAP = {
    "filmstock": "yt_studio_filmstock.json.enc",
    "endlesstape": "yt_studio_endlesstape.json.enc",
    "default": "yt_studio_state.json.enc",
}


def _find_openssl() -> str:
    found = shutil.which("openssl")
    if found:
        return found
    for cand in (r"C:\Program Files\Git\usr\bin\openssl.exe", r"C:\Program Files\Git\mingw64\bin\openssl.exe"):
        if Path(cand).exists():
            return cand
    raise FileNotFoundError("OpenSSL binary not found.")


def _capture_studio_state(state_path: Path, channel_label: str) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = None
        for ch in ("chrome", "msedge", None):
            try:
                browser = p.chromium.launch(headless=False, channel=ch) if ch else p.chromium.launch(headless=False)
                break
            except Exception:
                browser = None
        if browser is None:
            raise RuntimeError("No Chromium/Chrome/Edge browser found.")
        ctx = browser.new_context(viewport={"width": 1366, "height": 860})
        page = ctx.new_page()
        page.goto("https://studio.youtube.com/", wait_until="domcontentloaded")
        input(f"Sign into your '{channel_label}' YouTube Studio account in the browser window, then press Enter here...")
        ctx.storage_state(path=str(state_path))
        browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Encrypt & upload Playwright YouTube Studio session to private GitHub hub.")
    parser.add_argument("--login", action="store_true", help="Open browser to sign into studio.youtube.com first.")
    parser.add_argument("--channel", choices=list(CHANNEL_ASSET_MAP), default="filmstock")
    parser.add_argument("--hub-repo", default=DEFAULT_HUB_REPO)
    parser.add_argument("--state-file", default="")
    args = parser.parse_args()

    asset_name = CHANNEL_ASSET_MAP[args.channel]
    state_file = Path(args.state_file) if args.state_file else (Path.home() / ".config" / f"yt_studio_{args.channel}.json")
    state_file.parent.mkdir(parents=True, exist_ok=True)
    if args.login or not state_file.exists():
        _capture_studio_state(state_file, args.channel)

    enc_key = (
        os.environ.get("YT_STUDIO_ENC_KEY")
        or os.environ.get("GFLOW_ENC_KEY")
        or getpass.getpass("Passphrase to encrypt YouTube Studio session (reuse GFLOW_ENC_KEY): ")
    )
    openssl_bin = _find_openssl()

    with tempfile.TemporaryDirectory() as tmpd:
        enc_path = Path(tmpd) / asset_name
        env = os.environ.copy()
        env["ENC_PASS"] = enc_key
        subprocess.run(
            [openssl_bin, "enc", "-aes-256-cbc", "-salt", "-pbkdf2", "-in", str(state_file), "-out", str(enc_path), "-pass", "env:ENC_PASS"],
            check=True,
            env=env,
        )
        rel_chk = subprocess.run(["gh", "release", "view", RELEASE_TAG, "--repo", args.hub_repo], capture_output=True, text=True)
        if rel_chk.returncode != 0:
            subprocess.run(
                ["gh", "release", "create", RELEASE_TAG, "--repo", args.hub_repo, "--title", "YouTube Studio Session", "--notes", "Encrypted Playwright YouTube Studio sessions"],
                check=True,
            )
        subprocess.run(["gh", "release", "upload", RELEASE_TAG, str(enc_path), "--repo", args.hub_repo, "--clobber"], check=True)
        print(f"Uploaded {asset_name} cleanly to {args.hub_repo} release '{RELEASE_TAG}'.")


if __name__ == "__main__":
    main()
