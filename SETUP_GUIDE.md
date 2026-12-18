# FILM_STOCK — 100% Free Cloud Autopilot Setup Guide

Everything inside `D:\FILM_STOCK\automation` runs **100% in the cloud** (your PC can stay completely off) at **$0 cost** with **no credit card**.

---

## Step 1: Push `automation/` to a GitHub Repository
1. Create a new repository on GitHub (e.g., `film-stock-autopilot`).
2. Upload/push the contents of `D:\FILM_STOCK\automation\` so `.github/workflows/autopilot.yml` is at the root of that GitHub repo.

---

## Step 2: Add Free GitHub Secrets
In your GitHub repo → **Settings → Secrets and variables → Actions → New repository secret**, add:

| Secret Name | Where to Get It (Free) |
| :--- | :--- |
| `GFLOW_PROFILE_B64` | Export your secondary Google Flow profile on Windows (once) with PowerShell:<br>`tar -czf - -C "$env:LOCALAPPDATA\ffroliva\gflow-cli" . \| [Convert]::ToBase64String([IO.File]::ReadAllBytes("..."))` *(or `tar -czf gflow.tgz -C "$env:LOCALAPPDATA\ffroliva\gflow-cli" . ; [Convert]::ToBase64String([IO.File]::ReadAllBytes("gflow.tgz")) \| Set-Clipboard`)* |
| `HF_TOKEN` | Free Hugging Face account → **Settings → Access Tokens → New token (Read)** |
| `YT_CLIENT_ID` | Google Cloud Console → **APIs & Services → Credentials → OAuth 2.0 Client ID** (YouTube Data API v3 enabled) |
| `YT_CLIENT_SECRET` | From the same OAuth 2.0 Client ID |
| `YT_REFRESH_TOKEN` | One-time OAuth2 consent via Google OAuth Playground (`https://developers.google.com/oauthplayground`) with `https://www.googleapis.com/auth/youtube.upload` & `https://www.googleapis.com/auth/youtube` |
| `SHEET_WEBHOOK_URL` | *(Optional)* The Web App URL from Step 3 below |

---

## Step 3: Set Up Google Sheets + Apps Script (AI Brain)
1. Create a new **Google Sheet**.
2. Open **Extensions → Apps Script**, delete the default code, and paste `apps_script/Code.gs`.
3. Click **Project Settings (gear icon) → Script Properties → Add script property**:
   - `GROQ_API_KEY`: Your free Groq key from `console.groq.com`
   - `GITHUB_TOKEN`: GitHub Personal Access Token (`repo` + `workflow` permissions)
   - `GITHUB_REPO`: `your-username/film-stock-autopilot`
4. Run `setupSheets()` once to create the `Topic_Queue` and `Published_History` tabs.
5. *(Optional callback)* Click **Deploy → New deployment → Web app** (`Execute as: Me`, `Who has access: Anyone`) and copy that URL into GitHub Secret `SHEET_WEBHOOK_URL`.
6. Click **Triggers (clock icon) → Add Trigger**:
   - Function: `runDailyAutopilot`
   - Event source: `Time-driven` → `Day timer` (e.g., 9:00 AM–10:00 AM).

---

## Step 4: Test It!
You can test immediately in **GitHub → Actions → FILM_STOCK Cloud Autopilot → Run workflow** (or run `runDailyAutopilot()` once inside Apps Script) and watch it generate the image, thumbnail, 10s video, 3-layer audio, assemble `final.mp4`, and schedule the upload to YouTube!
