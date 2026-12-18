/**
 * FILM_STOCK — Google Apps Script AI Brain & Content Calendar
 *
 * Script Properties required (Project Settings -> Script Properties):
 *   GROQ_API_KEY   : Your free Groq API key (console.groq.com)
 *   GITHUB_TOKEN   : GitHub Personal Access Token (repo + workflow scope)
 *   GITHUB_REPO    : e.g. "your-username/film-stock-autopilot"
 */

function setupSheets() {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  if (!ss.getSheetByName("Topic_Queue")) {
    const q = ss.insertSheet("Topic_Queue");
    q.appendRow([
      "row_id", "created_at", "status", "title", "duration", "frequencies",
      "thumb_text", "image_prompt", "video_prompt", "music_prompt", "nature_prompt",
      "description", "tags", "video_id", "publish_at"
    ]);
  }
  if (!ss.getSheetByName("Published_History")) {
    const h = ss.insertSheet("Published_History");
    h.appendRow(["title", "video_id", "published_at"]);
  }
}

function getYouTubeSuggestions(seed) {
  try {
    const url = "https://suggestqueries.google.com/complete/search?client=youtube&ds=yt&q=" + encodeURIComponent(seed);
    const resp = UrlFetchApp.fetch(url, { muteHttpExceptions: true });
    const text = resp.getContentText();
    const match = text.match(/\[.*\]/);
    if (!match) return [];
    const parsed = JSON.parse(match[0]);
    return (parsed[1] || []).map(item => item[0]).slice(0, 6);
  } catch (e) {
    return [];
  }
}

function runDailyAutopilot() {
  const props = PropertiesService.getScriptProperties();
  const groqKey = props.getProperty("GROQ_API_KEY");
  const ghToken = props.getProperty("GITHUB_TOKEN");
  const ghRepo = props.getProperty("GITHUB_REPO");

  if (!groqKey || !ghToken || !ghRepo) {
    throw new Error("Missing GROQ_API_KEY, GITHUB_TOKEN, or GITHUB_REPO in Script Properties.");
  }

  const ss = SpreadsheetApp.getActiveSpreadsheet();
  const queueSheet = ss.getSheetByName("Topic_Queue");
  const histSheet = ss.getSheetByName("Published_History");

  const pastTitles = histSheet.getLastRow() > 1
    ? histSheet.getRange(Math.max(2, histSheet.getLastRow() - 49), 1, Math.min(50, histSheet.getLastRow() - 1), 1)
        .getValues().flat().filter(Boolean)
    : [];

  const seeds = [
    "8 hours rain sleep sound no ads",
    "waterfall white noise sleep",
    "delta waves sleep music cosmic",
    "alpha waves forest stream focus",
    "cozy cabin rain fireplace 8 hours"
  ];
  const seed = seeds[Math.floor(Math.random() * seeds.length)];
  const trends = getYouTubeSuggestions(seed);

  const systemPrompt = "You are a YouTube Sleep & Ambient Channel producer (like SleepTube, ProArtInc, The Honest Guys). Output ONLY valid JSON.";
  const userPrompt = [
    "Create ONE fresh, unique 8-hour ambient/nature/binaural sleep video idea.",
    "Trending YouTube searches: " + JSON.stringify(trends),
    "Do NOT repeat these past titles: " + JSON.stringify(pastTitles),
    "Return strict JSON with keys:",
    "title, duration (use '8h'), frequencies (e.g. '3.2 Hz' or '4 Hz' or '432 Hz'), thumb_text (max 4 words),",
    "image_prompt, video_prompt, music_prompt, nature_prompt, description (with benefits & hashtags), tags (comma-separated)."
  ].join("\n");

  const groqResp = UrlFetchApp.fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "post",
    contentType: "application/json",
    headers: { Authorization: "Bearer " + groqKey },
    payload: JSON.stringify({
      model: "llama-3.3-70b-versatile",
      temperature: 0.7,
      response_format: { type: "json_object" },
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userPrompt }
      ]
    })
  });

  const groqData = JSON.parse(groqResp.getContentText());
  const idea = JSON.parse(groqData.choices[0].message.content);

  const rowId = "job_" + Date.now();
  queueSheet.appendRow([
    rowId, new Date().toISOString(), "QUEUED", idea.title, idea.duration || "1h",
    idea.frequencies || "3.2 Hz", idea.thumb_text, idea.image_prompt, idea.video_prompt,
    idea.music_prompt, idea.nature_prompt, idea.description, idea.tags, "", ""
  ]);

  // Trigger GitHub Actions repository_dispatch
  UrlFetchApp.fetch("https://api.github.com/repos/" + ghRepo + "/dispatches", {
    method: "post",
    contentType: "application/json",
    headers: {
      Authorization: "Bearer " + ghToken,
      Accept: "application/vnd.github+json"
    },
    payload: JSON.stringify({
      event_type: "generate_video",
      client_payload: {
        row_id: rowId,
        title: idea.title,
        duration: idea.duration || "1h",
        frequencies: idea.frequencies || "3.2 Hz",
        thumb_text: idea.thumb_text,
        image_prompt: idea.image_prompt,
        video_prompt: idea.video_prompt,
        music_prompt: idea.music_prompt,
        nature_prompt: idea.nature_prompt,
        description: idea.description,
        tags: idea.tags
      }
    })
  });
}

/**
 * Web App endpoint called by GitHub Actions after YouTube upload finishes.
 */
function doPost(e) {
  const data = JSON.parse(e.postData.contents);
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  const queueSheet = ss.getSheetByName("Topic_Queue");
  const histSheet = ss.getSheetByName("Published_History");

  const rows = queueSheet.getDataRange().getValues();
  for (let i = 1; i < rows.length; i++) {
    if (rows[i][0] === data.row_id) {
      queueSheet.getRange(i + 1, 3).setValue(data.status || "SCHEDULED");
      queueSheet.getRange(i + 1, 14).setValue(data.video_id || "");
      queueSheet.getRange(i + 1, 15).setValue(data.publish_at || "");
      histSheet.appendRow([rows[i][3], data.video_id || "", data.publish_at || new Date().toISOString()]);
      break;
    }
  }
  return ContentService.createTextOutput(JSON.stringify({ ok: true })).setMimeType(ContentService.MimeType.JSON);
}
