import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Rewriting with Llama (Ollama) is optional: the analyzer still works if the
# `ollama` package is missing, only the rewrite feature is disabled.
try:
    import ollama
    from formalizer import formalize, LLM_MODEL
    OLLAMA_IMPORT_ERROR = None
except ImportError as exc:
    ollama = None
    formalize = None
    LLM_MODEL = "llama3.2:3b"
    OLLAMA_IMPORT_ERROR = str(exc)

# ---------- Settings ----------
MODEL_DIR = Path(__file__).resolve().parent.parent / "notebooks" / "model"
MAX_LENGTH = 128
CONFIDENCE_THRESHOLD = 0.8

LEVEL_NAMES = {1: "Impolite", 2: "Neutral", 3: "Somewhat polite", 4: "Polite"}


# ---------- Model (loaded once, on CPU so the GPU stays free for Llama) ----------
@st.cache_resource
def load_model():
    device = "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()
    return tokenizer, model, device


@torch.no_grad()
def predict_batch(texts):
    """Formality level, score, confidence and probabilities for a list of texts."""
    tokenizer, model, device = load_model()
    enc = tokenizer(texts, truncation=True, max_length=MAX_LENGTH,
                    padding=True, return_tensors="pt").to(device)
    probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
    return [{
        "level": int(p.argmax()) + 1,
        "confidence": float(p.max()),
        "score": float((p * np.arange(1, 5)).sum()),
        "probs": p,
    } for p in probs]


def predict(text):
    return predict_batch([text])[0]


# =====================================================================
# Interface
# =====================================================================

MAX_CHARS = 5000          # input limit for a single text
MAX_BATCH_ITEMS = 200     # input limit for batch analysis

# Short descriptions of each class (Intel/polite-guard label definitions)
LEVEL_DESCRIPTIONS = {
    1: "Disrespectful or rude. Blunt or dismissive, showing little consideration for the reader.",
    2: "Straightforward and factual, without emotional undertones or deliberate politeness.",
    3: "Generally respectful but lacking warmth or formality. Courteous at a basic level.",
    4: "Considerate and respectful, with courteous phrasing and a friendly tone.",
}

# Restrained per-level palette: (text / accent, soft background)
LEVEL_COLORS = {
    1: ("#B42343", "#FDF1F3"),
    2: ("#475569", "#F1F5F9"),
    3: ("#2F5FD0", "#EEF3FE"),
    4: ("#5B3FD1", "#F3F0FF"),
}


def describe(r):
    """UI view of a prediction: adds the label name and the uncertainty flag."""
    return {
        **r,
        "name": LEVEL_NAMES[r["level"]],
        "uncertain": r["confidence"] < CONFIDENCE_THRESHOLD,
    }


@st.cache_data
def load_test_metrics():
    try:
        return json.loads((MODEL_DIR / "test_metrics.json").read_text())
    except (OSError, ValueError):
        return None


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --navy: #0F1B3D;
  --ink: #1E293B;
  --slate: #475569;
  --muted: #64748B;
  --faint: #94A3B8;
  --line: #E2E8F0;
  --line-soft: #EEF2F6;
  --bg: #F7F8FA;
  --surface: #FFFFFF;
  --blue: #2F5FD0;
  --blue-soft: #EEF3FE;
  --violet: #5B3FD1;
  --amber: #92400E;
  --amber-bg: #FFFBEB;
  --amber-line: #FDE68A;
  --radius: 10px;
}

html, body, [data-testid="stApp"],
[data-testid="stApp"] *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded) {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}
/* Streamlit draws icons (expander chevrons, popover arrows...) with a ligature font */
[data-testid="stIconMaterial"], .material-symbols-rounded {
  font-family: 'Material Symbols Rounded' !important;
}
[data-testid="stApp"] { background: var(--bg); color: var(--ink); }

/* Hide Streamlit chrome */
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], #MainMenu, footer { display: none !important; }

[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1040px;
  padding: 0 1.5rem 4rem 1.5rem !important;
}

/* ---------- Nav ---------- */
.fa-nav {
  display: flex; align-items: center; justify-content: space-between;
  height: 64px; border-bottom: 1px solid var(--line);
  margin: 0 0 0 0;
}
.fa-brand { display: flex; align-items: center; gap: 10px; text-decoration: none; }
.fa-mark {
  width: 28px; height: 28px; border-radius: 7px; background: var(--navy);
  display: flex; align-items: center; justify-content: center;
  color: #fff; font-weight: 700; font-size: 13px; letter-spacing: -0.02em;
}
.fa-mark span { color: #B9A8FF; }
.fa-brand-name { font-weight: 600; font-size: 16px; color: var(--navy); letter-spacing: -0.01em; }
.fa-links { display: flex; gap: 4px; }
.fa-links a {
  color: var(--slate) !important; text-decoration: none !important; font-size: 14px; font-weight: 500;
  padding: 6px 12px; border-radius: 6px; transition: background .15s, color .15s;
}
.fa-links a:hover { background: #EDF0F5; color: var(--navy) !important; }
.fa-links a:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }

/* ---------- Hero ---------- */
.fa-hero { padding: 48px 0 28px 0; max-width: 680px; }
.fa-eyebrow {
  display: inline-block; font-size: 12px; font-weight: 600; color: var(--violet);
  background: #F3F0FF; border: 1px solid #E4DCFF; padding: 3px 10px; border-radius: 999px;
  margin-bottom: 16px; letter-spacing: 0.01em;
}
.fa-hero h1 {
  font-size: 40px !important; line-height: 1.15 !important; font-weight: 700 !important;
  color: var(--navy) !important; letter-spacing: -0.025em; margin: 0 0 12px 0 !important; padding: 0 !important;
}
.fa-hero p { font-size: 17px; line-height: 1.6; color: var(--slate); margin: 0; }

/* ---------- Cards ---------- */
.st-key-analyzer_card {
  background: var(--surface); border: 1px solid var(--line); border-radius: 12px;
  padding: 8px 24px 24px 24px; box-shadow: 0 1px 2px rgba(15,27,61,.04), 0 4px 16px rgba(15,27,61,.04);
}
.fa-section-title {
  font-size: 13px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
  color: var(--muted); margin: 44px 0 14px 0;
}

/* ---------- Tabs ---------- */
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--line); }
[data-testid="stTabs"] [data-baseweb="tab"] {
  height: 44px; padding: 0 14px; background: transparent; color: var(--muted);
}
[data-testid="stTabs"] [data-baseweb="tab"] p { font-size: 14px; font-weight: 500; }
[data-testid="stTabs"] [aria-selected="true"] { color: var(--navy); }
[data-testid="stTabs"] [aria-selected="true"] p { font-weight: 600; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background: var(--navy); height: 2px; }
[data-testid="stTabs"] [data-baseweb="tab-border"] { display: none; }

/* ---------- Inputs ---------- */
[data-testid="stWidgetLabel"] p { font-size: 13px !important; font-weight: 500 !important; color: var(--slate) !important; }
[data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stTextAreaRootElement"] {
  border: 1px solid var(--line) !important; border-radius: var(--radius) !important;
  background: #FCFCFD !important; transition: border-color .15s, box-shadow .15s;
}
[data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within,
[data-testid="stTextAreaRootElement"]:focus-within {
  border-color: #9DB4EE !important; box-shadow: 0 0 0 3px rgba(47,95,208,.12) !important;
}
[data-testid="stTextArea"] [data-baseweb="textarea"] > div,
[data-testid="stTextArea"] [data-baseweb="base-input"] { background: transparent !important; }
[data-testid="stTextArea"] textarea {
  font-size: 15px !important; line-height: 1.6 !important; color: var(--ink) !important;
  padding: 14px 16px !important; background: transparent !important;
}
[data-testid="stTextArea"] textarea::placeholder { color: var(--faint) !important; }

[data-testid="stTextInput"] [data-baseweb="input"] {
  border: 1px solid var(--line) !important; border-radius: 8px !important; background: #FCFCFD !important;
}
[data-testid="stTextInput"] [data-baseweb="input"]:focus-within {
  border-color: #9DB4EE !important; box-shadow: 0 0 0 3px rgba(47,95,208,.12) !important;
}
[data-testid="stTextInput"] [data-baseweb="base-input"],
[data-testid="stTextInput"] input { background: transparent !important; font-size: 14px !important; color: var(--ink) !important; }

/* ---------- Expanders & popovers ---------- */
[data-testid="stExpander"] details {
  border: 1px solid var(--line) !important; border-radius: var(--radius) !important;
  background: var(--surface) !important; overflow: hidden;
}
[data-testid="stExpander"] summary {
  padding: 12px 16px !important; background: transparent !important; transition: background .15s;
}
[data-testid="stExpander"] summary:hover { background: #F8FAFC !important; }
[data-testid="stExpander"] summary p { font-size: 14px !important; font-weight: 500 !important; color: var(--navy) !important; }
[data-testid="stExpander"] summary [data-testid="stIconMaterial"] { color: var(--muted); }
[data-testid="stExpanderDetails"] { padding: 4px 16px 8px 16px !important; }
[data-testid="stPopoverBody"] { min-width: 320px; border-radius: var(--radius) !important; }

/* ---------- Buttons ---------- */
.stButton button, .stDownloadButton button {
  border-radius: 8px !important; font-weight: 500 !important; font-size: 14px !important;
  min-height: 40px; padding: 0 18px !important; transition: background .15s, border-color .15s, box-shadow .15s;
}
.stButton button p, .stDownloadButton button p { font-size: 14px !important; font-weight: 500 !important; }
[data-testid="stBaseButton-primary"] {
  background: var(--navy) !important; border: 1px solid var(--navy) !important; color: #fff !important;
}
[data-testid="stBaseButton-primary"]:hover { background: #1C2B57 !important; border-color: #1C2B57 !important; }
[data-testid="stBaseButton-primary"]:disabled { background: #CBD2DE !important; border-color: #CBD2DE !important; }
[data-testid="stBaseButton-secondary"] {
  background: #fff !important; border: 1px solid var(--line) !important; color: var(--slate) !important;
}
[data-testid="stBaseButton-secondary"]:hover { border-color: #CBD5E1 !important; color: var(--navy) !important; background: #F8FAFC !important; }
.stButton button:focus-visible, .stDownloadButton button:focus-visible {
  box-shadow: 0 0 0 3px rgba(47,95,208,.25) !important; outline: none !important;
}

.fa-hint { font-size: 13px; color: var(--muted); }
.fa-hint-right { text-align: right; }

/* ---------- Alerts ---------- */
.fa-alert {
  display: flex; gap: 12px; align-items: flex-start; border-radius: var(--radius);
  padding: 12px 14px; font-size: 14px; line-height: 1.5; margin: 0;
}
.fa-alert b { font-weight: 600; }
.fa-alert-warn { background: var(--amber-bg); border: 1px solid var(--amber-line); color: var(--amber); }
.fa-alert-error { background: #FEF2F2; border: 1px solid #FECACA; color: #991B1B; }
.fa-alert-info { background: #F8FAFC; border: 1px solid var(--line); color: var(--slate); }
.fa-alert-dot { width: 8px; height: 8px; border-radius: 50%; margin-top: 7px; flex-shrink: 0; background: currentColor; }

/* ---------- Empty state ---------- */
.fa-empty {
  border: 1px dashed #D5DCE6; border-radius: var(--radius); padding: 36px 24px;
  text-align: center; background: #FCFCFD;
}
.fa-empty-title { font-size: 15px; font-weight: 600; color: var(--ink); margin-bottom: 4px; }
.fa-empty-text { font-size: 14px; color: var(--muted); }

/* ---------- Result ---------- */
.fa-result {
  display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.35fr);
  border: 1px solid var(--line); border-radius: var(--radius); overflow: hidden;
}
.fa-result-main { padding: 24px; border-right: 1px solid var(--line); }
.fa-result-side { padding: 24px; display: flex; flex-direction: column; gap: 22px; }
.fa-label { font-size: 12px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }
.fa-level { display: flex; align-items: baseline; gap: 6px; margin: 10px 0 12px 0; }
.fa-level-num { font-size: 56px; font-weight: 700; line-height: 1; letter-spacing: -0.03em; }
.fa-level-of { font-size: 18px; color: var(--faint); font-weight: 500; }
.fa-pill {
  display: inline-flex; align-items: center; gap: 6px; font-size: 13px; font-weight: 600;
  padding: 4px 10px; border-radius: 999px;
}
.fa-pill-dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
.fa-desc { font-size: 14px; color: var(--slate); line-height: 1.55; margin-top: 14px; }

.fa-metric-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
.fa-metric-value { font-size: 20px; font-weight: 600; color: var(--navy); font-variant-numeric: tabular-nums; }
.fa-metric-value small { font-size: 13px; color: var(--faint); font-weight: 500; }
.fa-bar { height: 6px; background: var(--line-soft); border-radius: 999px; overflow: hidden; position: relative; }
.fa-bar-fill { height: 100%; border-radius: 999px; }
.fa-bar-threshold { position: absolute; top: -3px; bottom: -3px; width: 2px; background: #94A3B8; }
.fa-sub { font-size: 12px; color: var(--muted); margin-top: 6px; }

.fa-scale { position: relative; height: 6px; border-radius: 999px;
  background: linear-gradient(90deg, #F3C9D2, #DCE3EC 33%, #C9D8F8 66%, #D9CFFF); }
.fa-scale-marker { position: absolute; top: 50%; width: 14px; height: 14px; border-radius: 50%;
  background: #fff; border: 3px solid var(--navy); transform: translate(-50%, -50%);
  box-shadow: 0 1px 3px rgba(15,27,61,.25); }
.fa-scale-ticks { display: flex; justify-content: space-between; font-size: 11px; color: var(--faint); margin-top: 8px; }

.fa-dist-row { display: grid; grid-template-columns: 130px minmax(0,1fr) 46px; gap: 10px; align-items: center; margin-top: 7px; }
.fa-dist-name { font-size: 13px; color: var(--slate); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.fa-dist-name.is-top { color: var(--navy); font-weight: 600; }
.fa-dist-val { font-size: 12px; color: var(--muted); text-align: right; font-variant-numeric: tabular-nums; }

/* ---------- Table ---------- */
.fa-table-wrap { border: 1px solid var(--line); border-radius: var(--radius); overflow-x: auto; margin-top: 16px; }
.fa-table { width: 100%; border-collapse: collapse; font-size: 14px; min-width: 720px; }
.fa-table th {
  text-align: left; font-size: 12px; font-weight: 600; color: var(--muted); letter-spacing: .03em;
  background: #F8FAFC; padding: 10px 14px; border-bottom: 1px solid var(--line); white-space: nowrap;
}
.fa-table td { padding: 12px 14px; border-bottom: 1px solid var(--line-soft); color: var(--ink); vertical-align: middle; }
.fa-table tr:last-child td { border-bottom: none; }
.fa-table tbody tr { transition: background .12s; }
.fa-table tbody tr:hover { background: #FAFBFC; }
.fa-table .num { font-variant-numeric: tabular-nums; white-space: nowrap; }
.fa-cell-text {
  min-width: 200px; max-width: 360px; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
  overflow: hidden; line-height: 1.45; word-break: break-word;
}
.fa-level-chip {
  display: inline-flex; align-items: center; justify-content: center; width: 26px; height: 26px;
  border-radius: 6px; font-weight: 600; font-size: 13px;
}
.fa-status { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; font-weight: 500; white-space: nowrap; }
.fa-status-ok { color: #166534; }
.fa-status-warn { color: var(--amber); }
.fa-mini-bar { width: 56px; height: 4px; background: var(--line-soft); border-radius: 999px; display: inline-block; vertical-align: middle; margin-right: 8px; overflow: hidden; }
.fa-mini-bar > span { display: block; height: 100%; background: var(--navy); border-radius: 999px; }

.fa-summary { display: flex; flex-wrap: wrap; gap: 12px; }
.fa-result + .fa-alert { margin-top: 16px; }
.fa-summary div {
  flex: 1 1 160px; font-size: 13px; color: var(--muted);
  border: 1px solid var(--line); border-radius: var(--radius); padding: 12px 14px; background: #FCFCFD;
}
.fa-summary b { display: block; font-size: 20px; color: var(--navy); font-weight: 600; font-variant-numeric: tabular-nums; }

/* ---------- Levels reference ---------- */
.fa-levels { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
.fa-level-card { background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius); padding: 16px; }
.fa-level-card-head { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
.fa-level-card-name { font-weight: 600; font-size: 14px; color: var(--navy); }
.fa-level-card p { font-size: 13px; color: var(--slate); line-height: 1.55; margin: 0; }

/* ---------- About ---------- */
.fa-about { display: grid; grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr); gap: 12px; }
.fa-panel { background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius); padding: 20px; }
.fa-panel h3 { font-size: 15px !important; font-weight: 600 !important; color: var(--navy) !important; margin: 0 0 8px 0 !important; padding: 0 !important; }
.fa-panel p { font-size: 14px; color: var(--slate); line-height: 1.6; margin: 0 0 8px 0; }
.fa-kv { display: grid; grid-template-columns: 1fr 1fr; gap: 14px 16px; margin-top: 4px; }
.fa-kv div { font-size: 12px; color: var(--muted); }
.fa-kv b { display: block; font-size: 18px; color: var(--navy); font-weight: 600; font-variant-numeric: tabular-nums; }

.fa-footer {
  margin-top: 48px; padding-top: 20px; border-top: 1px solid var(--line);
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; font-size: 13px; color: var(--faint);
}

/* ---------- Rewrite (Ollama) ---------- */
.fa-rewrite-head { border-top: 1px solid var(--line); padding-top: 20px; margin-top: 8px; }
.fa-rewrite-title { font-size: 15px; font-weight: 600; color: var(--navy); margin: 0 0 12px 0; }
.fa-compare { display: grid; grid-template-columns: minmax(0,1fr) minmax(0,1fr); gap: 12px; }
.fa-compare > div { border: 1px solid var(--line); border-radius: var(--radius); padding: 16px; background: #FCFCFD; }
.fa-compare .fa-metric-value { display: block; margin: 6px 0 8px 0; }
.fa-delta { font-size: 13px; font-weight: 600; margin-left: 6px; }
.fa-candidate { padding: 12px 0; border-bottom: 1px solid var(--line-soft); }
.fa-candidate:last-child { border-bottom: none; }
.fa-candidate-head { display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }
.fa-candidate-score { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
.fa-candidate-text { font-size: 14px; color: var(--ink); line-height: 1.55; }

/* ---------- Spinner ---------- */
[data-testid="stSpinner"] { color: var(--slate); font-size: 14px; }

/* ---------- Responsive ---------- */
@media (max-width: 860px) {
  .fa-levels { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .fa-about { grid-template-columns: 1fr; }
}
@media (max-width: 680px) {
  [data-testid="stMainBlockContainer"], .block-container { padding: 0 1rem 3rem 1rem !important; }
  .fa-hero { padding: 32px 0 20px 0; }
  .fa-hero h1 { font-size: 30px !important; }
  .fa-hero p { font-size: 15px; }
  .st-key-analyzer_card { padding: 4px 16px 18px 16px; }
  .fa-result { grid-template-columns: 1fr; }
  .fa-result-main { border-right: none; border-bottom: 1px solid var(--line); }
  .fa-levels { grid-template-columns: 1fr; }
  .fa-dist-row { grid-template-columns: 110px minmax(0,1fr) 42px; }
  .fa-hint-right { text-align: left; }
  .fa-compare { grid-template-columns: 1fr; }
}
</style>
"""


# ---------- HTML building blocks ----------

def esc(s):
    return html.escape(str(s))


def level_pill(level):
    fg, bg = LEVEL_COLORS[level]
    return (f'<span class="fa-pill" style="color:{fg};background:{bg};">'
            f'<span class="fa-pill-dot"></span>{esc(LEVEL_NAMES[level])}</span>')


def alert(kind, title, text):
    return (f'<div class="fa-alert fa-alert-{kind}" role="{"alert" if kind == "error" else "status"}">'
            f'<span class="fa-alert-dot"></span><div><b>{esc(title)}</b> {esc(text)}</div></div>')


def result_html(r):
    level, fg = r["level"], LEVEL_COLORS[r["level"]][0]
    conf_pct = r["confidence"] * 100
    score_pos = (r["score"] - 1) / 3 * 100
    threshold_pos = CONFIDENCE_THRESHOLD * 100
    conf_color = "#B45309" if r["uncertain"] else "#0F1B3D"

    top = int(np.argmax(r["probs"])) + 1
    dist = "".join(
        f'<div class="fa-dist-row">'
        f'<div class="fa-dist-name{" is-top" if i == top else ""}">{i} &middot; {esc(LEVEL_NAMES[i])}</div>'
        f'<div class="fa-bar"><div class="fa-bar-fill" style="width:{p * 100:.1f}%;'
        f'background:{LEVEL_COLORS[i][0] if i == top else "#CBD5E1"};"></div></div>'
        f'<div class="fa-dist-val">{p * 100:.1f}%</div></div>'
        for i, p in zip(range(1, 5), r["probs"])
    )

    out = f"""
<div class="fa-result">
  <div class="fa-result-main">
    <div class="fa-label">Predicted level</div>
    <div class="fa-level"><span class="fa-level-num" style="color:{fg};">{level}</span><span class="fa-level-of">/ 4</span></div>
    {level_pill(level)}
    <div class="fa-desc">{esc(LEVEL_DESCRIPTIONS[level])}</div>
  </div>
  <div class="fa-result-side">
    <div>
      <div class="fa-metric-head"><span class="fa-label">Confidence</span>
        <span class="fa-metric-value">{conf_pct:.1f}<small> %</small></span></div>
      <div class="fa-bar"><div class="fa-bar-fill" style="width:{conf_pct:.1f}%;background:{conf_color};"></div>
        <div class="fa-bar-threshold" style="left:{threshold_pos:.0f}%;" title="Confidence threshold"></div></div>
      <div class="fa-sub">Threshold for a confident prediction: {threshold_pos:.0f}%</div>
    </div>
    <div>
      <div class="fa-metric-head"><span class="fa-label">Expected formality score</span>
        <span class="fa-metric-value">{r["score"]:.2f}<small> / 4</small></span></div>
      <div class="fa-scale"><div class="fa-scale-marker" style="left:{score_pos:.1f}%;"></div></div>
      <div class="fa-scale-ticks"><span>1 Impolite</span><span>2</span><span>3</span><span>4 Polite</span></div>
    </div>
    <div>
      <div class="fa-label">Probability by level</div>
      {dist}
    </div>
  </div>
</div>
"""
    if r["uncertain"]:
        out += alert("warn", "Low confidence.",
                     f"The model's confidence is below {threshold_pos:.0f}%, so treat this prediction "
                     "with caution. The text may sit between two levels.")
    return out


def compare_html(before, after):
    """Before / after cards for a rewrite."""
    delta = after["score"] - before["score"]
    delta_color = "#166534" if delta >= 0 else "#B42343"

    def card(title, r, extra=""):
        return (f'<div><div class="fa-label">{title}</div>'
                f'<span class="fa-metric-value">{r["level"]}<small> / 4</small>'
                f'<small> &middot; score {r["score"]:.2f}</small>{extra}</span>'
                f'{level_pill(r["level"])}</div>')

    return ('<div class="fa-compare">'
            + card("Before", before)
            + card("After", after, f'<span class="fa-delta" style="color:{delta_color};">{delta:+.2f}</span>')
            + '</div>')


def candidates_html(candidates):
    return "".join(
        f'<div class="fa-candidate"><div class="fa-candidate-head">{level_pill(c["level"])}'
        f'<span class="fa-candidate-score">score {c["score"]:.2f} / 4</span></div>'
        f'<div class="fa-candidate-text">{esc(c["text"])}</div></div>'
        for c in candidates
    )


def batch_table_html(rows):
    body = []
    for i, r in enumerate(rows, 1):
        fg, bg = LEVEL_COLORS[r["level"]]
        status = ('<span class="fa-status fa-status-warn">&#9679; Uncertain</span>' if r["uncertain"]
                  else '<span class="fa-status fa-status-ok">&#9679; Confident</span>')
        body.append(
            f'<tr><td class="num" style="color:#94A3B8;">{i}</td>'
            f'<td><div class="fa-cell-text" title="{esc(r["text"])}">{esc(r["text"])}</div></td>'
            f'<td><span class="fa-level-chip" style="color:{fg};background:{bg};">{r["level"]}</span></td>'
            f'<td style="white-space:nowrap;">{esc(r["name"])}</td>'
            f'<td class="num"><span class="fa-mini-bar"><span style="width:{r["confidence"] * 100:.0f}%;"></span></span>'
            f'{r["confidence"] * 100:.1f}%</td>'
            f'<td class="num">{r["score"]:.2f}</td>'
            f'<td>{status}</td></tr>'
        )
    return ('<div class="fa-table-wrap"><table class="fa-table"><thead><tr>'
            '<th>#</th><th>Text</th><th>Predicted level</th><th>Category</th>'
            '<th>Confidence</th><th>Expected score</th><th>Prediction status</th>'
            f'</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def batch_summary_html(rows):
    n = len(rows)
    uncertain = sum(r["uncertain"] for r in rows)
    mean_score = sum(r["score"] for r in rows) / n
    mean_conf = sum(r["confidence"] for r in rows) / n
    return ('<div class="fa-summary">'
            f'<div><b>{n}</b>Texts analyzed</div>'
            f'<div><b>{mean_score:.2f}</b>Average expected score</div>'
            f'<div><b>{mean_conf * 100:.1f}%</b>Average confidence</div>'
            f'<div><b>{uncertain}</b>Uncertain predictions</div>'
            '</div>')


EMPTY_SINGLE = ('<div class="fa-empty"><div class="fa-empty-title">No analysis yet</div>'
                '<div class="fa-empty-text">Enter a message above and select Analyze to see its predicted '
                'formality level, confidence and expected score.</div></div>')
EMPTY_BATCH = ('<div class="fa-empty"><div class="fa-empty-title">No batch results yet</div>'
               '<div class="fa-empty-text">Paste several messages, one per line, to compare their '
               'formality side by side.</div></div>')


# ---------- State & callbacks ----------

for key, default in {"single_text": "", "single_result": None, "single_error": None,
                     "batch_text": "", "batch_results": None, "batch_error": None,
                     "rewrite": None, "rewrite_error": None, "rewrite_tried": False}.items():
    st.session_state.setdefault(key, default)


def reset_rewrite():
    st.session_state.rewrite = None
    st.session_state.rewrite_error = None
    st.session_state.rewrite_tried = False


def clear_single():
    st.session_state.single_text = ""
    st.session_state.single_result = None
    st.session_state.single_error = None
    reset_rewrite()


def run_rewrite(text, llm_model, n_versions):
    """Ask Llama (Ollama) for a formal version; store the result or the error in session_state."""
    st.session_state.rewrite_tried = True
    st.session_state.rewrite = None
    st.session_state.rewrite_error = None
    try:
        with st.spinner(f"{llm_model} is rewriting your message…"):
            st.session_state.rewrite = formalize(text, predict_batch, n=n_versions, model=llm_model)
    except ollama.ResponseError as exc:
        st.session_state.rewrite_error = (
            "error", "Ollama error.",
            f"{exc.error}. Did you run `ollama pull {llm_model}`?")
    except Exception as exc:  # noqa: BLE001 - usually Ollama is not running
        st.session_state.rewrite_error = (
            "error", "Could not reach Ollama.",
            f"Make sure the Ollama app is running, then try again. Details: {type(exc).__name__}: {exc}")


def clear_batch():
    st.session_state.batch_text = ""
    st.session_state.batch_results = None
    st.session_state.batch_error = None


# ---------- Page ----------

st.set_page_config(page_title="Formality AI — Text Formality Analyzer",
                   page_icon=":material/text_fields:", layout="centered")
st.html(CSS)

st.html("""
<nav class="fa-nav" aria-label="Main">
  <a class="fa-brand" href="#analyzer"><span class="fa-mark">F<span>a</span></span>
    <span class="fa-brand-name">Formality AI</span></a>
  <div class="fa-links"><a href="#analyzer">Analyzer</a><a href="#levels">Levels</a><a href="#about">About</a></div>
</nav>
<section class="fa-hero" id="analyzer">
  <span class="fa-eyebrow">English text &middot; 4-level scale</span>
  <h1>Understand the formality of your text.</h1>
  <p>Analyze written content and estimate its formality level using machine learning.</p>
</section>
""")

# Load the model up front so that problems are reported before the first analysis.
model_error = None
try:
    with st.spinner("Loading model…"):
        load_model()
except Exception as exc:  # noqa: BLE001 - shown to the user
    model_error = f"{type(exc).__name__}: {exc}"

with st.container(key="analyzer_card"):
    if model_error:
        st.html(alert("error", "The model could not be loaded.",
                      f"Check that the trained model exists in {MODEL_DIR}. Details: {model_error}"))

    tab_single, tab_batch = st.tabs(["Single text", "Batch analysis"])

    # ----- Single text -----
    with tab_single:
        st.text_area(
            "Message",
            key="single_text",
            height=170,
            max_chars=MAX_CHARS,
            placeholder="Paste or type an English message, e.g. an email, a chat reply or a support "
                        "request. Example: Could you please send me the report when you have a moment?",
        )
        c_btn1, c_btn2, c_hint = st.columns([1.1, 1, 3.2], vertical_alignment="center")
        analyze = c_btn1.button("Analyze", type="primary", key="analyze_single",
                                disabled=bool(model_error), width="stretch")
        c_btn2.button("Clear", key="clear_single", on_click=clear_single, width="stretch")
        n_chars = len(st.session_state.single_text)
        c_hint.html(f'<div class="fa-hint fa-hint-right">{n_chars:,} / {MAX_CHARS:,} characters '
                    f'&middot; texts are truncated to {MAX_LENGTH} tokens</div>')

        if analyze:
            text = st.session_state.single_text
            if not text.strip():
                st.session_state.single_result = None
                st.session_state.single_error = ("info", "Nothing to analyze.",
                                                 "Enter a message in the text box first.")
            else:
                try:
                    with st.spinner("Analyzing text…"):
                        st.session_state.single_result = {"text": text, **describe(predict(text))}
                    st.session_state.single_error = None
                    reset_rewrite()
                except Exception as exc:  # noqa: BLE001
                    st.session_state.single_result = None
                    st.session_state.single_error = ("error", "The analysis failed.",
                                                     f"{type(exc).__name__}: {exc}")

        if st.session_state.single_error:
            st.html(alert(*st.session_state.single_error))
        elif st.session_state.single_result:
            result = st.session_state.single_result
            st.html(result_html(result))

            # ----- Rewrite with Llama (Ollama) -----
            if result["level"] == 4:
                st.html(alert("info", "Already formal.", "Your message is already at the highest level."))
            elif formalize is None:
                st.html(alert("info", "Rewriting unavailable.",
                              f"Install the Ollama client with `pip install ollama` to get a formal version. "
                              f"Details: {OLLAMA_IMPORT_ERROR}"))
            else:
                if result["level"] <= 2:
                    notice = alert("warn", "This message may sound impolite or too blunt.",
                                   "Want a more formal version?")
                else:
                    notice = alert("info", "This message is fairly polite.",
                                   "You can still make it more formal.")
                st.html('<div class="fa-rewrite-head"><div class="fa-rewrite-title">Formal rewrite</div>'
                        f'{notice}</div>')

                r_btn1, r_btn2, r_hint = st.columns([1.1, 1, 3.2], vertical_alignment="center")
                clicked = r_btn1.button("Make it formal", type="primary", key="make_formal",
                                        width="stretch")
                with r_btn2.popover("Settings", icon=":material/tune:", width="stretch"):
                    llm_model = st.text_input("Ollama model", LLM_MODEL, key="llm_model")
                    n_versions = st.slider("Versions generated per attempt", 1, 3, 2, key="n_versions")
                    auto_rewrite = st.toggle("Auto-rewrite impolite messages", value=False,
                                             key="auto_rewrite")
                r_hint.html(f'<div class="fa-hint fa-hint-right">{esc(llm_model)} &middot; '
                            f'{n_versions} version{"s" if n_versions != 1 else ""} per attempt</div>')

                auto = auto_rewrite and result["level"] == 1 and not st.session_state.rewrite_tried
                if clicked or auto:
                    run_rewrite(result["text"], llm_model, n_versions)

                if st.session_state.rewrite_error:
                    st.html(alert(*st.session_state.rewrite_error))

                rewrite = st.session_state.rewrite
                if rewrite:
                    best = rewrite["best"]
                    st.html(compare_html(result, best))
                    st.text_area("Rewritten message (you can edit or copy it)", best["text"], height=130)
                    if not best["reached"]:
                        st.html(alert("warn", "Level 4 not reached.",
                                      "No version reached level 4 exactly; this is the most formal one."))
                    others = rewrite["candidates"][1:]
                    if others:
                        with st.expander(f"Other versions ({len(others)})"):
                            st.html(candidates_html(others))
        else:
            st.html(EMPTY_SINGLE)

    # ----- Batch -----
    with tab_batch:
        st.text_area(
            "Messages (one per line)",
            key="batch_text",
            height=170,
            placeholder="Enter one message per line, for example:\n"
                        "Could you please explain your approach?\n"
                        "The meeting is at 3 pm.\n"
                        "Are you serious? This is the third time I have to ask you.",
        )
        b_btn1, b_btn2, b_hint = st.columns([1.1, 1, 3.2], vertical_alignment="center")
        analyze_batch = b_btn1.button("Analyze all", type="primary", key="analyze_batch",
                                      disabled=bool(model_error), width="stretch")
        b_btn2.button("Clear", key="clear_batch", on_click=clear_batch, width="stretch")
        n_lines = sum(1 for line in st.session_state.batch_text.splitlines() if line.strip())
        b_hint.html(f'<div class="fa-hint fa-hint-right">{n_lines} message{"s" if n_lines != 1 else ""} '
                    f'&middot; up to {MAX_BATCH_ITEMS} per batch</div>')

        if analyze_batch:
            texts = [line.strip() for line in st.session_state.batch_text.splitlines() if line.strip()]
            if not texts:
                st.session_state.batch_results = None
                st.session_state.batch_error = ("info", "Nothing to analyze.",
                                                "Enter at least one message, one per line.")
            elif len(texts) > MAX_BATCH_ITEMS:
                st.session_state.batch_results = None
                st.session_state.batch_error = ("info", "Too many messages.",
                                                f"A batch can contain up to {MAX_BATCH_ITEMS} messages; "
                                                f"you entered {len(texts)}.")
            else:
                try:
                    rows = []
                    progress = st.progress(0.0, text="Analyzing messages…")
                    for i, t in enumerate(texts, 1):
                        rows.append({"text": t, **describe(predict(t))})
                        progress.progress(i / len(texts), text=f"Analyzing messages… {i}/{len(texts)}")
                    progress.empty()
                    st.session_state.batch_results = rows
                    st.session_state.batch_error = None
                except Exception as exc:  # noqa: BLE001
                    st.session_state.batch_results = None
                    st.session_state.batch_error = ("error", "The analysis failed.",
                                                    f"{type(exc).__name__}: {exc}")

        if st.session_state.batch_error:
            st.html(alert(*st.session_state.batch_error))
        elif st.session_state.batch_results:
            rows = st.session_state.batch_results
            st.html(batch_summary_html(rows) + batch_table_html(rows))
            csv = pd.DataFrame([{
                "text": r["text"], "level": r["level"], "name": r["name"],
                "confidence": round(r["confidence"], 3), "score": round(r["score"], 2),
                "uncertain": r["uncertain"],
            } for r in rows]).to_csv(index=False).encode("utf-8")
            st.download_button("Download CSV", csv, file_name="formality_results.csv",
                               mime="text/csv", key="download_batch")
        else:
            st.html(EMPTY_BATCH)

# ----- Levels reference -----
levels_html = "".join(
    f'<div class="fa-level-card"><div class="fa-level-card-head">'
    f'<span class="fa-level-chip" style="color:{LEVEL_COLORS[i][0]};background:{LEVEL_COLORS[i][1]};">{i}</span>'
    f'<span class="fa-level-card-name">{esc(LEVEL_NAMES[i])}</span></div>'
    f'<p>{esc(LEVEL_DESCRIPTIONS[i])}</p></div>'
    for i in range(1, 5)
)
st.html(f'<div class="fa-section-title" id="levels">Formality levels</div><div class="fa-levels">{levels_html}</div>')

# ----- About -----
metrics = load_test_metrics()
if metrics:
    kv = ("<div class='fa-kv'>"
          f"<div><b>{metrics.get('_accuracy', 0) * 100:.1f}%</b>Accuracy</div>"
          f"<div><b>{metrics.get('_f1_macro', 0):.3f}</b>Macro F1</div>"
          f"<div><b>{metrics.get('_qwk', 0):.3f}</b>Quadratic weighted kappa</div>"
          f"<div><b>{metrics.get('_mae', 0):.3f}</b>Mean absolute error</div>"
          "</div>")
else:
    kv = "<p>Test metrics are not available.</p>"

st.html(f"""
<div class="fa-section-title" id="about">About the model</div>
<div class="fa-about">
  <div class="fa-panel">
    <h3>How it works</h3>
    <p>Formality AI uses RoBERTa-base fine-tuned on the Intel/polite-guard dataset to classify English text
    into four levels. The predicted level is the most probable class; the expected score is the
    probability-weighted average of the levels, giving a finer position on the 1–4 scale.</p>
    <p>Predictions with confidence below {CONFIDENCE_THRESHOLD * 100:.0f}% are flagged as uncertain.
    The model was trained on synthetic English texts and is less reliable on informal human writing.</p>
    <p>Formal rewrites are generated by Llama through Ollama, then checked by the classifier:
    the version that reaches level 4 with the highest probability is shown first.</p>
  </div>
  <div class="fa-panel">
    <h3>Test set performance</h3>
    {kv}
  </div>
</div>
<div class="fa-footer"><span>Formality AI</span><span>RoBERTa-base &middot; Intel/polite-guard</span></div>
""")
