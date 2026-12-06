"""Visual theme for the Streamlit app (Stage A).

One stylesheet, injected once from ``app/main.py``, so every page shares the
same tokens, type scale and controls. The landing page classes are prefixed
``fs-`` and are only used by ``app/landing.py``.

Rules kept deliberately: no JavaScript, no new dependencies, and no selector
that changes behaviour. Hiding the Streamlit toolbar is cosmetic only.
"""
from __future__ import annotations

import streamlit as st

# The sidebar mark: a review queue with one flagged row.
MARK_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" role="img" aria-label="Fraud Screening">
  <rect x="1" y="1" width="62" height="62" rx="16" fill="#0F5D52" stroke="#2C7A6D" stroke-width="2"/>
  <path d="M17 21h19M17 32h27M17 43h13" stroke="#F1F3F0" stroke-width="5" stroke-linecap="round"/>
  <circle cx="46" cy="21" r="4.5" fill="#D1432F"/>
</svg>
"""

WORDMARK_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 210 40" width="210" height="40" role="img" aria-label="Fraud Screening">
  <rect x="0" y="3" width="34" height="34" rx="9" fill="#0F5D52" stroke="#2C7A6D" stroke-width="1.5"/>
  <path d="M9 13h11M9 20h15M9 27h8" stroke="#F1F3F0" stroke-width="2.8" stroke-linecap="round"/>
  <circle cx="26" cy="13" r="2.6" fill="#D1432F"/>
  <text x="44" y="27" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="600" fill="#F1F3F0" letter-spacing="-0.2">Fraud Screening</text>
</svg>
"""

_FONTS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Instrument+Sans:ital,wght@0,400..700;1,400..700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
"""

_CSS = """
:root {
  --fs-ink: #0E1B18;
  --fs-ink-2: #1B302A;
  --fs-bone: #F1F3F0;
  --fs-surface: #FFFFFF;
  --fs-pine: #0F5D52;
  --fs-pine-deep: #0A4139;
  --fs-signal: #C8402C;
  --fs-signal-deep: #B33522;
  --fs-muted: #5C6B66;
  --fs-line: #DCE2DE;
  --fs-heading: "Space Grotesk", "Instrument Sans", "Segoe UI", system-ui, sans-serif;
  --fs-sans: "Instrument Sans", "Segoe UI", system-ui, -apple-system, sans-serif;
  --fs-mono: "IBM Plex Mono", "SFMono-Regular", Consolas, monospace;
}

/* ── base ─────────────────────────────────────────────────────────────── */
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
  font-family: var(--fs-sans);
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}
[data-testid="stAppViewContainer"] {
  background: var(--fs-bone);
  color: var(--fs-ink);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { background: transparent; }
[data-testid="stDecoration"] { display: none; }
#MainMenu, footer { visibility: hidden; }
.block-container {
  max-width: 1280px;
  padding-top: 5.5rem;
  padding-bottom: 4rem;
}

h1, h2, h3, h4,
[data-testid="stHeadingWithActionElements"] h1,
[data-testid="stHeadingWithActionElements"] h2,
[data-testid="stHeadingWithActionElements"] h3,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {
  font-family: var(--fs-heading) !important;
  font-weight: 500 !important;
  color: var(--fs-ink);
  letter-spacing: -0.02em;
}
h1 { font-size: clamp(2rem, 3.2vw, 2.75rem); line-height: 1.04; }
h2 { font-size: clamp(1.45rem, 2.1vw, 1.9rem); line-height: 1.1; }
h3 { font-size: 1.3rem; }

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
  line-height: 1.6;
}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
  color: var(--fs-muted);
}
a { color: var(--fs-pine); }

/* ── sidebar ──────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: var(--fs-ink);
  border-right: 1px solid rgba(241, 243, 240, 0.08);
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
  color: #DCE5DF;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
  color: rgba(220, 229, 223, 0.6);
}
[data-testid="stSidebarNav"] { padding: 0.25rem 0.6rem 1rem; }
[data-testid="stSidebarNav"] ul { gap: 0.12rem; }
[data-testid="stSidebarNavLink"] {
  border-radius: 9px;
  padding: 0.5rem 0.7rem;
  transition: background 0.15s ease;
}
[data-testid="stSidebarNavLink"]:hover { background: rgba(241, 243, 240, 0.06); }
[data-testid="stSidebarNavLink"][aria-current="page"] {
  background: rgba(15, 93, 82, 0.55);
}
[data-testid="stSidebarNavLink"][aria-current="page"] span { color: #FFFFFF; }
[data-testid="stSidebarHeader"] { padding: 1rem 0.85rem 0.6rem; }
[data-testid="stLogo"] { height: 2.2rem; }
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
[data-testid="stSidebarCollapseButton"] span {
  color: rgba(241, 243, 240, 0.55) !important;
}
[data-testid="stSidebarCollapseButton"] button:hover {
  background: rgba(241, 243, 240, 0.08);
}

/* ── metrics ──────────────────────────────────────────────────────────── */
[data-testid="stMetric"] {
  background: var(--fs-surface);
  border: 1px solid var(--fs-line);
  border-radius: 14px;
  padding: 1rem 1.1rem;
  box-shadow: none;
}
[data-testid="stMetricValue"] {
  font-family: var(--fs-mono);
  font-size: 1.55rem;
  font-weight: 500;
  color: var(--fs-ink);
  letter-spacing: -0.03em;
}
[data-testid="stMetricLabel"] {
  font-family: var(--fs-sans);
  font-size: 0.78rem;
  color: var(--fs-muted);
}
[data-testid="stMetricDelta"] {
  font-family: var(--fs-mono);
  font-size: 0.75rem;
}

/* ── tabs ─────────────────────────────────────────────────────────────── */
[data-testid="stTabs"] [role="tablist"] {
  gap: 0.2rem;
  border-bottom: 1px solid var(--fs-line);
  padding-bottom: 0.4rem;
}
[data-testid="stTab"] {
  border-radius: 8px;
  padding: 0.4rem 0.8rem;
  color: var(--fs-muted);
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease;
}
[data-testid="stTab"]:hover {
  background: #E8EDE9;
  color: var(--fs-ink);
}
[data-testid="stTab"][aria-selected="true"] { background: #E3EAE6; }
[data-testid="stTab"][aria-selected="true"] p {
  color: var(--fs-pine-deep);
  font-weight: 600;
}
[data-testid="stTab"] .react-aria-SelectionIndicator { display: none; }

/* ── controls ─────────────────────────────────────────────────────────── */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
  border-radius: 9px;
  border: 1px solid var(--fs-line);
  font-family: var(--fs-sans);
  font-weight: 600;
  transition: background 0.15s ease, border-color 0.15s ease, transform 0.15s ease;
}
.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
  border-color: var(--fs-pine);
}
.stButton > button:active,
.stDownloadButton > button:active,
.stFormSubmitButton > button:active { transform: translateY(1px); }

[data-testid="stBaseButton-primary"],
button[kind="primary"] {
  background: var(--fs-pine);
  border-color: var(--fs-pine);
  color: #FFFFFF;
}
[data-testid="stBaseButton-primary"]:hover,
button[kind="primary"]:hover {
  background: var(--fs-pine-deep);
  border-color: var(--fs-pine-deep);
}
[data-testid="stBaseButton-primary"] p,
button[kind="primary"] p { color: #FFFFFF; }

[data-baseweb="input"],
[data-baseweb="select"] > div,
[data-baseweb="textarea"] {
  border-radius: 9px !important;
}
[data-baseweb="input"]:focus-within,
[data-baseweb="select"] > div:focus-within,
[data-baseweb="textarea"]:focus-within {
  border-color: var(--fs-pine) !important;
  box-shadow: 0 0 0 3px rgba(15, 93, 82, 0.12) !important;
}
[data-testid="stForm"] {
  background: var(--fs-surface);
  border: 1px solid var(--fs-line);
  border-radius: 16px;
  padding: 1.2rem 1.25rem;
}
[data-testid="stFileUploaderDropzone"] {
  background: #F7F8F6;
  border: 1px dashed #B9C6C0;
  border-radius: 12px;
}
[data-testid="stDataFrame"] {
  border: 1px solid var(--fs-line);
  border-radius: 12px;
  overflow: hidden;
}
[data-testid="stExpander"] details {
  background: var(--fs-surface);
  border: 1px solid var(--fs-line);
  border-radius: 12px;
}
[data-testid="stAlert"] { border-radius: 11px; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
  background-color: #E7EDEF !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
  background-color: #E3EFE8 !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
  background-color: #F7EEE2 !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
  background-color: #F8E7E2 !important;
}

/* ── landing: hero ────────────────────────────────────────────────────── */
.st-key-fs_hero {
  position: relative;
  overflow: hidden;
  background-color: var(--fs-ink);
  background-image:
    linear-gradient(rgba(241, 243, 240, 0.035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(241, 243, 240, 0.035) 1px, transparent 1px);
  background-size: 44px 44px;
  border: 1px solid rgba(241, 243, 240, 0.08);
  border-radius: 26px;
  padding: clamp(1.4rem, 3vw, 2.9rem);
  animation: fs-rise 0.55s cubic-bezier(0.2, 0.7, 0.2, 1) both;
}
@keyframes fs-rise {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: none; }
}
@media (prefers-reduced-motion: reduce) {
  .st-key-fs_hero { animation: none; }
}

.fs-display {
  font-family: var(--fs-heading);
  font-weight: 400;
  font-size: clamp(2.45rem, 4.5vw, 4rem);
  line-height: 0.98;
  letter-spacing: -0.025em;
  color: #F4F6F2;
  margin: 0 0 1.1rem;
}
.fs-lede {
  font-size: clamp(1rem, 1.2vw, 1.12rem);
  line-height: 1.55;
  color: rgba(241, 243, 240, 0.72);
  max-width: 44ch;
  margin: 0;
}

.st-key-fs_hero .stButton > button {
  border-radius: 999px;
  padding: 0.55rem 1.2rem;
}
.st-key-fs_hero [data-testid="stBaseButton-primary"] {
  background: var(--fs-bone);
  border-color: var(--fs-bone);
  color: var(--fs-ink);
}
.st-key-fs_hero [data-testid="stBaseButton-primary"]:hover {
  background: #FFFFFF;
  border-color: #FFFFFF;
}
.st-key-fs_hero [data-testid="stBaseButton-primary"] p { color: var(--fs-ink); }
.st-key-fs_hero [data-testid="stBaseButton-secondary"] {
  background: transparent;
  border-color: rgba(241, 243, 240, 0.28);
  color: #F1F3F0;
}
.st-key-fs_hero [data-testid="stBaseButton-secondary"]:hover {
  border-color: rgba(241, 243, 240, 0.6);
}
.st-key-fs_hero [data-testid="stBaseButton-secondary"] p { color: #F1F3F0; }

/* ── landing: decision card ───────────────────────────────────────────── */
.fs-decision {
  background: rgba(241, 243, 240, 0.045);
  border: 1px solid rgba(241, 243, 240, 0.12);
  border-radius: 18px;
  padding: 1.1rem;
}
.fs-decision-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 0.8rem;
  font-size: 0.72rem;
  color: rgba(241, 243, 240, 0.55);
}
.fs-decision-head b {
  font-family: var(--fs-mono);
  font-weight: 500;
  color: rgba(241, 243, 240, 0.8);
}
.fs-order {
  background: rgba(14, 27, 24, 0.55);
  border: 1px solid rgba(241, 243, 240, 0.08);
  border-radius: 13px;
  padding: 0.9rem 0.95rem;
}
.fs-order + .fs-order { margin-top: 0.55rem; }
.fs-order-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.78rem;
  color: rgba(241, 243, 240, 0.72);
}
.fs-chip {
  font-size: 0.66rem;
  font-weight: 600;
  padding: 0.18rem 0.5rem;
  border-radius: 999px;
}
.fs-chip-risk { background: var(--fs-signal-deep); color: #FFF6F2; }
.fs-chip-ok {
  background: rgba(15, 93, 82, 0.75);
  color: #EAF4EF;
  border: 1px solid rgba(126, 190, 172, 0.3);
}
.fs-times {
  display: flex;
  align-items: flex-end;
  gap: 0.7rem;
  margin: 0.75rem 0 0.7rem;
}
.fs-times span {
  display: block;
  font-size: 0.62rem;
  color: rgba(241, 243, 240, 0.45);
  margin-bottom: 0.15rem;
}
.fs-times b {
  font-family: var(--fs-mono);
  font-weight: 500;
  font-size: 0.82rem;
  color: #F4F6F2;
}
.fs-arrow { color: rgba(241, 243, 240, 0.3); padding-bottom: 0.15rem; }
.fs-score-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 0.72rem;
  color: rgba(241, 243, 240, 0.55);
}
.fs-score-row b {
  font-family: var(--fs-mono);
  font-size: 1.05rem;
  font-weight: 500;
}
.fs-score-risk { color: #FF8E7A; }
.fs-score-ok { color: #8FD3BF; }
.fs-meter {
  height: 4px;
  border-radius: 999px;
  background: rgba(241, 243, 240, 0.1);
  margin-top: 0.45rem;
  overflow: hidden;
}
.fs-meter i {
  display: block;
  height: 100%;
  border-radius: 999px;
  background: var(--fs-signal);
}
.fs-meter i.fs-meter-ok { background: #3E9C86; }
.fs-decision-foot {
  margin: 0.8rem 0 0;
  font-size: 0.68rem;
  color: rgba(241, 243, 240, 0.4);
}

/* ── landing: stat strip ──────────────────────────────────────────────── */
.fs-stats {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  margin: 1.1rem 0 3.2rem;
  background: var(--fs-surface);
  border: 1px solid var(--fs-line);
  border-radius: 18px;
  overflow: hidden;
}
.fs-stat { padding: 1.1rem 1.25rem; border-left: 1px solid var(--fs-line); }
.fs-stat:first-child { border-left: 0; }
.fs-stat b {
  display: block;
  font-family: var(--fs-mono);
  font-size: clamp(1.25rem, 1.8vw, 1.6rem);
  font-weight: 500;
  letter-spacing: -0.03em;
  color: var(--fs-ink);
}
.fs-stat span {
  display: block;
  margin-top: 0.25rem;
  font-size: 0.75rem;
  color: var(--fs-muted);
}

/* ── landing: sections and routes ─────────────────────────────────────── */
.fs-section { margin: 0 0 1.1rem; }
.fs-section-title {
  font-family: var(--fs-heading);
  font-size: clamp(1.6rem, 2.4vw, 2.1rem);
  line-height: 1.05;
  margin: 0 0 0.35rem;
  color: var(--fs-ink);
}
.fs-section-lede {
  font-size: 0.95rem;
  color: var(--fs-muted);
  margin: 0;
  max-width: 60ch;
}

.st-key-fs_route_score,
.st-key-fs_route_data,
.st-key-fs_route_model {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  border-radius: 20px;
  padding: 1.5rem;
  min-height: 236px;
}
.st-key-fs_route_score {
  background: var(--fs-pine);
  border: 1px solid var(--fs-pine);
}
.st-key-fs_route_data,
.st-key-fs_route_model {
  background: var(--fs-surface);
  border: 1px solid var(--fs-line);
}
.fs-route-title {
  font-family: var(--fs-heading);
  font-size: 1.55rem;
  line-height: 1.1;
  margin: 0 0 0.45rem;
  color: var(--fs-ink);
}
.fs-route-body {
  font-size: 0.9rem;
  line-height: 1.5;
  color: var(--fs-muted);
  margin: 0 0 1rem;
  max-width: 30ch;
}
.st-key-fs_route_score .fs-route-title { color: #F4F6F2; }
.st-key-fs_route_score .fs-route-body { color: rgba(241, 243, 240, 0.72); }
.st-key-fs_route_score .stButton > button {
  background: var(--fs-bone);
  border-color: var(--fs-bone);
  color: var(--fs-ink);
}
.st-key-fs_route_score .stButton > button p { color: var(--fs-ink); }

/* ── landing: steps ───────────────────────────────────────────────────── */
.fs-steps {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 1rem;
  margin: 0.5rem 0 3.2rem;
}
.fs-step { border-top: 1px solid var(--fs-line); padding-top: 0.9rem; }
.fs-step b {
  display: block;
  font-family: var(--fs-mono);
  font-size: 0.72rem;
  font-weight: 500;
  color: var(--fs-pine);
  margin-bottom: 0.45rem;
}
.fs-step h3 {
  font-family: var(--fs-sans);
  font-size: 0.95rem;
  font-weight: 650;
  letter-spacing: 0;
  margin: 0 0 0.3rem;
}
.fs-step p {
  font-size: 0.82rem;
  line-height: 1.5;
  color: var(--fs-muted);
  margin: 0;
}

/* ── landing: honest band and footer ──────────────────────────────────── */
.st-key-fs_honest {
  background: #E7ECE8;
  border: 1px solid var(--fs-line);
  border-radius: 20px;
  padding: clamp(1.4rem, 2.5vw, 2.2rem);
  margin-bottom: 2.6rem;
}
.fs-honest-title {
  font-family: var(--fs-heading);
  font-size: clamp(1.5rem, 2.2vw, 2rem);
  line-height: 1.1;
  margin: 0 0 0.5rem;
  color: var(--fs-ink);
}
.fs-honest-body {
  font-size: 0.92rem;
  line-height: 1.6;
  color: var(--fs-ink-2);
  margin: 0;
  max-width: 70ch;
}
.fs-honest-note {
  margin: 0.8rem 0 0;
  font-size: 0.78rem;
  color: var(--fs-muted);
}
.st-key-fs_honest .stButton > button { margin-top: 1rem; }

.fs-footer {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.5rem;
  border-top: 1px solid var(--fs-line);
  padding-top: 1.2rem;
  font-size: 0.75rem;
  color: var(--fs-muted);
}
.fs-footer b {
  font-family: var(--fs-mono);
  font-weight: 500;
  color: var(--fs-ink);
}

/* ── top navigation ───────────────────────────────────────────────────── */
[data-testid="stHeader"] {
  background: var(--fs-bone);
  border-bottom: 1px solid var(--fs-line);
}
[data-testid="stTopNavSection"] { gap: 0.15rem; }
[data-testid="stTopNavLink"] [data-testid="stIconMaterial"] { display: none !important; }
[data-testid="stTopNavLink"] > span:first-child { display: none !important; }
[data-testid="stTopNavLink"] > span:last-child::after { content: none !important; display: none !important; }
[data-testid="stTopNavLink"] {
  display: flex !important;
  align-items: center;
  justify-content: center !important;
  height: 34px !important;
  padding: 0 !important;
  border-radius: 0 !important;
  box-sizing: border-box;
  gap: 0 !important;
  background: transparent !important;
  line-height: 1;
}
[data-testid="stTopNavLink"] > span:last-child {
  display: flex !important;
  align-items: center;
  justify-content: center;
  width: 100%;
  height: 100%;
}
[data-testid="stTopNavLink"] p {
  margin: 0 !important;
  padding: 0.38rem 0.75rem;
  border-radius: 8px;
  line-height: 1 !important;
  font-family: var(--fs-sans) !important;
  font-size: 0.9rem !important;
  color: var(--fs-muted) !important;
  transition: background 0.15s ease, color 0.15s ease;
}
[data-testid="stTopNavLink"]:hover p {
  background: #E7ECE8;
  color: var(--fs-ink) !important;
}
[data-testid="stTopNavLink"][aria-current="page"] p {
  background: #E3EAE6;
  font-weight: 600 !important;
  color: var(--fs-pine-deep) !important;
}
[data-testid="stTopNavPopover"] {
  border: 1px solid var(--fs-line);
  border-radius: 12px;
  background: var(--fs-surface);
}

/* ── landing v2 ───────────────────────────────────────────────────────── */
.st-key-fs_hero {
  background: none !important;
  border: 0 !important;
  padding: 0 !important;
  animation: none !important;
}
.st-key-fs_hero .stButton > button,
.st-key-fs_cta .stButton > button {
  border-radius: 9px;
  padding: 0.55rem 1.05rem;
}
.st-key-fs_hero [data-testid="stBaseButton-primary"] { background: var(--fs-pine); border-color: var(--fs-pine); }
.st-key-fs_hero [data-testid="stBaseButton-primary"] p { color: #FFFFFF; }
.st-key-fs_hero [data-testid="stBaseButton-secondary"] {
  background: transparent;
  border-color: var(--fs-line);
}
.st-key-fs_hero [data-testid="stBaseButton-secondary"] p { color: var(--fs-ink); }

.fs-eyebrow {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 0.8rem;
  color: var(--fs-muted);
  margin: 0 0 1rem;
}
.fs-dot {
  width: 6px;
  height: 6px;
  border-radius: 999px;
  background: var(--fs-signal);
  display: inline-block;
}
.fs-display {
  font-family: var(--fs-heading);
  font-weight: 500;
  font-size: clamp(2.4rem, 4.2vw, 3.7rem);
  line-height: 1.02;
  letter-spacing: -0.035em;
  color: var(--fs-ink);
  margin: 0 0 1.1rem;
}
.fs-lede {
  font-size: clamp(1rem, 1.2vw, 1.1rem);
  line-height: 1.6;
  color: var(--fs-muted);
  max-width: 46ch;
  margin: 0 0 1.6rem;
}

/* queue panel: the one rich moment */
.fs-queue {
  background: var(--fs-ink);
  border: 1px solid var(--fs-ink-2);
  border-radius: 18px;
  padding: 1.25rem;
  color: #F1F3F0;
}
.fs-queue-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.78rem;
  color: rgba(241, 243, 240, 0.55);
  margin-bottom: 0.4rem;
}
.fs-live { display: flex; align-items: center; gap: 0.4rem; font-size: 0.72rem; color: #8FD3BF; }
.fs-live i { width: 6px; height: 6px; border-radius: 999px; background: #3E9C86; display: inline-block; }
.fs-row {
  display: grid;
  grid-template-columns: auto 1fr auto;
  gap: 0.9rem;
  align-items: center;
  padding: 0.8rem 0;
  border-top: 1px solid rgba(241, 243, 240, 0.09);
}
.fs-row-id b {
  display: block;
  font-family: var(--fs-mono);
  font-size: 0.8rem;
  font-weight: 500;
  color: #F4F6F2;
}
.fs-row-id span {
  display: block;
  margin-top: 0.15rem;
  font-family: var(--fs-mono);
  font-size: 0.66rem;
  color: rgba(241, 243, 240, 0.4);
}
.fs-row-mid span {
  display: block;
  margin-top: 0.4rem;
  font-size: 0.7rem;
  color: rgba(241, 243, 240, 0.45);
}
.fs-row-end { text-align: right; }
.fs-row-end b { display: block; font-family: var(--fs-mono); font-size: 0.95rem; font-weight: 500; }
.fs-score-risk { color: #FF8E7A; }
.fs-score-ok { color: #8FD3BF; }
.fs-meter { height: 3px; border-radius: 999px; background: rgba(241, 243, 240, 0.12); overflow: hidden; }
.fs-meter i { display: block; height: 100%; border-radius: 999px; background: var(--fs-signal); }
.fs-meter i.fs-meter-ok { background: #3E9C86; }
.fs-chip {
  display: inline-block;
  margin-top: 0.35rem;
  font-size: 0.66rem;
  font-weight: 600;
  padding: 0.14rem 0.45rem;
  border-radius: 6px;
}
.fs-chip-risk { background: rgba(200, 64, 44, 0.18); color: #FF9E8C; border: 1px solid rgba(200, 64, 44, 0.35); }
.fs-chip-ok { background: rgba(62, 156, 134, 0.16); color: #8FD3BF; border: 1px solid rgba(62, 156, 134, 0.3); }
.fs-queue-foot {
  margin-top: 0.7rem;
  padding-top: 0.7rem;
  border-top: 1px solid rgba(241, 243, 240, 0.09);
  font-size: 0.68rem;
  color: rgba(241, 243, 240, 0.38);
}

.fs-divider { height: 1px; background: var(--fs-line); margin: 3.5rem 0 0; }
.fs-section-head { margin: 0 0 1.6rem; }
.fs-section-title {
  font-family: var(--fs-heading);
  font-size: clamp(1.6rem, 2.4vw, 2.15rem);
  line-height: 1.08;
  margin: 0;
  color: var(--fs-ink);
}
.fs-section-lede {
  font-size: 0.95rem;
  line-height: 1.65;
  color: var(--fs-muted);
  margin: 0.9rem 0 0;
  max-width: 56ch;
}

/* features */
.fs-features {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 1.25rem;
  margin-bottom: 4rem;
}
.fs-feature { border-top: 1px solid var(--fs-line); padding-top: 1rem; }
.fs-feature-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  border-radius: 11px;
  background: #DFE9E3;
  border: 1px solid #C6D6CD;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.7);
  font-family: var(--fs-mono);
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.02em;
  line-height: 1;
  color: var(--fs-pine-deep);
  margin-bottom: 1rem;
}
.fs-feature h3 {
  font-family: var(--fs-sans);
  font-size: 0.95rem;
  font-weight: 600;
  letter-spacing: 0;
  line-height: 1.35;
  margin: 0 0 0.45rem;
}
.fs-feature p { font-size: 0.84rem; line-height: 1.55; color: var(--fs-muted); margin: 0; }

/* product overview */
.st-key-fs_overview { margin-bottom: 4rem; }
.fs-overview-copy .fs-section-title { margin-bottom: 0.2rem; }
.fs-list { margin: 1.3rem 0 0; padding: 0; list-style: none; }
.fs-list li {
  position: relative;
  padding-left: 1.1rem;
  margin-bottom: 0.65rem;
  font-size: 0.88rem;
  line-height: 1.5;
  color: var(--fs-muted);
}
.fs-list li::before {
  content: "";
  position: absolute;
  left: 0;
  top: 0.55rem;
  width: 5px;
  height: 5px;
  border-radius: 999px;
  background: var(--fs-pine);
}
.fs-list b { color: var(--fs-ink); font-weight: 600; }

.fs-table-wrap {
  background: var(--fs-surface);
  border: 1px solid var(--fs-line);
  border-radius: 16px;
  padding: 1.1rem 1.2rem;
}
.fs-table-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 0.78rem;
  color: var(--fs-muted);
  margin-bottom: 0.5rem;
}
.fs-table { width: 100%; border-collapse: collapse; }
.fs-table th {
  text-align: left;
  font-size: 0.7rem;
  font-weight: 500;
  color: var(--fs-muted);
  padding: 0.45rem 0;
  border-bottom: 1px solid var(--fs-line);
}
.fs-table td { padding: 0.55rem 0; border-bottom: 1px solid #EDF1EE; font-size: 0.85rem; }
.fs-table tr:last-child td { border-bottom: 0; }
.fs-mono { font-family: var(--fs-mono); font-size: 0.8rem !important; }
.fs-table td .fs-chip { margin-top: 0; }
.fs-empty { color: var(--fs-muted); text-align: center; }
.fs-table-foot { margin-top: 0.7rem; font-size: 0.72rem; color: var(--fs-muted); }

/* how it works */
.fs-steps {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 1.25rem;
  margin-bottom: 4rem;
}
.fs-step { border-top: 1px solid var(--fs-line); padding-top: 1rem; }
.fs-step b {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  border-radius: 11px;
  background: #DFE9E3;
  border: 1px solid #C6D6CD;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.7);
  font-family: var(--fs-mono);
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.02em;
  line-height: 1;
  color: var(--fs-pine-deep);
  margin-bottom: 1rem;
}
.fs-step h3 {
  font-family: var(--fs-sans);
  font-size: 0.95rem;
  font-weight: 600;
  letter-spacing: 0;
  margin: 0 0 0.35rem;
}
.fs-step p { font-size: 0.84rem; line-height: 1.55; color: var(--fs-muted); margin: 0; }

/* call to action */
.st-key-fs_cta {
  background: var(--fs-ink);
  border: 1px solid var(--fs-ink-2);
  border-radius: 20px;
  padding: clamp(1.5rem, 3vw, 2.4rem);
  margin: 0 0 3rem;
}
.fs-cta-title {
  font-family: var(--fs-heading);
  font-size: clamp(1.6rem, 2.4vw, 2.1rem);
  line-height: 1.05;
  color: #F4F6F2;
  margin: 0 0 0.5rem;
}
.fs-cta-lede { font-size: 0.92rem; line-height: 1.55; color: rgba(241, 243, 240, 0.62); margin: 0; max-width: 52ch; }
.st-key-fs_cta [data-testid="stBaseButton-primary"] { background: var(--fs-bone); border-color: var(--fs-bone); }
.st-key-fs_cta [data-testid="stBaseButton-primary"] p { color: var(--fs-ink); }

/* footer */
.fs-footer {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1rem;
  border-top: 1px solid var(--fs-line);
  padding-top: 1.4rem;
  padding-bottom: 1rem;
}
.fs-footer-brand b {
  display: block;
  font-family: var(--fs-heading);
  font-size: 1.1rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: var(--fs-ink);
}
.fs-footer-brand span { display: block; margin-top: 0.2rem; font-size: 0.75rem; color: var(--fs-muted); }
.fs-footer-stats { display: flex; gap: 1.5rem; font-size: 0.75rem; color: var(--fs-muted); }
.fs-footer-stats b { font-family: var(--fs-mono); font-weight: 500; color: var(--fs-ink); }

/* ── responsive ───────────────────────────────────────────────────────── */
@media (min-width: 641px) {
  /* Top navigation replaces the rail on desktop; the drawer stays for mobile. */
  [data-testid="stSidebar"] { display: none !important; }
}
@media (max-width: 900px) {
  .fs-features, .fs-steps { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 640px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 4.5rem; }
  .fs-features, .fs-steps { grid-template-columns: 1fr; }
  .fs-display { font-size: 2.3rem; }
  .fs-row { grid-template-columns: auto 1fr; }
  .fs-row-end { grid-column: 1 / -1; text-align: left; display: flex; align-items: center; gap: 0.6rem; }
  .fs-row-end .fs-chip { margin-top: 0; }
  .fs-footer { flex-direction: column; align-items: flex-start; }
  .fs-footer-stats { flex-wrap: wrap; gap: 1rem; }
}
"""


def inject() -> None:
    """Apply the shared stylesheet once per page run."""
    st.markdown(f"<style>{_FONTS}{_CSS}</style>", unsafe_allow_html=True)
