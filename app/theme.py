"""Visual theme for the Streamlit app (Stage A).

One stylesheet, injected once from ``app/main.py``, so every page shares the
same tokens, type scale and controls. The landing page classes are prefixed
``sf-`` and are only used by ``app/landing.py``.

The stylesheet and the landing page's small, accessible reveal/filter script
share the signal-field design. No new dependencies are introduced.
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
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400..700&family=IBM+Plex+Mono:wght@400;500&family=Instrument+Sans:ital,wght@0,400..700;1,400..700&display=swap');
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
  --fs-heading: "Bricolage Grotesque", "Instrument Sans", "Segoe UI", system-ui, sans-serif;
  --fs-sans: "Instrument Sans", "Segoe UI", system-ui, -apple-system, sans-serif;
  --fs-mono: "IBM Plex Mono", "SFMono-Regular", Consolas, monospace;
  --sf-deep: #0A4139;
  --sf-on-deep: #F1F3F0;
  --sf-deep-muted: #A8C2BC;
  --sf-deep-line: #1B5C52;
  --sf-deep-track: #14554B;
  --sf-pine-bar: #4DA897;
  --sf-loud: #D2F841;
  --sf-on-loud: #0E1B18;
  --sf-risk-container: #FBECE9;
  --sf-on-risk-container: #C33E2B;
  --sf-approve-container: #E2ECE8;
  --sf-on-approve-container: #0F5D52;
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
  overflow-x: hidden;
}
[data-testid="stHeader"] {
  background: var(--fs-surface);
  border-bottom: 1px solid var(--fs-line);
}
[data-testid="stToolbar"] { background: transparent; }
[data-testid="stDecoration"] { display: none; }
#MainMenu, footer { visibility: hidden; }
.block-container {
  max-width: 1360px;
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
  font-weight: 600 !important;
  color: var(--fs-ink);
  letter-spacing: -0.025em;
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
  background: var(--fs-surface);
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
  padding: 0.38rem 0.85rem;
  border-radius: 999px;
  line-height: 1 !important;
  font-family: var(--fs-sans) !important;
  font-size: 0.9rem !important;
  font-weight: 500 !important;
  color: var(--fs-muted) !important;
  transition: background 0.12s ease, color 0.12s ease;
}
[data-testid="stTopNavLink"]:hover p {
  background: #EAF1EE;
  color: var(--fs-ink) !important;
}
[data-testid="stTopNavLink"][aria-current="page"] p {
  background: var(--sf-approve-container);
  font-weight: 600 !important;
  color: var(--fs-pine-deep) !important;
}
[data-testid="stTopNavPopover"] {
  border: 1px solid var(--fs-line);
  border-radius: 12px;
  background: var(--fs-surface);
}

/* ── signal field landing ─────────────────────────────────────────────── */
.st-key-sf_hero,
.st-key-sf_cta {
  position: relative;
  isolation: isolate;
  width: 100%;
  max-width: 100%;
  background: transparent !important;
  margin-left: 0;
  margin-right: 0;
  box-sizing: border-box;
}
.st-key-sf_hero::before,
.st-key-sf_cta::before,
.sf-section::before,
.sf-overview::before,
.sf-how::before {
  content: "";
  position: absolute;
  z-index: -1;
  inset-block: 0;
  left: 50%;
  width: 100vw;
  transform: translateX(-50%);
  pointer-events: none;
}
.st-key-sf_hero {
  padding: 5.5rem max(24px, calc((100% - 1200px) / 2)) 3rem;
  margin-top: -5.5rem;
}
.st-key-sf_hero::before {
  background-color: var(--sf-deep);
  background-image:
    linear-gradient(to right, rgba(27, 92, 82, 0.35) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(27, 92, 82, 0.35) 1px, transparent 1px);
  background-size: 64px 64px;
  background-position: 0 0;
  background-repeat: repeat;
  border-bottom: 1px solid var(--sf-deep-line);
}
.st-key-sf_hero {
  color: var(--sf-on-deep);
}
.st-key-sf_hero [data-testid="stHtml"],
.st-key-sf_cta [data-testid="stHtml"] { margin: 0; }
.st-key-sf_hero [data-testid="stColumn"] { min-width: 0; }
.st-key-sf_hero p { color: inherit; }

.sf-hero-copy {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 1.25rem;
}
.sf-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.25rem 0.75rem;
  border: 1px solid var(--sf-deep-line);
  border-radius: 999px;
  background: rgba(20, 85, 75, 0.7);
  color: var(--sf-loud);
  font-size: 0.8125rem;
  font-weight: 500;
  line-height: 1.4;
}
.sf-eyebrow .sf-example-dot { width: 7px; height: 7px; }
.sf-display {
  font-family: var(--fs-heading);
  font-size: clamp(2rem, 5vw, 4rem);
  line-height: 1.06;
  letter-spacing: -0.03em;
  font-weight: 600;
  color: var(--sf-on-deep);
  margin: 0;
  text-wrap: balance;
}
.sf-lede {
  font-size: 1.125rem;
  line-height: 1.6;
  color: var(--sf-deep-muted);
  max-width: 54ch;
  margin: 0;
}

/* hero actions: two content-sized controls on one line */
.st-key-sf_hero_actions {
  display: flex !important;
  flex-direction: row !important;
  align-items: center;
  flex-wrap: wrap;
  gap: 1.5rem;
}
.st-key-sf_hero_actions > div { width: auto !important; }
.st-key-sf_score button,
.st-key-sf_open button {
  background: var(--sf-loud) !important;
  border: 1px solid var(--sf-loud) !important;
  color: var(--sf-on-loud) !important;
  border-radius: 4px !important;
  padding: 0.7rem 1.5rem !important;
  min-height: 44px;
  font-family: var(--fs-sans) !important;
  font-size: 0.95rem !important;
  font-weight: 500 !important;
  box-shadow: none !important;
  transition: background 0.12s ease, border-color 0.12s ease !important;
}
.st-key-sf_score button:hover,
.st-key-sf_open button:hover {
  background: var(--fs-bone) !important;
  border-color: var(--fs-bone) !important;
}
.st-key-sf_score button p,
.st-key-sf_open button p {
  color: var(--sf-on-loud) !important;
  font-weight: 500 !important;
}
.st-key-sf_model button {
  background: transparent !important;
  border: 0 !important;
  color: var(--sf-on-deep) !important;
  padding: 0.7rem 0 !important;
  min-height: 44px;
  font-family: var(--fs-sans) !important;
  font-size: 0.95rem !important;
  font-weight: 500 !important;
  text-decoration: underline;
  text-underline-offset: 4px;
  text-decoration-color: var(--sf-deep-muted);
  box-shadow: none !important;
}
.st-key-sf_model button:hover {
  background: transparent !important;
  text-decoration-color: var(--sf-loud);
}
.st-key-sf_model button p {
  color: var(--sf-on-deep) !important;
  font-weight: 500 !important;
  text-decoration: underline;
  text-underline-offset: 4px;
  text-decoration-color: var(--sf-deep-line);
}
.st-key-sf_model button:hover p { text-decoration-color: var(--sf-loud); }

/* hero console */
.sf-console {
  background: var(--sf-deep-track);
  border: 1px solid var(--sf-deep-line);
  border-radius: 8px;
  overflow: hidden;
  box-shadow: 0 18px 40px rgba(0, 0, 0, 0.18);
}
.sf-console-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  padding: 0.75rem 1rem;
  border-bottom: 1px solid var(--sf-deep-line);
}
.sf-live {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-family: var(--fs-heading);
  font-size: 1.125rem;
  font-weight: 600;
  letter-spacing: -0.015em;
  color: var(--sf-on-deep);
}
.sf-filter-group {
  display: inline-flex;
  align-items: center;
  gap: 2px;
  padding: 3px;
  border: 1px solid var(--sf-deep-line);
  border-radius: 4px;
  background: var(--sf-deep);
}
.sf-filter-btn {
  border: 0;
  border-radius: 3px;
  padding: 0.25rem 0.5rem;
  background: transparent;
  color: var(--sf-deep-muted);
  font: 500 0.75rem/1.25 var(--fs-sans);
  white-space: nowrap;
  cursor: pointer;
  transition: color 140ms ease, background-color 140ms ease;
}
.sf-filter-btn:hover { color: var(--sf-on-deep); }
.sf-filter-btn.is-active { background: var(--sf-loud); color: var(--sf-on-loud); }
.sf-filter-btn:focus-visible { outline: 2px solid var(--sf-loud); outline-offset: 2px; }
.sf-triage-row[hidden] { display: none; }
.sf-example-dot {
  width: 8px;
  height: 8px;
  border-radius: 999px;
  background: var(--sf-loud);
}
.sf-example-note {
  margin: 0;
  color: var(--fs-muted);
  font-size: 0.8125rem;
  line-height: 1.45;
}
.sf-signal-strip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  padding: 0.5rem 1rem;
  border-bottom: 1px solid var(--sf-deep-line);
  background: var(--sf-deep);
  font-family: var(--fs-mono);
  font-size: 0.75rem;
  color: var(--sf-deep-muted);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  overflow: hidden;
}
.sf-signal-mark {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  color: var(--sf-on-deep);
}
.sf-signal-dot {
  width: 6px;
  height: 6px;
  border-radius: 999px;
  background: var(--fs-signal);
}
.sf-console-rows { display: flex; flex-direction: column; }
.sf-triage-row {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
  padding: 1rem;
  border-bottom: 1px solid var(--sf-deep-line);
}
.sf-triage-row:last-child { border-bottom: 0; }
.sf-row-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
}
.sf-row-id { display: flex; align-items: baseline; gap: 0.6rem; }
.sf-order {
  font-family: var(--fs-mono);
  font-size: 0.875rem;
  font-weight: 500;
  color: var(--sf-on-deep);
  font-variant-numeric: tabular-nums;
}
.sf-time {
  font-family: var(--fs-mono);
  font-size: 0.75rem;
  color: var(--sf-deep-muted);
  font-variant-numeric: tabular-nums;
}
.sf-row-end { display: flex; align-items: center; gap: 0.6rem; }
.sf-score {
  font-family: var(--fs-mono);
  font-size: 0.875rem;
  font-weight: 500;
  color: var(--sf-on-deep);
  font-variant-numeric: tabular-nums;
}
.sf-chip {
  display: inline-flex;
  align-items: center;
  padding: 0.25rem 0.75rem;
  border-radius: 999px;
  font-family: var(--fs-sans);
  font-size: 0.8125rem;
  font-weight: 500;
  line-height: 1.4;
  white-space: nowrap;
}
.sf-chip-risk {
  background: var(--sf-risk-container);
  color: var(--sf-on-risk-container);
}
.sf-chip-ok {
  background: var(--sf-approve-container);
  color: var(--sf-on-approve-container);
}
.sf-meter {
  position: relative;
  width: 100%;
  height: 6px;
  border-radius: 999px;
  background: var(--sf-deep);
}
.sf-meter-fill {
  display: block;
  height: 100%;
  border-radius: 999px;
  transform-origin: left center;
  animation: sf-meter 650ms cubic-bezier(0.2, 0, 0, 1) 140ms both;
}
.sf-meter-risk { background: var(--fs-signal); }
.sf-meter-ok { background: var(--sf-pine-bar); }
.sf-threshold {
  position: absolute;
  top: -4px;
  bottom: -4px;
  width: 2px;
  background: var(--sf-loud);
}
.sf-reason {
  font-size: 0.875rem;
  line-height: 1.55;
  color: var(--sf-deep-muted);
}
.sf-console-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 0.75rem 1rem;
  border-top: 1px solid var(--sf-deep-line);
  background: var(--sf-deep);
  font-family: var(--fs-mono);
  font-size: 0.75rem;
  color: var(--sf-deep-muted);
}
.sf-loud-text {
  color: var(--sf-loud);
  font-family: var(--fs-sans);
  font-size: 0.875rem;
}

/* hero proof row */
.sf-proof-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 1.5rem;
  margin-top: 2.5rem;
  padding: 1.25rem 1.5rem;
  border: 1px solid var(--fs-line);
  border-radius: 8px;
  background: var(--fs-surface);
}
.sf-proof-item {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
  border-top: 2px solid var(--fs-pine);
  padding-top: 0.5rem;
}
.sf-proof-item.is-risk { border-top-color: var(--fs-signal); }
.sf-proof-item.is-loud { border-top-color: var(--sf-loud); }
.sf-proof-value {
  font-family: var(--fs-mono);
  font-size: 1rem;
  font-weight: 500;
  color: var(--fs-ink);
  font-variant-numeric: tabular-nums;
}
.sf-proof-label {
  font-size: 0.875rem;
  line-height: 1.55;
  color: var(--fs-muted);
}

/* Stitch's open editorial sections with full-bleed color bands. */
.sf-section,
.sf-overview,
.sf-how {
  width: 100%;
  max-width: 100%;
  margin-left: 0;
  margin-right: 0;
  box-sizing: border-box;
  padding: 5rem max(24px, calc((100% - 1200px) / 2));
}
.sf-section {
  position: relative;
  isolation: isolate;
  background: transparent;
  padding-top: 4rem;
  padding-bottom: 4rem;
}
.sf-section::before {
  background: var(--fs-surface);
  border-top: 1px solid var(--fs-line);
  border-bottom: 1px solid var(--fs-line);
}
.sf-section-inner,
.sf-overview-inner,
.sf-how-inner { max-width: 1200px; margin: 0 auto; }
.sf-section-intro {
  display: grid;
  grid-template-columns: 7fr 5fr;
  align-items: end;
  gap: 1.5rem;
  margin: 0 0 2rem;
}
.sf-section-copy {
  max-width: 56ch;
  margin: 0;
  color: var(--fs-muted);
  font-size: 1rem;
  line-height: 1.65;
}
/* capabilities */
.sf-caps {
  display: grid;
  grid-template-columns: 7fr 5fr;
  gap: 2rem;
  align-items: stretch;
}
.sf-cap-panel {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 1.5rem;
  background: var(--fs-surface);
  border: 1px solid var(--fs-line);
  border-radius: 8px;
  padding: 1.5rem;
}
.sf-cap-intro {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}
.sf-cap-title {
  font-family: var(--fs-heading);
  font-size: 1.25rem;
  line-height: 1.3;
  letter-spacing: -0.025em;
  font-weight: 600;
  color: var(--fs-ink);
  margin: 0 0 0.5rem;
}
.sf-body {
  font-size: 1rem;
  line-height: 1.6;
  color: var(--fs-muted);
  margin: 0;
}
.sf-device-graph {
  display: flex;
  flex-direction: column;
  gap: 1rem;
  border: 1px solid var(--fs-line);
  border-radius: 4px;
  background: var(--fs-bone);
  padding: 1rem;
}
.sf-device-grid {
  display: grid;
  grid-template-columns: 4fr 2fr 6fr;
  align-items: center;
  gap: 0.5rem;
}
.sf-device-node {
  display: flex;
  flex-direction: column;
  gap: 4px;
  border: 1px solid var(--fs-pine);
  border-radius: 4px;
  background: var(--sf-deep);
  color: var(--sf-on-deep);
  padding: 0.5rem;
}
.sf-device-label {
  font-size: 0.8125rem;
  font-weight: 500;
  color: var(--sf-loud);
}
.sf-device-id {
  font-family: var(--fs-mono);
  font-size: 0.875rem;
  font-weight: 500;
}
.sf-device-sub {
  font-family: var(--fs-mono);
  font-size: 0.75rem;
  color: var(--sf-deep-muted);
}
.sf-device-lines { height: 144px; }
.sf-device-lines svg { width: 100%; height: 100%; }
.sf-accounts { display: flex; flex-direction: column; gap: 0.5rem; }
.sf-account {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  border: 1px solid var(--fs-line);
  border-radius: 4px;
  background: var(--fs-surface);
  padding: 0.375rem 0.5rem;
  font-family: var(--fs-mono);
  font-size: 0.75rem;
  color: var(--fs-muted);
}
.sf-account.is-active {
  border-color: var(--fs-signal);
  background: var(--sf-risk-container);
  color: var(--sf-on-risk-container);
}
.sf-account-label {
  font-family: var(--fs-sans);
  font-size: 0.8125rem;
  font-weight: 500;
  color: var(--fs-muted);
}
.sf-account.is-active .sf-account-label { color: var(--sf-on-risk-container); }
.sf-readout {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  border-top: 1px solid var(--fs-line);
  padding-top: 0.5rem;
  font-family: var(--fs-mono);
  font-size: 0.75rem;
  color: var(--fs-ink);
}
.sf-readout-status { color: var(--sf-on-risk-container); }
.sf-cap-ledger {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  border-top: 1px solid var(--fs-line);
  border-bottom: 1px solid var(--fs-line);
}
.sf-ledger-item {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 1.5rem 0;
  border-bottom: 1px solid var(--fs-line);
}
.sf-ledger-item:last-child { border-bottom: 0; }

/* product overview */
.sf-overview {
  position: relative;
  isolation: isolate;
  background: transparent;
}
.sf-overview::before {
  background: var(--fs-bone);
  border-bottom: 1px solid var(--fs-line);
}
.sf-overview-head {
  display: grid;
  grid-template-columns: 7fr 5fr;
  gap: 1.5rem;
  align-items: end;
  margin-bottom: 1.5rem;
}
.sf-section-title {
  font-family: var(--fs-heading);
  font-size: clamp(1.75rem, 3vw, 2.5rem);
  line-height: 1.1;
  letter-spacing: -0.03em;
  font-weight: 600;
  color: var(--fs-ink);
  margin: 0;
  text-wrap: balance;
}
.sf-annotations {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1rem;
  border-top: 1px solid var(--fs-line);
  padding-top: 0.5rem;
}
.sf-annotation {
  font-size: 0.8125rem;
  font-weight: 500;
  line-height: 1.4;
  color: var(--fs-ink);
}
.sf-product-frame {
  border: 1px solid var(--fs-line);
  border-radius: 8px;
  background: var(--fs-surface);
  overflow: hidden;
}
.sf-frame-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding: 1rem 1.5rem;
  border-bottom: 1px solid var(--fs-line);
  background: var(--fs-bone);
}
.sf-frame-title {
  font-family: var(--fs-heading);
  font-size: 1.125rem;
  font-weight: 600;
  letter-spacing: -0.015em;
  color: var(--fs-ink);
}
.sf-frame-meta {
  font-family: var(--fs-mono);
  font-size: 0.75rem;
  color: var(--fs-muted);
}
.sf-frame-grid { display: grid; grid-template-columns: 7fr 5fr; }
.sf-queue { border-right: 1px solid var(--fs-line); }
.sf-queue-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding: 1rem 1.5rem;
  border-bottom: 1px solid var(--fs-line);
}
.sf-queue-row:last-child { border-bottom: 0; }
.sf-queue-row.is-active { background: #EAF1EE; }
.sf-queue-row .sf-order { color: var(--fs-ink); }
.sf-queue-row .sf-time { color: var(--fs-muted); }
.sf-queue-row .sf-score {
  color: var(--sf-on-risk-container);
  font-family: var(--fs-mono);
  font-size: 0.875rem;
  font-weight: 500;
  font-variant-numeric: tabular-nums;
}
.sf-queue-main { display: flex; flex-direction: column; gap: 2px; }
.sf-queue-reason {
  flex: 1;
  padding: 0 1rem;
  font-size: 0.875rem;
  line-height: 1.55;
  color: var(--fs-ink);
}
.sf-queue-end { display: flex; align-items: center; gap: 1rem; }
.sf-table { width: 100%; border-collapse: collapse; text-align: left; }
.sf-table th {
  padding: 0.75rem 1rem;
  border-bottom: 1px solid var(--fs-line);
  font-family: var(--fs-sans);
  font-size: 0.8125rem;
  font-weight: 500;
  color: var(--fs-muted);
}
.sf-table td {
  padding: 0.75rem 1rem;
  border-bottom: 1px solid var(--fs-line);
  font-family: var(--fs-mono);
  font-size: 0.875rem;
  font-weight: 500;
  color: var(--fs-ink);
  font-variant-numeric: tabular-nums;
}
.sf-table td.is-risk { color: var(--sf-on-risk-container); }
.sf-table tr.is-active td { background: #EAF1EE; }
.sf-table tr:last-child td { border-bottom: 0; }
.sf-table .sf-chip { font-family: var(--fs-sans); }
.sf-frame-foot {
  padding: 0.75rem 1rem;
  border-top: 1px solid var(--fs-line);
  font-size: 0.875rem;
  line-height: 1.55;
  color: var(--fs-muted);
}
.sf-inspector {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding: 0.75rem 1.5rem;
  border-top: 1px solid var(--fs-line);
  background: var(--fs-bone);
  font-family: var(--fs-mono);
  font-size: 0.75rem;
  color: var(--fs-muted);
}
.sf-inspector strong { color: var(--fs-ink); font-weight: 500; }
.sf-inspector-decision { color: var(--sf-on-risk-container); }

/* how it works */
.sf-how {
  position: relative;
  isolation: isolate;
  background: transparent;
}
.sf-how::before {
  background: var(--fs-surface);
  border-bottom: 1px solid var(--fs-line);
}
.sf-timeline {
  position: relative;
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 1.5rem;
}
.sf-timeline::before {
  content: "";
  position: absolute;
  top: 20px;
  left: 20px;
  right: 20px;
  height: 1px;
  background: var(--fs-line);
}
.sf-step {
  position: relative;
  display: flex;
  flex-direction: column;
  gap: 1rem;
}
.sf-step-marker {
  position: relative;
  z-index: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  width: 40px;
  height: 40px;
  border: 1px solid var(--fs-line);
  border-radius: 6px;
  background: var(--sf-approve-container);
  color: var(--sf-on-approve-container);
  font-family: var(--fs-mono);
  font-size: 0.875rem;
  font-weight: 500;
}
.sf-step.is-active .sf-step-marker {
  border-color: var(--sf-on-loud);
  background: var(--sf-loud);
  color: var(--sf-on-loud);
}
.sf-step-title {
  font-family: var(--fs-heading);
  font-size: 1.25rem;
  line-height: 1.3;
  letter-spacing: -0.025em;
  font-weight: 600;
  color: var(--fs-ink);
  margin: 0 0 0.25rem;
}
.sf-step-copy { font-size: 1rem; line-height: 1.6; color: var(--fs-muted); margin: 0; }
.sf-payload {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  margin-top: 1.5rem;
  padding: 0.75rem 1rem;
  border: 1px solid var(--fs-line);
  border-radius: 4px;
  background: var(--fs-surface);
  font-family: var(--fs-mono);
  font-size: 0.75rem;
  color: var(--fs-ink);
}
.sf-payload-stage { color: var(--fs-pine); }
.sf-payload-hint { font-family: var(--fs-sans); font-size: 0.8125rem; color: var(--fs-muted); }

/* call to action */
.st-key-sf_cta {
  padding: 0 max(24px, calc((100% - 1200px) / 2)) 4rem;
}
.st-key-sf_cta::before {
  background: var(--sf-deep);
  border-top: 1px solid var(--sf-deep-line);
}
.st-key-sf_cta {
  color: var(--sf-on-deep);
}
.sf-cta-strip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 0.625rem 0;
  border-bottom: 1px solid var(--sf-deep-line);
  font-family: var(--fs-mono);
  font-size: 0.75rem;
  color: var(--sf-deep-muted);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  overflow: hidden;
}
.sf-cta-label {
  font-family: var(--fs-sans);
  color: var(--sf-on-deep);
}
.sf-cta-strip .sf-signal-mark { color: var(--sf-on-deep); }
.st-key-sf_cta [data-testid="stColumn"] { min-width: 0; }
.sf-cta-title {
  font-family: var(--fs-heading);
  font-size: clamp(1.75rem, 3vw, 2.5rem);
  line-height: 1.1;
  letter-spacing: -0.03em;
  font-weight: 600;
  color: var(--sf-on-deep);
  margin: 0 0 0.5rem;
}
.sf-cta-copy {
  font-size: 1rem;
  line-height: 1.6;
  color: var(--sf-deep-muted);
  margin: 0;
  max-width: 60ch;
}
.st-key-sf_cta_btn {
  display: flex !important;
  justify-content: flex-end;
}
.st-key-sf_cta_btn > div { width: auto !important; }

/* footer */
.st-key-sf_footer {
  max-width: 1200px;
  margin: 0 auto;
  padding: 2rem 0 2.5rem;
  border-top: 1px solid var(--fs-line);
}
.sf-footer-brand {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 1rem;
}
.sf-footer-name {
  font-family: var(--fs-heading);
  font-size: 1.125rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: var(--fs-ink);
}
.sf-footer-meta { font-size: 0.875rem; color: var(--fs-muted); }
.sf-footer-meta .sf-mono { font-family: var(--fs-mono); font-size: 0.8125rem; }
.st-key-sf_footer [data-testid="stPageLink"] {
  padding: 0;
  color: var(--fs-muted);
  font-family: var(--fs-sans);
  font-size: 0.875rem;
  font-weight: 500;
  text-decoration: none;
}
.st-key-sf_footer [data-testid="stPageLink"] a {
  padding-left: 0 !important;
  padding-right: 0 !important;
  gap: 0 !important;
}
.st-key-sf_footer [data-testid="stPageLink"]:hover { color: var(--fs-ink); }
.st-key-sf_footer [data-testid="stPageLink"] a > span:first-child { display: none !important; }
.st-key-sf_footer [data-testid="stPageLink"] [data-testid="stIconMaterial"] { display: none; }
.st-key-sf_hero_actions button:focus-visible,
.st-key-sf_cta_btn button:focus-visible {
  outline: 3px solid var(--sf-loud) !important;
  outline-offset: 3px;
}
.st-key-sf_footer [data-testid="stPageLink"] a:focus-visible {
  outline: 3px solid var(--fs-pine) !important;
  outline-offset: 3px;
  border-radius: 4px;
}

@keyframes sf-meter {
  from { transform: scaleX(0); }
  to { transform: scaleX(1); }
}
.sf-scroll-pending {
  opacity: 0.05;
  transform: translateY(26px) scale(0.985);
  transition:
    opacity 620ms cubic-bezier(0.2, 0.7, 0.2, 1),
    transform 620ms cubic-bezier(0.2, 0.7, 0.2, 1);
  transition-delay: var(--sf-reveal-delay, 0ms);
}
.sf-scroll-pending.sf-scroll-visible {
  opacity: 1;
  transform: translateY(0) scale(1);
}
@media (prefers-reduced-motion: reduce) {
  .sf-meter-fill,
  .sf-scroll-pending {
    animation: none !important;
    transition: none !important;
    opacity: 1 !important;
    transform: none !important;
  }
}

/* ── responsive ───────────────────────────────────────────────────────── */
@media (min-width: 641px) {
  /* Top navigation replaces the rail on desktop; the drawer stays for mobile. */
  [data-testid="stSidebar"] { display: none !important; }
}
@media (max-width: 900px) {
  .st-key-sf_hero [data-testid="stHorizontalBlock"],
  .st-key-sf_cta [data-testid="stHorizontalBlock"],
  .st-key-sf_footer [data-testid="stHorizontalBlock"] { flex-direction: column; }
  .st-key-sf_hero [data-testid="stColumn"],
  .st-key-sf_cta [data-testid="stColumn"],
  .st-key-sf_footer [data-testid="stColumn"] {
    width: 100% !important;
    flex: 1 1 auto !important;
    min-width: 0;
  }
  .st-key-sf_cta_btn { justify-content: flex-start; }
  .sf-caps,
  .sf-overview-head,
  .sf-section-intro,
  .sf-frame-grid { grid-template-columns: 1fr; }
  .sf-queue { border-right: 0; border-bottom: 1px solid var(--fs-line); }
  .sf-timeline { grid-template-columns: 1fr; gap: 0; }
  .sf-timeline::before {
    top: 20px;
    bottom: 20px;
    left: 20px;
    right: auto;
    width: 1px;
    height: auto;
  }
  .sf-step {
    flex-direction: row;
    gap: 1rem;
    padding-bottom: 1.5rem;
  }
  .sf-step-marker { flex: 0 0 40px; }
  .sf-step-body { flex: 1; }
}
@media (max-width: 640px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 4.5rem; }
  .st-key-sf_hero {
    margin-top: -4.5rem;
    padding: 4.5rem 1rem 2rem;
  }
  .st-key-sf_cta { padding-left: 1rem; padding-right: 1rem; }
  .sf-display { font-size: 2rem; line-height: 1.08; }
  .sf-lede { font-size: 1rem; }
  .sf-console-head { align-items: flex-start; flex-direction: column; }
  .sf-filter-btn { padding: 0.3rem 0.55rem; }
  .sf-signal-strip > span:first-child,
  .sf-signal-strip > span:last-child { display: none; }
  .sf-proof-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; margin-top: 2rem; padding: 1rem; }
  .sf-section,
  .sf-overview,
  .sf-how { padding: 3.5rem 1rem; }
  .sf-device-grid { grid-template-columns: 1fr; }
  .sf-device-lines { display: none; }
  .sf-accounts {
    border-left: 1px solid var(--fs-line);
    margin-left: 0.75rem;
    padding-left: 0.75rem;
  }
  .sf-section-intro,
  .sf-overview-head { gap: 1rem; margin-bottom: 1.5rem; }
  .sf-annotations { grid-template-columns: 1fr; gap: 0.5rem; }
  .sf-frame-head { flex-direction: column; align-items: flex-start; gap: 0.25rem; }
  .sf-queue-row { flex-wrap: wrap; }
  .sf-queue-reason { padding: 0; flex-basis: 100%; }
  .sf-inspector { flex-direction: column; align-items: flex-start; }
  .sf-payload { flex-direction: column; align-items: flex-start; }
  .sf-cta-strip { gap: 0.75rem; font-size: 0.6875rem; }
  .sf-cta-strip > span:nth-child(n+4) { display: none; }
  .st-key-sf_cta_btn > div,
  .st-key-sf_cta_btn button { width: 100% !important; }
  .st-key-sf_footer { padding-top: 1.5rem; }
}
"""


def inject() -> None:
    """Apply the shared stylesheet once per page run."""
    st.markdown(f"<style>{_FONTS}{_CSS}</style>", unsafe_allow_html=True)
