"""Editorial design tokens and custom CSS for the Atelier fitting room interface."""

from __future__ import annotations

ATELIER_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600&family=Plus+Jakarta+Sans:wght@400;500;600&display=swap');

:root {
    --bg-canvas: #FAF9F6;
    --bg-sidebar: #F3F1EC;
    --bg-card: #FFFFFF;
    --bg-matte: #F4F2ED;
    --ink-primary: #18181B;
    --ink-secondary: #6B6863;
    --ink-muted: #94908A;
    --border-hairline: #E5E2DC;
    --border-strong: #D4D0C8;
    --accent-dark: #18181B;
    --accent-hover: #2E2D2B;
    --status-live: #2E6F40;
}

#MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stDecoration"] {
    display: none !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.1rem !important;
}

html, body, [class*="css"], .stApp {
    background-color: var(--bg-canvas) !important;
    color: var(--ink-primary) !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.block-container {
    max-width: 1400px !important;
    padding-top: 1.35rem !important;
    padding-bottom: 3.5rem !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
}

section[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-hairline) !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.4rem !important;
}

.atelier-topbar {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    padding-bottom: 1.0rem;
    margin-bottom: 1.35rem;
    border-bottom: 1px solid var(--border-hairline);
    gap: 1rem;
    flex-wrap: wrap;
}
.atelier-brand-group {
    display: flex;
    align-items: baseline;
    gap: 0.9rem;
}
.atelier-wordmark {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 2.05rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    color: var(--ink-primary);
    line-height: 1;
    margin: 0;
}
.atelier-tagline {
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--ink-secondary);
}
.atelier-status-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.78rem;
    color: var(--ink-secondary);
    background: var(--bg-card);
    border: 1px solid var(--border-hairline);
    padding: 0.35rem 0.85rem;
    border-radius: 999px;
}
.atelier-status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--status-live);
    display: inline-block;
}
.atelier-status-dot.idle {
    background: var(--ink-muted);
}

.section-kicker {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--ink-secondary);
    margin: 0 0 0.25rem 0;
}
.section-heading {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 1.52rem;
    font-weight: 600;
    color: var(--ink-primary);
    margin: 0 0 0.75rem 0;
    line-height: 1.15;
}
.sidebar-section-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--ink-secondary);
    margin: 0.25rem 0 0.65rem 0;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 8px !important;
    padding: 1.15rem !important;
}

.studio-placeholder {
    border: 1px dashed var(--border-strong);
    background: var(--bg-matte);
    border-radius: 6px;
    min-height: 295px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 2rem 1.5rem;
    color: var(--ink-secondary);
}
.studio-placeholder-title {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 1.35rem;
    font-weight: 600;
    color: var(--ink-primary);
    margin-bottom: 0.35rem;
}
.studio-placeholder-body {
    font-size: 0.84rem;
    color: var(--ink-secondary);
    max-width: 340px;
    line-height: 1.55;
}

.telemetry-strip {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
    margin-top: 0.75rem;
    padding: 0.6rem 0.85rem;
    background: var(--bg-matte);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    font-size: 0.76rem;
    color: var(--ink-secondary);
}
.telemetry-strip strong {
    color: var(--ink-primary);
    font-weight: 600;
}

.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    padding: 0.9rem 1rem;
}
.metric-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--ink-secondary);
    margin-bottom: 0.25rem;
}
.metric-value {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 1.75rem;
    font-weight: 600;
    color: var(--ink-primary);
    line-height: 1.1;
}
.metric-sub {
    font-size: 0.73rem;
    color: var(--ink-secondary);
    margin-top: 0.2rem;
}

div[role="radiogroup"] {
    display: inline-flex !important;
    flex-direction: row !important;
    gap: 0.25rem !important;
    background: var(--bg-sidebar);
    padding: 0.25rem;
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    margin-bottom: 1.0rem;
    flex-wrap: wrap;
}
div[role="radiogroup"] label {
    background: transparent !important;
    padding: 0.36rem 0.95rem !important;
    border-radius: 4px !important;
    margin: 0 !important;
    cursor: pointer;
    transition: background-color 140ms ease, color 140ms ease;
}
div[role="radiogroup"] label > div:first-child {
    display: none !important;
}
div[role="radiogroup"] label p {
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    color: var(--ink-secondary) !important;
}
div[role="radiogroup"] label[data-checked="true"],
div[role="radiogroup"] label:has(input:checked) {
    background: var(--bg-card) !important;
    box-shadow: 0 1px 2px rgba(24, 24, 27, 0.06);
}
div[role="radiogroup"] label[data-checked="true"] p,
div[role="radiogroup"] label:has(input:checked) p {
    color: var(--ink-primary) !important;
    font-weight: 600 !important;
}

.stButton > button,
.stDownloadButton > button {
    border-radius: 5px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.02em !important;
    padding: 0.45rem 0.9rem !important;
    transition: all 140ms ease !important;
    box-shadow: none !important;
}
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
    background-color: var(--accent-dark) !important;
    color: #FAF9F6 !important;
    border: 1px solid var(--accent-dark) !important;
}
.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover {
    background-color: var(--accent-hover) !important;
    border-color: var(--accent-hover) !important;
}
.stButton > button[kind="secondary"],
.stDownloadButton > button[kind="secondary"] {
    background-color: var(--bg-card) !important;
    color: var(--ink-primary) !important;
    border: 1px solid var(--border-strong) !important;
}
.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button[kind="secondary"]:hover {
    border-color: var(--ink-primary) !important;
    background-color: var(--bg-matte) !important;
}

.catalog-frame {
    background: var(--bg-matte);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    height: 175px;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 12px;
    margin-bottom: 0.55rem;
    overflow: hidden;
    transition: border-color 140ms ease;
}
.catalog-frame.active {
    border-color: var(--ink-primary);
    background: #FFFFFF;
}
.catalog-frame img {
    max-width: 100%;
    max-height: 150px;
    object-fit: contain;
    border-radius: 2px;
}
.catalog-title {
    font-size: 0.79rem;
    font-weight: 500;
    color: var(--ink-primary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    margin: 0 0 0.15rem 0;
}
.catalog-meta {
    font-size: 0.7rem;
    color: var(--ink-secondary);
    margin: 0 0 0.55rem 0;
}

.selected-card {
    background: var(--bg-card);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    padding: 0.75rem;
    margin-bottom: 0.65rem;
}
.selected-thumb {
    background: var(--bg-matte);
    border-radius: 4px;
    height: 148px;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 10px;
    margin-bottom: 0.6rem;
}
.selected-thumb img {
    max-width: 100%;
    max-height: 128px;
    object-fit: contain;
}
.selected-name {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--ink-primary);
    line-height: 1.35;
    margin: 0 0 0.2rem 0;
}
.selected-sub {
    font-size: 0.72rem;
    color: var(--ink-secondary);
    margin: 0;
}

.stSelectbox > div > div,
.stTextInput > div > div > input {
    background-color: var(--bg-card) !important;
    border-color: var(--border-hairline) !important;
    border-radius: 5px !important;
    font-size: 0.84rem !important;
}

[data-testid="stImage"] img {
    border-radius: 6px;
}

[data-testid="stExpander"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 6px !important;
}

hr {
    border-color: var(--border-hairline) !important;
    margin: 1.4rem 0 !important;
}
</style>
"""
