"""Atelier — Virtual Fitting Room interface built on Modules 01, 02, 03, and 04."""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRYON_DIR = PROJECT_ROOT / "04_Virtual_TryOn"
if str(TRYON_DIR) not in sys.path:
    sys.path.insert(0, str(TRYON_DIR))

from tryon_config import TryOnConfig  # noqa: E402
from tryon_engine import TryOnEngine, TryOnResult  # noqa: E402


CATALOG_FILE = PROJECT_ROOT / "Dataset" / "Catalog" / "catalog_metadata.json"
PAGE_SIZE = 18


CUSTOM_CSS = """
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
    --accent-warm: #8C6239;
}

/* Hide default Streamlit boilerplate chrome so it reads as a standalone web application */
#MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stDecoration"] {
    display: none !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.2rem !important;
}

html, body, [class*="css"], .stApp {
    background-color: var(--bg-canvas) !important;
    color: var(--ink-primary) !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Tight, balanced page frame */
.block-container {
    max-width: 1380px !important;
    padding-top: 1.4rem !important;
    padding-bottom: 3.5rem !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
}

/* Sidebar refinement */
section[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-hairline) !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem !important;
}

/* Editorial header bar */
.atelier-topbar {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    padding-bottom: 1.05rem;
    margin-bottom: 1.5rem;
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
    padding: 0.35rem 0.8rem;
    border-radius: 999px;
}
.atelier-status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #2E6F40;
    display: inline-block;
}
.atelier-status-dot.idle {
    background: var(--ink-muted);
}

/* Section headings */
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
    font-size: 1.55rem;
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

/* Studio frame containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 8px !important;
    padding: 1.15rem !important;
}

/* Clean quiet empty-state placeholder inside studio frames */
.studio-placeholder {
    border: 1px dashed var(--border-strong);
    background: var(--bg-matte);
    border-radius: 6px;
    min-height: 310px;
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
    max-width: 320px;
    line-height: 1.5;
}

/* Quiet telemetry strip under result */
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

/* Segmented mode bar (styled radio group) */
div[role="radiogroup"] {
    display: inline-flex !important;
    flex-direction: row !important;
    gap: 0.25rem !important;
    background: var(--bg-sidebar);
    padding: 0.25rem;
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    margin-bottom: 0.9rem;
}
div[role="radiogroup"] label {
    background: transparent !important;
    padding: 0.35rem 0.9rem !important;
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

/* Tailored flat buttons (zero bubbly AI gradients) */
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

/* Editorial catalog card styling */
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
    image-rendering: auto;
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

/* Selected garment card inside sidebar */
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

/* Form inputs crisp borders */
.stSelectbox > div > div,
.stTextInput > div > div > input {
    background-color: var(--bg-card) !important;
    border-color: var(--border-hairline) !important;
    border-radius: 5px !important;
    font-size: 0.84rem !important;
}

/* Images inside studio frames */
[data-testid="stImage"] img {
    border-radius: 6px;
}

/* Expander styling */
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


@st.cache_data(show_spinner=False)
def load_catalog() -> list[dict[str, Any]]:
    """Load catalog metadata from the repository's shared dataset."""
    try:
        with CATALOG_FILE.open(encoding="utf-8") as catalog_file:
            data = json.load(catalog_file)
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


@st.cache_resource(show_spinner=False)
def get_tryon_engine() -> TryOnEngine:
    """Create and cache a single thread-safe TryOnEngine instance (Modules 01 + 02 + 03 + 04)."""
    return TryOnEngine(config=TryOnConfig())


def image_for(item: dict[str, Any]) -> Path | None:
    """Return a catalog image path only when it stays inside this repository."""
    relative_path = item.get("image_path")
    if not relative_path:
        return None

    image_path = (PROJECT_ROOT / str(relative_path)).resolve()
    try:
        image_path.relative_to(PROJECT_ROOT)
    except ValueError:
        return None
    return image_path if image_path.is_file() else None


@st.cache_data(show_spinner=False, max_entries=512)
def _image_file_data_uri(path_str: str) -> str | None:
    """Read a small catalog thumbnail as an inline base64 data URI for clean matte card framing."""
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        raw = p.read_bytes()
    except OSError:
        return None
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _array_to_data_uri(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def display_name(item: dict[str, Any]) -> str:
    return str(item.get("product_name") or item.get("product_id") or "Garment")


def _decode_uploaded_image(
    uploaded_file: Any,
    *,
    keep_alpha: bool = False,
) -> tuple[np.ndarray | None, str | None, str | None]:
    """Safely decode a Streamlit UploadedFile / camera_input into a uint8 numpy array."""
    if uploaded_file is None:
        return None, None, None
    try:
        raw_bytes = uploaded_file.getvalue()
        if not raw_bytes:
            return None, None, "Uploaded file is empty."
        digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
        with Image.open(io.BytesIO(raw_bytes)) as raw_pil:
            pil_img = ImageOps.exif_transpose(raw_pil)
            mode = "RGBA" if (keep_alpha and "A" in pil_img.getbands()) else "RGB"
            arr = np.array(pil_img.convert(mode), dtype=np.uint8)
        return arr, digest, None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, None, f"Could not read image file: {exc}"


def _rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def _render_placeholder(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="studio-placeholder">
            <div class="studio-placeholder-title">{html.escape(title)}</div>
            <div class="studio-placeholder-body">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="Atelier — Virtual Fitting Room",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

engine = get_tryon_engine()
catalog = load_catalog()
catalog_by_id = {str(item.get("product_id")): item for item in catalog}

st.session_state.setdefault("selected_product_id", "")
st.session_state.setdefault("confirmed_product_id", "")
st.session_state.setdefault("catalog_page", 0)
st.session_state.setdefault("filter_signature", ())
st.session_state.setdefault("live_mirror_running", False)
st.session_state.setdefault("cached_tryon_key", None)
st.session_state.setdefault("cached_tryon_result", None)


# ---------------------------------------------------------------------------
# Sidebar — Selected Piece, Wardrobe Filters, Fit Controls, Engineering Drawer
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-section-label">Selected Piece</div>', unsafe_allow_html=True)
    selected_item = catalog_by_id.get(st.session_state.selected_product_id)

    with st.expander("Upload your own garment", expanded=False):
        custom_garment_file = st.file_uploader(
            "Garment image (JPG or PNG)",
            type=["jpg", "jpeg", "png"],
            key="custom_garment_uploader",
            label_visibility="collapsed",
        )

    active_garment_source: Path | np.ndarray | None = None
    active_garment_key: str = ""
    active_garment_type = "Tops"
    active_garment_label = ""

    if custom_garment_file is not None:
        g_arr, g_hash, g_err = _decode_uploaded_image(custom_garment_file, keep_alpha=True)
        if g_err:
            st.error(g_err)
        elif g_arr is not None:
            active_garment_source = g_arr
            active_garment_key = f"upload:{g_hash}"
            active_garment_type = "Tops"
            active_garment_label = custom_garment_file.name
            uri = _array_to_data_uri(g_arr)
            st.markdown(
                f"""
                <div class="selected-card">
                    <div class="selected-thumb"><img src="{uri}" alt="Uploaded garment" /></div>
                    <p class="selected-name">{html.escape(active_garment_label)}</p>
                    <p class="selected-sub">Custom Upload · Tops</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    elif selected_item:
        img_path = image_for(selected_item)
        active_garment_label = display_name(selected_item)
        active_garment_type = str(selected_item.get("clothing_type") or "Tops")
        active_garment_source = img_path
        active_garment_key = f"catalog:{selected_item.get('product_id')}:{active_garment_type}"

        uri = _image_file_data_uri(str(img_path)) if img_path else None
        thumb_html = (
            f'<img src="{uri}" alt="{html.escape(active_garment_label)}" />'
            if uri
            else '<span style="font-size:0.75rem;color:#94908A;">No preview</span>'
        )
        dept = str(selected_item.get("target_category") or "Collection")
        color_txt = str(selected_item.get("color") or "—")
        st.markdown(
            f"""
            <div class="selected-card">
                <div class="selected-thumb">{thumb_html}</div>
                <p class="selected-name">{html.escape(active_garment_label)}</p>
                <p class="selected-sub">{html.escape(dept)} · {html.escape(active_garment_type)} · {html.escape(color_txt)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Remove piece", width="stretch"):
            st.session_state.selected_product_id = ""
            st.session_state.confirmed_product_id = ""
            st.session_state.cached_tryon_key = None
            st.session_state.cached_tryon_result = None
            st.rerun()
    else:
        st.caption("Choose any item from the collection below or upload a garment photo.")

    st.divider()

    st.markdown('<div class="sidebar-section-label">Filter Collection</div>', unsafe_allow_html=True)
    categories = sorted({str(item.get("target_category", "Other")) for item in catalog})
    selected_category = st.selectbox("Department", ["All", *categories])
    category_items = (
        catalog
        if selected_category == "All"
        else [item for item in catalog if item.get("target_category") == selected_category]
    )

    clothing_types = sorted({str(item.get("clothing_type", "Other")) for item in category_items})
    selected_type = st.selectbox("Category", ["All", *clothing_types])

    colors = sorted({str(item.get("color", "Other")) for item in category_items})
    selected_color = st.selectbox("Color", ["All colors", *colors])
    search_text = st.text_input("Search", placeholder="Shirt, polo, navy...")

    current_filter_sig = (selected_category, selected_type, selected_color, search_text.strip())
    if current_filter_sig != st.session_state.filter_signature:
        st.session_state.filter_signature = current_filter_sig
        st.session_state.catalog_page = 0

    st.divider()

    st.markdown('<div class="sidebar-section-label">Fit & Appearance</div>', unsafe_allow_html=True)
    fit_scale = st.slider("Fit", min_value=0.75, max_value=1.35, value=1.0, step=0.05)
    vertical_offset = st.slider(
        "Vertical position", min_value=-0.15, max_value=0.15, value=0.0, step=0.02
    )
    enable_lighting = st.checkbox("Match ambient lighting", value=True)
    enable_shading = st.checkbox("Natural fabric shading", value=True)

    st.divider()

    with st.expander("Engineering Controls", expanded=False):
        engine_mode_label = st.selectbox(
            "Inference engine",
            ["Real-Time Warp (Module 04)", "Generative Model (Module 03)"],
            index=0,
            help="Real-Time Warp runs smoothly on laptop CPU; CatVTON requires >=8 GB VRAM GPU and falls back to classical baseline on 4 GB/CPU.",
        )
        engine_mode = "ai_enhanced" if "Module 03" in engine_mode_label else "fast_warp"
        if engine_mode == "ai_enhanced":
            st.caption(
                "Note: CatVTON Diffusion requires >=8 GB VRAM; on 4 GB VRAM or CPU, Module 03 falls back to baseline composition."
            )
        warping_method = st.selectbox(
            "Warping geometry",
            ["tps", "perspective", "affine"],
            index=0,
        )
        blend_mode = st.selectbox("Compositing blend", ["feathered", "alpha", "seamless"], index=0)
        fast_live_seg = st.checkbox(
            "Fast live segmentation",
            value=True,
            help="Checked: MediaPipe Binary (~9 FPS). Unchecked: MediaPipe Multiclass (~5 FPS, pixel-accurate neck/hair cutout).",
        )
        show_live_pose = st.checkbox("Show live pose overlay", value=False)
        show_pipeline_stages = st.checkbox("Inspect pipeline stages", value=False)

        st.markdown("---")
        st.caption("Connected Modules")
        for mod_name, info in engine.get_module_status().items():
            state_lbl = "Ready" if info.get("connected") else "Pending"
            st.caption(f"{mod_name} — {state_lbl} ({info.get('owner')})")

    session_config = TryOnConfig(
        engine_mode=engine_mode,
        warping_method=warping_method,
        blend_mode=blend_mode,
        fit_scale_multiplier=fit_scale,
        vertical_offset_ratio=vertical_offset,
        enable_lighting_match=enable_lighting,
        enable_body_shading=enable_shading,
    ).validate()


# ---------------------------------------------------------------------------
# Editorial Top Header
# ---------------------------------------------------------------------------
if active_garment_label:
    short_label = (
        active_garment_label[:38] + "..."
        if len(active_garment_label) > 41
        else active_garment_label
    )
    status_chip_html = (
        f'<div class="atelier-status-chip">'
        f'<span class="atelier-status-dot"></span>'
        f'<span>Trying on: {html.escape(short_label)}</span>'
        f"</div>"
    )
else:
    status_chip_html = (
        '<div class="atelier-status-chip">'
        '<span class="atelier-status-dot idle"></span>'
        "<span>No garment selected</span>"
        "</div>"
    )

st.markdown(
    f"""
    <div class="atelier-topbar">
        <div class="atelier-brand-group">
            <h1 class="atelier-wordmark">ATELIER</h1>
            <span class="atelier-tagline">Virtual Fitting Room</span>
        </div>
        {status_chip_html}
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Main Fitting Stage
# ---------------------------------------------------------------------------
image_source = st.radio(
    "Fitting mode",
    ["Live Mirror", "Camera Snapshot", "Upload Photo"],
    horizontal=True,
    label_visibility="collapsed",
)

if image_source != "Live Mirror" and st.session_state.live_mirror_running:
    st.session_state.live_mirror_running = False
    engine.reset_session()

left_col, right_col = st.columns([1.0, 1.2], gap="large")

with left_col:
    with st.container(border=True):
        st.markdown('<div class="section-kicker">Step 01</div>', unsafe_allow_html=True)
        st.markdown('<h2 class="section-heading">Your Frame</h2>', unsafe_allow_html=True)

        person_rgb: np.ndarray | None = None
        person_hash: str | None = None

        if image_source == "Camera Snapshot":
            cam_file = st.camera_input("Camera snapshot", label_visibility="collapsed")
            if cam_file is not None:
                person_rgb, person_hash, p_err = _decode_uploaded_image(cam_file, keep_alpha=False)
                if p_err:
                    st.error(p_err)
                elif person_rgb is not None:
                    st.image(person_rgb, width="stretch")
            else:
                st.caption("Stand or sit ~1 m from the camera with both shoulders clearly visible.")

        elif image_source == "Upload Photo":
            uploaded = st.file_uploader(
                "Upload a front-facing photo",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
            )
            if uploaded is not None:
                person_rgb, person_hash, p_err = _decode_uploaded_image(uploaded, keep_alpha=False)
                if p_err:
                    st.error(p_err)
                elif person_rgb is not None:
                    st.image(person_rgb, width="stretch")
            else:
                _render_placeholder(
                    "Upload a portrait or full-body photo",
                    "Front-facing photos in even room lighting produce the cleanest drape and collar alignment.",
                )

        else:
            ctl1, ctl2 = st.columns(2, gap="small")
            with ctl1:
                if st.button(
                    "Start Mirror",
                    type="primary",
                    width="stretch",
                    disabled=st.session_state.live_mirror_running,
                ):
                    st.session_state.live_mirror_running = True
                    st.rerun()
            with ctl2:
                if st.button(
                    "Stop",
                    type="secondary",
                    width="stretch",
                    disabled=not st.session_state.live_mirror_running,
                ):
                    st.session_state.live_mirror_running = False
                    engine.reset_session()
                    st.rerun()

            live_pose_placeholder = st.empty()
            if not st.session_state.live_mirror_running:
                _render_placeholder(
                    "Camera standing by",
                    "Position yourself roughly 1 to 1.5 meters from the laptop camera so both shoulders remain in frame, then start the mirror.",
                )
            elif not show_live_pose:
                _render_placeholder(
                    "Live tracking active",
                    "Your dressed preview is streaming on the right. Enable 'Show live pose overlay' under Engineering Controls to inspect tracking points.",
                )

with right_col:
    with st.container(border=True):
        st.markdown('<div class="section-kicker">Step 02</div>', unsafe_allow_html=True)
        st.markdown('<h2 class="section-heading">Fitting Preview</h2>', unsafe_allow_html=True)

        if image_source == "Live Mirror":
            if active_garment_source is None:
                _render_placeholder(
                    "Select a garment first",
                    "Browse the collection below and click Try On on any piece before starting the live mirror.",
                )
            elif st.session_state.live_mirror_running:
                frame_placeholder = st.empty()
                metrics_placeholder = st.empty()
                try:
                    prepared_garment = engine.garment_loader.load(
                        active_garment_source,
                        clothing_type=active_garment_type,
                        config=session_config,
                    )
                    live_seg_method = "mediapipe_binary" if fast_live_seg else None
                    with engine.open_laptop_camera(camera_index=0) as cam:
                        while st.session_state.live_mirror_running:
                            ok, bgr_frame = cam.read_frame()
                            if not ok or bgr_frame is None:
                                if cam.should_abort_on_failures():
                                    st.error("Camera stream disconnected.")
                                    st.session_state.live_mirror_running = False
                                    break
                                time.sleep(0.01)
                                continue
                            res = engine.process_bgr_frame(
                                frame_bgr=bgr_frame,
                                garment=prepared_garment,
                                clothing_type=active_garment_type,
                                is_live_video=True,
                                return_intermediates=show_live_pose,
                                config=session_config,
                                segmentation_method=live_seg_method,
                            )
                            if show_live_pose and "pose_overlay" in res.intermediates:
                                live_pose_placeholder.image(
                                    res.intermediates["pose_overlay"],
                                    caption=f"Body tracking · {res.alignment_status}",
                                    width="stretch",
                                )
                            frame_placeholder.image(res.final_frame, width="stretch")
                            metrics_placeholder.markdown(
                                f"""
                                <div class="telemetry-strip">
                                    <span><strong>{html.escape(active_garment_label)}</strong></span>
                                    <span>{res.fps:.1f} FPS &nbsp;·&nbsp; {res.timings_ms.get('total_ms', 0):.0f} ms &nbsp;·&nbsp; {html.escape(res.mode_used.replace('fast_warp_', '').upper())}</span>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                except Exception as exc:
                    st.error(f"Unable to open laptop camera: {exc}")
                    st.session_state.live_mirror_running = False
            else:
                _render_placeholder(
                    "Ready for live fitting",
                    f"Selected: {active_garment_label}. Click Start Mirror on the left to preview the fit in real time.",
                )

        else:
            if person_rgb is not None and active_garment_source is not None:
                run_cache_key = (
                    person_hash,
                    active_garment_key,
                    json.dumps(session_config.to_dict(), sort_keys=True),
                    show_pipeline_stages,
                )
                if (
                    st.session_state.cached_tryon_key == run_cache_key
                    and isinstance(st.session_state.cached_tryon_result, TryOnResult)
                ):
                    result: TryOnResult = st.session_state.cached_tryon_result
                else:
                    with st.spinner("Fitting garment..."):
                        result = engine.process_frame(
                            frame=person_rgb,
                            garment=active_garment_source,
                            clothing_type=active_garment_type,
                            is_live_video=False,
                            return_intermediates=show_pipeline_stages,
                            config=session_config,
                        )
                    st.session_state.cached_tryon_key = run_cache_key
                    st.session_state.cached_tryon_result = result

                if result.success:
                    st.image(result.final_frame, width="stretch")
                    st.markdown(
                        f"""
                        <div class="telemetry-strip">
                            <span><strong>{html.escape(active_garment_label)}</strong></span>
                            <span>{result.timings_ms.get('total_ms', 0):.0f} ms &nbsp;·&nbsp; {result.fps:.1f} FPS &nbsp;·&nbsp; {html.escape(result.mode_used.replace('fast_warp_', '').upper())}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.write("")
                    st.download_button(
                        label="Save Look (PNG)",
                        data=_rgb_to_png_bytes(result.final_frame),
                        file_name="atelier_fitting_result.png",
                        mime="image/png",
                        type="primary",
                        width="stretch",
                    )
                else:
                    st.warning(result.status_message)
                    st.image(result.final_frame, width="stretch")

                if show_pipeline_stages and result.intermediates:
                    with st.expander("Pipeline Stages & Diagnostics", expanded=True):
                        stage_cols = st.columns(4)
                        stage_specs = [
                            ("garment_cutout", "01 · Garment Cutout"),
                            ("pose_overlay", "02 · Pose & Alignment"),
                            ("agnostic_image", "03 · Agnostic Mask"),
                            ("warped_garment", "04 · Warped Garment"),
                        ]
                        for col, (key, title) in zip(stage_cols, stage_specs):
                            if key in result.intermediates:
                                col.image(
                                    result.intermediates[key],
                                    caption=title,
                                    width="stretch",
                                )
                        st.json(result.timings_ms)

            elif active_garment_source is None:
                _render_placeholder(
                    "Choose a piece from the collection",
                    "Browse below and select Try On on any garment, or upload your own piece from the sidebar.",
                )
            else:
                _render_placeholder(
                    "Waiting for your photo",
                    "Capture a snapshot or upload a photo on the left to preview how this piece fits.",
                )


# ---------------------------------------------------------------------------
# Editorial Wardrobe Collection Grid
# ---------------------------------------------------------------------------
st.divider()

if not catalog:
    st.warning("Catalog metadata not found (`Dataset/Catalog/catalog_metadata.json`).")
else:
    filtered_items = []
    normalized_search = search_text.strip().casefold()
    for item in category_items:
        if selected_type != "All" and item.get("clothing_type") != selected_type:
            continue
        if selected_color != "All colors" and item.get("color") != selected_color:
            continue
        searchable_text = f"{display_name(item)} {item.get('product_id', '')}".casefold()
        if normalized_search and normalized_search not in searchable_text:
            continue
        filtered_items.append(item)

    hdr_left, hdr_right = st.columns([3, 2])
    with hdr_left:
        st.markdown('<div class="section-kicker">Wardrobe</div>', unsafe_allow_html=True)
        st.markdown(
            f'<h2 class="section-heading">Collection <span style="font-family:Plus Jakarta Sans,sans-serif;font-size:0.85rem;font-weight:400;color:#6B6863;margin-left:0.45rem;">{len(filtered_items):,} pieces</span></h2>',
            unsafe_allow_html=True,
        )

    if not filtered_items:
        st.caption("No garments match the current filters.")
    else:
        total_pages = max(1, (len(filtered_items) + PAGE_SIZE - 1) // PAGE_SIZE)
        st.session_state.catalog_page = min(st.session_state.catalog_page, total_pages - 1)

        with hdr_right:
            st.write("")
            p_prev, p_info, p_next = st.columns([1, 1.3, 1], gap="small")
            with p_prev:
                if st.button(
                    "Previous",
                    disabled=st.session_state.catalog_page == 0,
                    width="stretch",
                ):
                    st.session_state.catalog_page -= 1
                    st.rerun()
            with p_info:
                st.markdown(
                    f'<div style="text-align:center;font-size:0.78rem;color:#6B6863;padding-top:0.5rem;">'
                    f"Page {st.session_state.catalog_page + 1} / {total_pages}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with p_next:
                if st.button(
                    "Next",
                    disabled=st.session_state.catalog_page >= total_pages - 1,
                    width="stretch",
                ):
                    st.session_state.catalog_page += 1
                    st.rerun()

        start = st.session_state.catalog_page * PAGE_SIZE
        visible_items = filtered_items[start : start + PAGE_SIZE]

        cols_per_row = 6
        for row_start in range(0, len(visible_items), cols_per_row):
            cards = st.columns(cols_per_row, gap="medium")
            for card, item in zip(cards, visible_items[row_start : row_start + cols_per_row]):
                product_id = str(item.get("product_id", ""))
                is_selected = product_id == st.session_state.selected_product_id
                img_path = image_for(item)
                uri = _image_file_data_uri(str(img_path)) if img_path else None
                name = display_name(item)
                color_txt = str(item.get("color") or "—")
                cat_txt = str(item.get("target_category") or "—")

                with card:
                    frame_cls = "catalog-frame active" if is_selected else "catalog-frame"
                    img_html = (
                        f'<img src="{uri}" alt="{html.escape(name)}" loading="lazy" />'
                        if uri
                        else '<span style="font-size:0.72rem;color:#94908A;">Unavailable</span>'
                    )
                    st.markdown(
                        f"""
                        <div class="{frame_cls}">{img_html}</div>
                        <div class="catalog-title" title="{html.escape(name)}">{html.escape(name)}</div>
                        <div class="catalog-meta">{html.escape(cat_txt)} · {html.escape(color_txt)}</div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        "Selected" if is_selected else "Try On",
                        key=f"select-{product_id}",
                        type="primary" if is_selected else "secondary",
                        width="stretch",
                    ):
                        st.session_state.selected_product_id = product_id
                        st.session_state.confirmed_product_id = product_id
                        st.rerun()
