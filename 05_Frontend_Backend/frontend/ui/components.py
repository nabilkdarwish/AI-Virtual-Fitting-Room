"""Pure, reusable UI presentation components for Atelier."""

from __future__ import annotations

import base64
import hashlib
import html
import io
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from services.catalog_service import CatalogRepository
from ui.state import ActiveGarment, select_catalog_item


def decode_uploaded_image(
    uploaded_file: Any,
    *,
    keep_alpha: bool = False,
) -> tuple[np.ndarray | None, str | None, str | None]:
    """Decode a Streamlit UploadedFile / camera_input into a uint8 numpy array with EXIF fix."""
    if uploaded_file is None:
        return None, None, None
    try:
        raw_bytes = uploaded_file.getvalue()
        if not raw_bytes:
            return None, None, "Uploaded file is empty."
        digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
        with Image.open(io.BytesIO(raw_bytes)) as raw_pil:
            pil_img = ImageOps.exif_transpose(raw_pil)
            has_alpha = "A" in pil_img.getbands() or (
                pil_img.mode == "P" and "transparency" in pil_img.info
            )
            mode = "RGBA" if (keep_alpha and has_alpha) else "RGB"
            arr = np.array(pil_img.convert(mode), dtype=np.uint8)
        return arr, digest, None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, None, f"Could not read image file: {exc}"


def rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def array_to_data_uri(arr: np.ndarray, max_dim: int = 256) -> str:
    img = Image.fromarray(arr)
    if max(img.size) > max_dim:
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        img.thumbnail((max_dim, max_dim), resampling)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_topbar(active_garment: ActiveGarment, live_running: bool) -> None:
    if live_running:
        status_text = (
            f"Live Mirror · {active_garment.label[:32]}"
            if active_garment.label
            else "Live Mirror · Camera Active"
        )
        dot_cls = "atelier-status-dot"
    elif active_garment.label:
        short = active_garment.label[:36] + ("..." if len(active_garment.label) > 36 else "")
        status_text = f"Selected: {short}"
        dot_cls = "atelier-status-dot"
    else:
        status_text = "Select a piece below"
        dot_cls = "atelier-status-dot idle"

    st.markdown(
        f"""
        <div class="atelier-topbar">
            <div class="atelier-brand-group">
                <h1 class="atelier-wordmark">ATELIER</h1>
                <span class="atelier-tagline">Virtual Fitting Room</span>
            </div>
            <div class="atelier-status-chip">
                <span class="{dot_cls}"></span>
                <span>{html.escape(status_text)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_placeholder(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="studio-placeholder">
            <div class="studio-placeholder-title">{html.escape(title)}</div>
            <div class="studio-placeholder-body">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_telemetry_strip(left_text: str, right_text: str) -> None:
    st.markdown(
        f"""
        <div class="telemetry-strip">
            <span><strong>{html.escape(left_text)}</strong></span>
            <span>{html.escape(right_text)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="metric-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_selected_garment_card(garment: ActiveGarment) -> None:
    thumb_html = (
        f'<img src="{garment.preview_uri}" alt="{html.escape(garment.label)}" />'
        if garment.preview_uri
        else '<span style="font-size:0.74rem;color:#94908A;">No preview</span>'
    )
    st.markdown(
        f"""
        <div class="selected-card">
            <div class="selected-thumb">{thumb_html}</div>
            <p class="selected-name">{html.escape(garment.label)}</p>
            <p class="selected-sub">{html.escape(garment.subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False, max_entries=512)
def _cached_uri(path_str: str) -> str | None:
    return CatalogRepository.encode_thumbnail_data_uri(Path(path_str))


def render_collection_grid(
    repo: CatalogRepository,
    filtered_items: list[dict[str, Any]],
    *,
    page_size: int = 18,
    cols_per_row: int = 6,
) -> None:
    """Render the paginated 6-column editorial wardrobe grid."""
    hdr_left, hdr_right = st.columns([3, 2])
    with hdr_left:
        st.markdown('<div class="section-kicker">Wardrobe</div>', unsafe_allow_html=True)
        st.markdown(
            f'<h2 class="section-heading">Collection '
            f'<span style="font-family:Plus Jakarta Sans,sans-serif;font-size:0.85rem;font-weight:400;color:#6B6863;margin-left:0.45rem;">'
            f"{len(filtered_items):,} pieces</span></h2>",
            unsafe_allow_html=True,
        )

    if not filtered_items:
        st.caption("No garments match the current filters.")
        return

    total_pages = max(1, (len(filtered_items) + page_size - 1) // page_size)
    st.session_state.catalog_page = min(st.session_state.catalog_page, total_pages - 1)

    with hdr_right:
        st.write("")
        p_prev, p_info, p_next = st.columns([1, 1.3, 1], gap="small")
        with p_prev:
            if st.button("Previous", disabled=st.session_state.catalog_page == 0, width="stretch"):
                st.session_state.catalog_page -= 1
                st.rerun()
        with p_info:
            st.markdown(
                f'<div style="text-align:center;font-size:0.78rem;color:#6B6863;padding-top:0.5rem;">'
                f"Page {st.session_state.catalog_page + 1} / {total_pages}</div>",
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

    start = st.session_state.catalog_page * page_size
    visible = filtered_items[start : start + page_size]

    for row_start in range(0, len(visible), cols_per_row):
        cards = st.columns(cols_per_row, gap="medium")
        for card, item in zip(cards, visible[row_start : row_start + cols_per_row]):
            product_id = str(item.get("product_id", ""))
            is_selected = product_id == st.session_state.selected_product_id
            img_path = repo.resolve_image_path(item)
            uri = _cached_uri(str(img_path)) if img_path else None
            name = repo.display_name(item)
            color_txt = str(item.get("color") or "—")
            dept_txt = str(item.get("target_category") or "—")
            type_txt = str(item.get("clothing_type") or "Tops")
            hd_tag = " · HD" if item.get("is_hd") else ""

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
                    <div class="catalog-meta">{html.escape(dept_txt)} · {html.escape(type_txt)} · {html.escape(color_txt)}{hd_tag}</div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(
                    "Selected" if is_selected else "Try On",
                    key=f"select-{product_id}",
                    type="primary" if is_selected else "secondary",
                    width="stretch",
                ):
                    select_catalog_item(product_id)
                    st.rerun()
