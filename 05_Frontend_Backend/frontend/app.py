"""Streamlit interface for the AI Virtual Fitting Room — integrated with Modules 01, 02, and 04."""

from __future__ import annotations

import hashlib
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


def display_name(item: dict[str, Any]) -> str:
    return str(item.get("product_name") or item.get("product_id") or "Garment")


def show_garment_image(item: dict[str, Any], *, width: str = "stretch") -> None:
    path = image_for(item)
    if path:
        st.image(str(path), width=width)
    else:
        st.caption("Product image not found in Dataset/Catalog.")


def _decode_uploaded_image(
    uploaded_file: Any,
    *,
    keep_alpha: bool = False,
) -> tuple[np.ndarray | None, str | None, str | None]:
    """
    Safely decode a Streamlit UploadedFile / camera_input into a uint8 numpy array.

    Applies EXIF orientation transposition, handles repeated reruns via `getvalue()`,
    and returns `(image_array, sha256_hex, error_message)`.
    """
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


st.set_page_config(
    page_title="AI Virtual Fitting Room",
    page_icon="🪞",
    layout="wide",
    initial_sidebar_state="expanded",
)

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

st.title("🪞 AI-Powered Virtual Fitting Room")
st.caption(
    "Integrated pipeline: 01_Computer_Vision (Youssef) → 02_Image_Processing (Metwally) → "
    "04_Virtual_TryOn (Nabil) → 05_Frontend_Backend (Nour)"
)

with st.sidebar:
    st.header("Filter catalog")
    categories = sorted(
        {str(item.get("target_category", "Other")) for item in catalog}
    )
    selected_category = st.selectbox("Category", ["All", *categories])
    category_items = (
        catalog
        if selected_category == "All"
        else [item for item in catalog if item.get("target_category") == selected_category]
    )

    clothing_types = sorted(
        {str(item.get("clothing_type", "Other")) for item in category_items}
    )
    selected_type = st.selectbox("Clothing type", ["All", *clothing_types])

    colors = sorted({str(item.get("color", "Other")) for item in category_items})
    selected_color = st.selectbox("Color", ["All colors", *colors])
    search_text = st.text_input("Search by product name or ID")

    # Reset pagination cleanly whenever the user changes any filter
    current_filter_sig = (selected_category, selected_type, selected_color, search_text.strip())
    if current_filter_sig != st.session_state.filter_signature:
        st.session_state.filter_signature = current_filter_sig
        st.session_state.catalog_page = 0

    st.divider()
    st.subheader("Try-On Engine Settings")
    engine_mode_label = st.selectbox(
        "Engine mode",
        ["Fast Real-Time Warp (04)", "AI Model (03_AI_Models)"],
        index=0,
        help="Fast Warp uses Pose + TPS Warping + 3D Shading (works smoothly on any laptop); AI Model uses CatVTON (needs 8GB+ GPU, falls back to classical baseline on 4GB/CPU).",
    )
    engine_mode = "ai_enhanced" if "03_AI_Models" in engine_mode_label else "fast_warp"
    if engine_mode == "ai_enhanced":
        st.caption(
            "⚠️ CatVTON Diffusion needs ≥8 GB VRAM; on 4 GB VRAM or CPU, `03_AI_Models` automatically uses its classical baseline fallback."
        )
    warping_method = st.selectbox(
        "Warping method",
        ["tps", "perspective", "affine"],
        index=0,
        help="TPS (Thin Plate Spline) conforms best to torso shape; Affine is fastest.",
    )
    blend_mode = st.selectbox("Blending mode", ["feathered", "alpha", "seamless"], index=0)
    fit_scale = st.slider("Fit scale", min_value=0.75, max_value=1.35, value=1.0, step=0.05)
    vertical_offset = st.slider(
        "Vertical shift", min_value=-0.15, max_value=0.15, value=0.0, step=0.02
    )
    enable_lighting = st.checkbox("Match room lighting", value=True)
    enable_shading = st.checkbox("3D torso shading", value=True)
    fast_live_seg = st.checkbox(
        "Fast Live Segmentation",
        value=True,
        help="Checked: MediaPipe Binary (~9 FPS on CPU, simple head box). Unchecked: MediaPipe Multiclass (~5 FPS, pixel-accurate jaw/neck/hair/hand cutout).",
    )
    show_live_pose = st.checkbox("Show live pose skeleton", value=True)
    show_pipeline_stages = st.checkbox("Show pipeline stages (Debug)", value=False)

    # Isolated per-session config (never mutates shared engine across browser tabs)
    session_config = TryOnConfig(
        engine_mode=engine_mode,
        warping_method=warping_method,
        blend_mode=blend_mode,
        fit_scale_multiplier=fit_scale,
        vertical_offset_ratio=vertical_offset,
        enable_lighting_match=enable_lighting,
        enable_body_shading=enable_shading,
    ).validate()

    st.divider()
    st.subheader("Selected garment")
    selected_item = catalog_by_id.get(st.session_state.selected_product_id)
    custom_garment_file = st.file_uploader(
        "Or upload a custom garment image",
        type=["jpg", "jpeg", "png"],
        key="custom_garment_uploader",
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
            st.image(g_arr, caption=active_garment_label, width="stretch")
    elif selected_item:
        show_garment_image(selected_item)
        active_garment_label = display_name(selected_item)
        active_garment_type = str(selected_item.get("clothing_type") or "Tops")
        active_garment_source = image_for(selected_item)
        active_garment_key = f"catalog:{selected_item.get('product_id')}:{active_garment_type}"
        st.write(active_garment_label)
        st.caption(f"Product ID: {selected_item.get('product_id', '—')} · {active_garment_type}")
        if st.button("Clear selection", width="stretch"):
            st.session_state.selected_product_id = ""
            st.session_state.confirmed_product_id = ""
            st.session_state.cached_tryon_key = None
            st.session_state.cached_tryon_result = None
            st.rerun()
    else:
        st.caption("Choose an item from the catalog or upload a garment image.")

    with st.expander("Module Integration Status", expanded=False):
        for mod_name, info in engine.get_module_status().items():
            badge = "✅" if info.get("connected") else "⏳"
            st.markdown(f"**{badge} {mod_name}** ({info.get('owner')})")
            st.caption(str(info.get("note", "")))


left, right = st.columns([1, 1.35], gap="large")
with left:
    st.subheader("Input source")
    image_source = st.radio(
        "Input mode",
        ["Take a photo", "Upload an image", "Live Mirror (Webcam)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    # Stop live mirror automatically if user switches back to photo/upload mode
    if image_source != "Live Mirror (Webcam)" and st.session_state.live_mirror_running:
        st.session_state.live_mirror_running = False
        engine.reset_session()

    person_rgb: np.ndarray | None = None
    person_hash: str | None = None
    if image_source == "Take a photo":
        cam_file = st.camera_input("Take a photo")
        if cam_file is not None:
            person_rgb, person_hash, p_err = _decode_uploaded_image(cam_file, keep_alpha=False)
            if p_err:
                st.error(p_err)
            elif person_rgb is not None:
                st.image(person_rgb, caption="Captured photo", width="stretch")
        else:
            st.info("Take a photo with your laptop camera to start.")
    elif image_source == "Upload an image":
        uploaded = st.file_uploader(
            "Choose a JPG or PNG image",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded is not None:
            person_rgb, person_hash, p_err = _decode_uploaded_image(uploaded, keep_alpha=False)
            if p_err:
                st.error(p_err)
            elif person_rgb is not None:
                st.image(person_rgb, caption="Uploaded photo", width="stretch")
        else:
            st.info("Upload a front-facing photo to try on clothes.")
    else:
        st.info(
            "Live Mirror uses your built-in laptop webcam (`index=0`) via "
            "`01_Computer_Vision.CameraManager`. Sit ~1–1.5m back so both shoulders are visible."
        )
        cam_col1, cam_col2 = st.columns(2)
        with cam_col1:
            if st.button("▶ Start Live Mirror", type="primary", width="stretch"):
                st.session_state.live_mirror_running = True
        with cam_col2:
            if st.button("⏹ Stop Live Mirror", width="stretch"):
                st.session_state.live_mirror_running = False
                engine.reset_session()
        live_pose_placeholder = st.empty()

with right:
    st.subheader("Virtual Try-On Result")
    if image_source == "Live Mirror (Webcam)":
        if active_garment_source is None:
            st.warning("Select a garment from the catalog (or upload one in the sidebar) first.")
        elif st.session_state.live_mirror_running:
            frame_placeholder = st.empty()
            metrics_placeholder = st.empty()
            try:
                # Pre-load & cut out the garment ONCE before the webcam loop (critical for FPS)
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
                                st.error("Laptop camera stream disconnected.")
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
                                caption=f"Live Pose & Alignment ({res.alignment_status})",
                                width="stretch",
                            )
                        frame_placeholder.image(
                            res.final_frame,
                            caption=f"Live Mirror · {active_garment_label}",
                            width="stretch",
                        )
                        metrics_placeholder.caption(
                            f"{res.status_message} | FPS: {res.fps} | "
                            f"Pose: {res.pose_source} | Seg: {res.segmentation_method}"
                        )
            except Exception as exc:
                st.error(f"Unable to open laptop webcam: {exc}")
                st.session_state.live_mirror_running = False
        else:
            st.info(
                "Click **Start Live Mirror** on the left to stream your webcam with virtual try-on."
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
                with st.spinner("Running CV → Image Processing → Virtual Try-On pipeline..."):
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
                st.image(
                    result.final_frame,
                    caption=f"Try-On Output · {active_garment_label}",
                    width="stretch",
                )
                st.success(result.status_message)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Latency", f"{result.timings_ms.get('total_ms', 0):.1f} ms")
                m2.metric("Throughput", f"{result.fps:.1f} FPS")
                m3.metric("Warp Mode", result.mode_used.replace("fast_warp_", "").upper())
                m4.metric("Segmentation", result.segmentation_method)

                st.download_button(
                    label="⬇ Download Try-On Image (PNG)",
                    data=_rgb_to_png_bytes(result.final_frame),
                    file_name="virtual_tryon_result.png",
                    mime="image/png",
                    width="stretch",
                )
            else:
                st.warning(result.status_message)
                st.image(result.final_frame, caption="Input frame", width="stretch")

            if show_pipeline_stages and result.intermediates:
                with st.expander("Pipeline Stages & Diagnostics", expanded=True):
                    stage_cols = st.columns(4)
                    stage_specs = [
                        ("garment_cutout", "1. Garment Cutout"),
                        ("pose_overlay", "2. Pose & Alignment"),
                        ("agnostic_image", "3. Agnostic Mask (02)"),
                        ("warped_garment", "4. Warped Garment (04)"),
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
            st.info(
                "Choose a garment from the catalog below (or upload a garment image in the sidebar)."
            )
        else:
            st.info("Take or upload a photo on the left to generate the virtual try-on result.")

st.divider()
st.subheader("Clothing catalog")

if not catalog:
    st.warning(
        "Catalog metadata not found (`Dataset/Catalog/catalog_metadata.json`). "
        "You can still upload a custom garment in the sidebar."
    )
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

    if not filtered_items:
        st.warning("No products match the current filters.")
    else:
        total_pages = max(1, (len(filtered_items) + PAGE_SIZE - 1) // PAGE_SIZE)
        st.session_state.catalog_page = min(st.session_state.catalog_page, total_pages - 1)
        page_columns = st.columns([1, 3, 1])
        with page_columns[0]:
            if st.button("← Previous", disabled=st.session_state.catalog_page == 0):
                st.session_state.catalog_page -= 1
                st.rerun()
        with page_columns[1]:
            st.caption(
                f"Page {st.session_state.catalog_page + 1} of {total_pages} · "
                f"{len(filtered_items)} products"
            )
        with page_columns[2]:
            if st.button("Next →", disabled=st.session_state.catalog_page >= total_pages - 1):
                st.session_state.catalog_page += 1
                st.rerun()

        start = st.session_state.catalog_page * PAGE_SIZE
        visible_items = filtered_items[start : start + PAGE_SIZE]
        for row_start in range(0, len(visible_items), 3):
            cards = st.columns(3, gap="medium")
            for card, item in zip(cards, visible_items[row_start : row_start + 3]):
                product_id = str(item.get("product_id", ""))
                with card:
                    show_garment_image(item)
                    st.markdown(f"**{display_name(item)}**")
                    st.caption(
                        f"{item.get('target_category', '—')} · "
                        f"{item.get('color', '—')} · #{product_id}"
                    )
                    is_selected = product_id == st.session_state.selected_product_id
                    if st.button(
                        "Selected ✓" if is_selected else "Try this item",
                        key=f"select-{product_id}",
                        type="primary" if is_selected else "secondary",
                        width="stretch",
                    ):
                        st.session_state.selected_product_id = product_id
                        st.session_state.confirmed_product_id = product_id
                        st.rerun()
