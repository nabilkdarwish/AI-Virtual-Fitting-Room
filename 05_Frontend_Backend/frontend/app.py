"""
Atelier — Virtual Fitting Room Presentation Entrypoint.

Layered Architecture:
- `services/camera_service.py`: Background thread-safe webcam manager (zero UI blocking)
- `services/catalog_service.py`: Unified HD Studio + Fashion Catalog repository
- `services/tryon_service.py`: Clean facade over 04_Virtual_TryOn.TryOnEngine (Neural / Warp / CatVTON)
- `ui/{styles,state,components}.py`: Pure editorial presentation layer & state management
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import streamlit as st

# Keep OpenCV threading modest so laptop CPU & fans stay cool and quiet
cv2.setNumThreads(2)

FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FRONTEND_DIR.parents[1]
TRYON_DIR = PROJECT_ROOT / "04_Virtual_TryOn"
for _p in (str(FRONTEND_DIR), str(TRYON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from services.camera_service import CameraStreamService  # noqa: E402
from services.catalog_service import CatalogRepository  # noqa: E402
from services.tryon_service import TryOnService  # noqa: E402
from tryon_config import TryOnConfig  # noqa: E402
from tryon_engine import TryOnResult  # noqa: E402
from ui.components import (  # noqa: E402
    array_to_data_uri,
    decode_uploaded_image,
    render_collection_grid,
    render_metric_card,
    render_placeholder,
    render_selected_garment_card,
    render_telemetry_strip,
    render_topbar,
    rgb_to_png_bytes,
)
from ui.state import ActiveGarment, clear_catalog_selection, init_session_state  # noqa: E402
from ui.styles import ATELIER_CSS  # noqa: E402


@st.cache_resource(show_spinner=False)
def get_tryon_service() -> TryOnService:
    return TryOnService(project_root=PROJECT_ROOT)


@st.cache_resource(show_spinner=False)
def get_camera_service() -> CameraStreamService:
    return CameraStreamService(default_width=640, default_height=480, default_fps=20)


@st.cache_resource(show_spinner=False)
def get_catalog_repo() -> CatalogRepository:
    return CatalogRepository(project_root=PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Page Bootstrap
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Atelier — Virtual Fitting Room",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(ATELIER_CSS, unsafe_allow_html=True)
init_session_state()

tryon_service = get_tryon_service()
camera_service = get_camera_service()
catalog_repo = get_catalog_repo()


# ---------------------------------------------------------------------------
# Sidebar — Selected Piece, Wardrobe Filters, Fit Controls, Engineering Drawer
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-section-label">Selected Piece</div>', unsafe_allow_html=True)

    with st.expander("Upload your own garment", expanded=False):
        custom_garment_file = st.file_uploader(
            "Garment image",
            type=["jpg", "jpeg", "png"],
            key="custom_garment_uploader",
            label_visibility="collapsed",
        )

    active_garment = ActiveGarment(
        source=None,
        key="",
        clothing_type="Tops",
        label="",
        subtitle="",
        preview_uri=None,
    )

    if custom_garment_file is not None:
        g_arr, g_hash, g_err = decode_uploaded_image(custom_garment_file, keep_alpha=True)
        if g_err:
            st.error(g_err)
        elif g_arr is not None:
            active_garment = ActiveGarment(
                source=g_arr,
                key=f"upload:{g_hash}",
                clothing_type="Tops",
                label=custom_garment_file.name,
                subtitle="Custom Upload · Tops",
                preview_uri=array_to_data_uri(g_arr),
                is_custom_upload=True,
            )
            render_selected_garment_card(active_garment)
    else:
        selected_item = catalog_repo.get_by_id(st.session_state.selected_product_id)
        if selected_item is not None:
            img_path = catalog_repo.resolve_image_path(selected_item)
            label = catalog_repo.display_name(selected_item)
            ctype = str(selected_item.get("clothing_type") or "Tops")
            dept = str(selected_item.get("target_category") or "Collection")
            color_txt = str(selected_item.get("color") or "—")
            active_garment = ActiveGarment(
                source=img_path,
                key=f"catalog:{selected_item.get('product_id')}:{ctype}",
                clothing_type=ctype,
                label=label,
                subtitle=f"{dept} · {ctype} · {color_txt}",
                preview_uri=CatalogRepository.encode_thumbnail_data_uri(img_path),
            )
            render_selected_garment_card(active_garment)
            if st.button("Remove piece", width="stretch"):
                clear_catalog_selection()
                st.rerun()
        else:
            st.caption("Choose any piece from the collection below or upload a garment photo.")

    st.divider()

    st.markdown('<div class="sidebar-section-label">Filter Collection</div>', unsafe_allow_html=True)
    departments = catalog_repo.list_departments()
    selected_department = st.selectbox("Category (Men / Women / Boys / Girls)", ["All", *departments], index=0)

    selected_type = st.selectbox("Clothing Type", ["All", *catalog_repo.list_types(selected_department)])
    selected_color = st.selectbox(
        "Color",
        ["All colors", *catalog_repo.list_colors(selected_department, selected_type)],
    )
    hd_only = st.checkbox("HD Studio pieces only", value=False)
    search_text = st.text_input("Search", placeholder="Shirt, polo, navy, blazer...")

    filter_sig = (selected_department, selected_type, selected_color, hd_only, search_text.strip())
    if filter_sig != st.session_state.filter_signature:
        st.session_state.filter_signature = filter_sig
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
        engine_choices = [
            "Trained Neural Try-On (GPU/CPU)" if tryon_service.neural_available else "Trained Neural Try-On (Training...)",
            "Precision Warp (TPS / Module 04)",
            "CatVTON Diffusion (Module 03)",
        ]
        default_engine_idx = 0 if tryon_service.neural_available else 1
        engine_label = st.selectbox("Inference engine", engine_choices, index=default_engine_idx)
        if "Neural" in engine_label:
            engine_mode = "neural"
        elif "CatVTON" in engine_label:
            engine_mode = "ai_enhanced"
            st.caption("CatVTON requires >=8 GB VRAM; falls back to baseline on 4 GB VRAM or CPU.")
        else:
            engine_mode = "fast_warp"

        warping_method = st.selectbox("Warping geometry", ["tps", "perspective", "affine"], index=0)
        blend_mode = st.selectbox("Compositing blend", ["feathered", "alpha", "seamless"], index=0)
        fast_live_seg = st.checkbox(
            "Fast live segmentation",
            value=True,
            help="Checked: MediaPipe Binary (~10 FPS). Unchecked: MediaPipe Multiclass (~5 FPS, exact hair/jaw cutout).",
        )
        show_pipeline_stages = st.checkbox("Inspect pipeline stages", value=False)
        camera_index = st.number_input("Camera index", min_value=0, max_value=4, value=0, step=1)

        if st.button("Reload neural weights", width="stretch"):
            ok_reload = tryon_service.reload_neural_weights()
            st.caption("Neural checkpoint loaded." if ok_reload else "Checkpoint not found yet.")

        st.markdown("---")
        st.caption("Connected Architecture")
        for mod_name, info in tryon_service.get_module_status().items():
            badge = "Ready" if info.get("connected") else "Pending"
            st.caption(f"{mod_name} — {badge} ({info.get('owner')})")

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
# Editorial Header & Top Mode Switcher (4 Complete Modes)
# ---------------------------------------------------------------------------
render_topbar(active_garment, live_running=camera_service.is_running)

studio_mode = st.radio(
    "Studio mode",
    ["Live Mirror", "Studio Photo", "Compare Modes", "Model & Analytics"],
    horizontal=True,
    label_visibility="collapsed",
)

# Guarantee hardware webcam is released immediately whenever user leaves Live Mirror
if studio_mode != "Live Mirror" and (st.session_state.live_mirror_running or camera_service.is_running):
    camera_service.stop()
    st.session_state.live_mirror_running = False
    tryon_service.reset_session()


# ---------------------------------------------------------------------------
# MODE 1: LIVE MIRROR (Non-blocking Background Camera + @st.fragment Streaming)
# ---------------------------------------------------------------------------
if studio_mode == "Live Mirror":
    left_col, right_col = st.columns([0.92, 1.38], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Camera Control</div>', unsafe_allow_html=True)
            st.markdown('<h2 class="section-heading">Live Studio</h2>', unsafe_allow_html=True)

            is_active = st.session_state.live_mirror_running and camera_service.is_running
            b1, b2 = st.columns(2, gap="small")
            with b1:
                if st.button("Start Mirror", type="primary", width="stretch", disabled=is_active):
                    ok_cam, err_cam = camera_service.start(camera_index=int(camera_index))
                    if ok_cam:
                        st.session_state.live_mirror_running = True
                        st.session_state.live_camera_error = None
                        tryon_service.reset_session()
                    else:
                        st.session_state.live_mirror_running = False
                        st.session_state.live_camera_error = err_cam
                    st.rerun()
            with b2:
                if st.button("Stop", type="secondary", width="stretch", disabled=not is_active):
                    camera_service.stop()
                    st.session_state.live_mirror_running = False
                    tryon_service.reset_session()
                    st.rerun()

            st.session_state.live_show_pose = st.checkbox(
                "Show live body keypoints",
                value=st.session_state.live_show_pose,
            )

            if st.session_state.live_camera_error:
                st.error(st.session_state.live_camera_error)

            pose_slot = st.empty()
            if not is_active:
                render_placeholder(
                    "Camera ready",
                    "Click Start Mirror to open your laptop camera immediately. You can browse and switch garments below live without stopping the camera.",
                )
            elif not st.session_state.live_show_pose:
                render_placeholder(
                    "Mirror streaming",
                    "Stand or sit roughly 1 to 1.5 meters from the webcam. Click any garment in the Collection below to switch pieces live.",
                )

    with right_col:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Live Output</div>', unsafe_allow_html=True)
            st.markdown('<h2 class="section-heading">Fitting Mirror</h2>', unsafe_allow_html=True)

            if st.session_state.live_mirror_running and camera_service.is_running:
                live_cfg = (
                    TryOnConfig(**{**session_config.to_dict(), "engine_mode": "fast_warp"}).validate()
                    if session_config.engine_mode == "ai_enhanced"
                    else session_config
                )

                @st.fragment(run_every=0.18)
                def _live_mirror_stream() -> None:
                    snap = camera_service.read_latest()
                    if not snap.is_running:
                        if snap.last_error:
                            st.error(snap.last_error)
                        st.session_state.live_mirror_running = False
                        return
                    if snap.frame_bgr is None:
                        render_placeholder("Warming up camera", "Waiting for the first frame from your webcam...")
                        return

                    out_rgb, pose_vis, res = tryon_service.process_live_frame(
                        snap.frame_bgr,
                        garment_key=active_garment.key,
                        garment_source=active_garment.source,
                        clothing_type=active_garment.clothing_type,
                        config=live_cfg,
                        fast_live_seg=fast_live_seg,
                        show_pose=bool(st.session_state.live_show_pose),
                    )
                    st.image(out_rgb, width="stretch")

                    if st.session_state.live_show_pose and pose_vis is not None:
                        pose_slot.image(pose_vis, caption="Live Body Tracking", width="stretch")

                    if res is not None:
                        mode_tag = res.mode_used.replace("fast_warp_", "").upper()
                        render_telemetry_strip(
                            active_garment.label,
                            f"{res.fps:.1f} FPS · {res.timings_ms.get('total_ms', 0):.0f} ms · {mode_tag} · {res.alignment_status}",
                        )
                    else:
                        render_telemetry_strip(
                            "Live Camera Preview",
                            f"{snap.resolution[0]}x{snap.resolution[1]} · Click Try On on any piece below",
                        )

                _live_mirror_stream()
            else:
                render_placeholder(
                    "Start Mirror to begin",
                    "The camera starts immediately on click — even before choosing a garment — and lets you change pieces live.",
                )


# ---------------------------------------------------------------------------
# MODE 2: STUDIO PHOTO (Upload Photo or Camera Snapshot)
# ---------------------------------------------------------------------------
elif studio_mode == "Studio Photo":
    left_col, right_col = st.columns([1.0, 1.2], gap="large")
    person_rgb = None
    person_hash = None

    with left_col:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Step 01</div>', unsafe_allow_html=True)
            st.markdown('<h2 class="section-heading">Your Photo</h2>', unsafe_allow_html=True)

            photo_method = st.radio(
                "Photo source",
                ["Upload Photo", "Camera Snapshot"],
                horizontal=True,
                label_visibility="collapsed",
            )
            if photo_method == "Camera Snapshot":
                cam_file = st.camera_input("Snapshot", label_visibility="collapsed")
                if cam_file is not None:
                    person_rgb, person_hash, p_err = decode_uploaded_image(cam_file)
                    if p_err:
                        st.error(p_err)
                    elif person_rgb is not None:
                        st.image(person_rgb, width="stretch")
                else:
                    st.caption("Position yourself ~1 m from the camera with both shoulders clearly visible.")
            else:
                uploaded = st.file_uploader(
                    "Upload front-facing photo",
                    type=["jpg", "jpeg", "png"],
                    label_visibility="collapsed",
                )
                if uploaded is not None:
                    person_rgb, person_hash, p_err = decode_uploaded_image(uploaded)
                    if p_err:
                        st.error(p_err)
                    elif person_rgb is not None:
                        st.image(person_rgb, width="stretch")
                else:
                    render_placeholder(
                        "Upload a portrait or full-body photo",
                        "Front-facing photos in even room lighting deliver the sharpest collar and sleeve drape.",
                    )

    with right_col:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Step 02</div>', unsafe_allow_html=True)
            st.markdown('<h2 class="section-heading">Fitting Preview</h2>', unsafe_allow_html=True)

            if person_rgb is not None and active_garment.source is not None:
                run_key = (
                    person_hash,
                    active_garment.key,
                    json.dumps(session_config.to_dict(), sort_keys=True),
                    show_pipeline_stages,
                )
                if (
                    st.session_state.cached_tryon_key == run_key
                    and isinstance(st.session_state.cached_tryon_result, TryOnResult)
                ):
                    result = st.session_state.cached_tryon_result
                else:
                    with st.spinner("Fitting garment..."):
                        result = tryon_service.process_photo(
                            person_rgb,
                            garment_source=active_garment.source,
                            clothing_type=active_garment.clothing_type,
                            config=session_config,
                            return_intermediates=show_pipeline_stages,
                        )
                    st.session_state.cached_tryon_key = run_key
                    st.session_state.cached_tryon_result = result

                if result.success:
                    st.image(result.final_frame, width="stretch")
                    render_telemetry_strip(
                        active_garment.label,
                        f"{result.timings_ms.get('total_ms', 0):.0f} ms · {result.fps:.1f} FPS · {result.mode_used.upper()}",
                    )
                    st.write("")
                    st.download_button(
                        label="Save Look (PNG)",
                        data=rgb_to_png_bytes(result.final_frame),
                        file_name="atelier_fitting_result.png",
                        mime="image/png",
                        type="primary",
                        width="stretch",
                    )
                else:
                    st.warning(result.status_message)
                    st.image(result.final_frame, width="stretch")

                if show_pipeline_stages and result.intermediates:
                    with st.expander("Pipeline Stages & Timings", expanded=True):
                        stage_cols = st.columns(4)
                        for col, (k, ttl) in zip(
                            stage_cols,
                            [
                                ("garment_cutout", "01 · Garment Cutout"),
                                ("pose_overlay", "02 · Pose & Alignment"),
                                ("agnostic_image", "03 · Agnostic Mask"),
                                ("warped_garment", "04 · Warped Garment"),
                            ],
                        ):
                            if k in result.intermediates:
                                col.image(result.intermediates[k], caption=ttl, width="stretch")
                        st.json(result.timings_ms)
            elif active_garment.source is None:
                render_placeholder(
                    "Choose a piece below",
                    "Select Try On on any garment in the Collection or upload a garment image from the sidebar.",
                )
            else:
                render_placeholder(
                    "Waiting for your photo",
                    "Upload a photo or capture a snapshot on the left to generate the fitting preview.",
                )


# ---------------------------------------------------------------------------
# MODE 3: COMPARE MODES (Original vs Precision Warp vs Trained Neural Refiner)
# ---------------------------------------------------------------------------
elif studio_mode == "Compare Modes":
    with st.container(border=True):
        st.markdown('<div class="section-kicker">Side-by-Side Evaluation</div>', unsafe_allow_html=True)
        st.markdown('<h2 class="section-heading">Compare Fitting Engines</h2>', unsafe_allow_html=True)

        cmp_upload = st.file_uploader(
            "Upload a photo to compare Geometric Warp vs Trained Neural Refiner",
            type=["jpg", "jpeg", "png"],
            key="compare_uploader",
        )
        cmp_rgb, cmp_hash, cmp_err = decode_uploaded_image(cmp_upload)
        if cmp_err:
            st.error(cmp_err)

        if cmp_rgb is not None and active_garment.source is not None:
            cmp_key = (cmp_hash, active_garment.key, json.dumps(session_config.to_dict(), sort_keys=True))
            if st.session_state.cached_compare_key == cmp_key and st.session_state.cached_compare_result is not None:
                bundle = st.session_state.cached_compare_result
            else:
                with st.spinner("Running side-by-side comparison..."):
                    bundle = tryon_service.compare_modes(
                        cmp_rgb,
                        garment_source=active_garment.source,
                        clothing_type=active_garment.clothing_type,
                        base_config=session_config,
                    )
                st.session_state.cached_compare_key = cmp_key
                st.session_state.cached_compare_result = bundle

            c1, c2, c3 = st.columns(3, gap="medium")
            with c1:
                st.caption("01 · Original Photo")
                st.image(bundle.original_rgb, width="stretch")
            with c2:
                st.caption(
                    f"02 · Geometric Warp ({bundle.fast_warp.timings_ms.get('total_ms', 0):.0f} ms)"
                )
                st.image(bundle.fast_warp.final_frame, width="stretch")
            with c3:
                if bundle.neural is not None:
                    st.caption(
                        f"03 · Trained Neural Refiner ({bundle.neural.timings_ms.get('total_ms', 0):.0f} ms)"
                    )
                    st.image(bundle.neural.final_frame, width="stretch")
                else:
                    render_placeholder(
                        "Neural checkpoint pending",
                        "Once training finishes, the trained neural try-on output appears here automatically.",
                    )
        else:
            render_placeholder(
                "Upload a photo and select a piece",
                "Compare the original frame, geometric TPS warp, and trained neural refiner side by side.",
            )


# ---------------------------------------------------------------------------
# MODE 4: MODEL & ANALYTICS (Real Training Curves & Anti-Overfitting Audit)
# ---------------------------------------------------------------------------
else:
    report = tryon_service.load_training_report()
    with st.container(border=True):
        st.markdown('<div class="section-kicker">Validation & Generalization</div>', unsafe_allow_html=True)
        st.markdown('<h2 class="section-heading">Trained Model Analytics</h2>', unsafe_allow_html=True)

        if report is None:
            render_placeholder(
                "Training report not generated yet",
                "Run `python 04_Virtual_TryOn/train_neural_refiner.py` to train the model and populate held-out validation curves here.",
            )
        else:
            test_m = report.get("held_out_test", {})
            anti = report.get("anti_overfitting", {})
            splits = report.get("dataset_splits", {})

            m1, m2, m3, m4 = st.columns(4, gap="medium")
            with m1:
                render_metric_card(
                    "Held-Out Test SSIM",
                    f"{test_m.get('ssim', 0.0):.4f}",
                    f"Warp baseline: {test_m.get('warp_baseline_ssim', 0.0):.4f}",
                )
            with m2:
                render_metric_card(
                    "Held-Out Test PSNR",
                    f"{test_m.get('psnr', 0.0):.2f} dB",
                    f"Warp baseline: {test_m.get('warp_baseline_psnr', 0.0):.2f} dB",
                )
            with m3:
                gap = float(anti.get("overfit_gap_at_best", 0.0))
                render_metric_card(
                    "Val - Train Gap",
                    f"{gap:+.4f}",
                    f"Best epoch: {anti.get('best_epoch', '—')} · Dropout {anti.get('dropout2d', 0.15)}",
                )
            with m4:
                render_metric_card(
                    "Dataset Split",
                    f"{splits.get('train', 0)} / {splits.get('val', 0)} / {splits.get('test', 0)}",
                    f"Train / Val / Test · {report.get('gpu_name', 'CPU')}",
                )

            st.write("")
            curves_p = Path(report["curves_path"])
            if curves_p.is_file():
                st.caption("Training vs Validation Convergence (Anti-Overfitting Verification)")
                st.image(str(curves_p), width="stretch")

            grid_p = Path(report["grid_path"])
            if grid_p.is_file():
                st.write("")
                st.caption("Unseen Held-Out Test Subjects: Agnostic · Warped · Warp Baseline · Trained Neural · Ground Truth")
                st.image(str(grid_p), width="stretch")


# ---------------------------------------------------------------------------
# Wardrobe Collection Grid (Always visible & clickable even while Live Mirror runs!)
# ---------------------------------------------------------------------------
if studio_mode != "Model & Analytics":
    st.divider()
    filtered_items = catalog_repo.filter_items(
        department=selected_department,
        clothing_type=selected_type,
        color=selected_color,
        query=search_text,
        hd_only=hd_only,
    )
    render_collection_grid(catalog_repo, filtered_items, page_size=18, cols_per_row=6)
