"""Dedicated Mode view controllers keeping app.py focused solely on composition & routing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

_FRONTEND_DIR = Path(__file__).resolve().parents[1]
_TRYON_DIR = _FRONTEND_DIR.parents[1] / "04_Virtual_TryOn"
for _p in (str(_FRONTEND_DIR), str(_TRYON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from services.camera_service import CameraStreamService
from services.tryon_service import ComparisonBundle, TryOnService
from tryon_config import TryOnConfig
from tryon_engine import TryOnResult
from ui.components import (
    decode_uploaded_image,
    render_metric_card,
    render_placeholder,
    render_telemetry_strip,
    rgb_to_png_bytes,
)
from ui.state import ActiveGarment
from services.backend_service import BackendClient


def render_live_mirror_view(
    *,
    camera_service: CameraStreamService,
    tryon_service: TryOnService,
    backend_client: BackendClient,
    active_garment: ActiveGarment,
    session_config: TryOnConfig,
    fast_live_seg: bool,
    camera_index: int,
    session_id: str | None = None,
) -> None:
    """Mode 1: Non-blocking live webcam mirror with instant garment switching."""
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

            if not is_active:
                render_placeholder(
                    "Camera ready",
                    "Click Start Mirror to open your laptop camera immediately. You can browse and switch garments below live without stopping the camera.",
                )
            else:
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

                @st.fragment(run_every=0.25)
                def _live_mirror_stream() -> None:
                    snap = camera_service.read_latest()
                    if not snap.is_running:
                        if snap.last_error:
                            st.session_state.live_camera_error = snap.last_error
                        st.session_state.live_mirror_running = False
                        st.rerun()
                        return
                    if snap.frame_bgr is None:
                        render_placeholder("Warming up camera", "Waiting for the first frame from your webcam...")
                        return

                    garment_id = ""
                    if active_garment.key.startswith("catalog:"):
                        garment_id = active_garment.key.split(":", 2)[1]

                    backend_result = None
                    # Backend /api/tryon/live does not return pose_overlay, so use local service when Show Pose is on.
                    if garment_id and not st.session_state.live_show_pose:
                        backend_result = backend_client.process_live_frame(
                            snap.frame_bgr,
                            garment_id=garment_id,
                            session_id=session_id,
                            clothing_type=active_garment.clothing_type,
                            warping_method=live_cfg.warping_method,
                            blend_mode=live_cfg.blend_mode,
                            segmentation_method=(
                                "mediapipe" if fast_live_seg else "mediapipe_multiclass"
                            ),
                            fit_scale_multiplier=live_cfg.fit_scale_multiplier,
                            vertical_offset_ratio=live_cfg.vertical_offset_ratio,
                            enable_lighting_match=live_cfg.enable_lighting_match,
                            enable_body_shading=live_cfg.enable_body_shading,
                            mirror_flip=True,
                        )

                    if backend_result is not None and "output_rgb" in backend_result:
                        out_rgb = backend_result["output_rgb"]
                        st.image(out_rgb, width="stretch", alt="Live virtual fitting mirror")
                        mode_tag = str(backend_result.get("mode_used", "fast_warp")).replace(
                            "fast_warp_", ""
                        ).upper()
                        render_telemetry_strip(
                            active_garment.label,
                            f"{float(backend_result.get('fps', 0.0)):.1f} FPS · "
                            f"{backend_result.get('timings_ms', {}).get('total_ms', 0):.0f} ms · "
                            f"{mode_tag} · {backend_result.get('alignment_status', 'UNKNOWN')}",
                        )
                    elif garment_id:
                        preview_rgb = snap.frame_bgr[:, :, ::-1][:, ::-1, :]
                        st.image(
                            preview_rgb,
                            width="stretch",
                            alt="Live camera preview while fitting is processing",
                        )
                        render_telemetry_strip(
                            active_garment.label,
                            "Waiting for backend fitting result",
                        )
                    else:
                        try:
                            out_rgb, pose_vis, res = tryon_service.process_live_frame(
                                snap.frame_bgr,
                                garment_key=active_garment.key,
                                garment_source=active_garment.source,
                                clothing_type=active_garment.clothing_type,
                                config=live_cfg,
                                fast_live_seg=fast_live_seg,
                                show_pose=bool(st.session_state.live_show_pose),
                            )
                        except Exception as exc:
                            st.error(f"Live try-on error: {exc}")
                            return

                        if st.session_state.live_show_pose and pose_vis is not None:
                            m_col, p_col = st.columns(2, gap="small")
                            m_col.image(out_rgb, width="stretch", alt="Live virtual fitting mirror")
                            p_col.image(
                                pose_vis,
                                caption="Live Body Tracking",
                                width="stretch",
                            )
                        else:
                            st.image(out_rgb, width="stretch", alt="Live virtual fitting mirror")

                        if res is not None:
                            mode_tag = res.mode_used.replace("fast_warp_", "").upper()
                            render_telemetry_strip(
                                active_garment.label,
                                f"{res.fps:.1f} FPS · "
                                f"{res.timings_ms.get('total_ms', 0):.0f} ms · "
                                f"{mode_tag} · {res.alignment_status}",
                            )
                        else:
                            render_telemetry_strip(
                                "Live Camera Preview",
                                f"{snap.resolution[0]}x{snap.resolution[1]} · "
                                "Click Try On on any piece below",
                            )

                _live_mirror_stream()
            else:
                render_placeholder(
                    "Start Mirror to begin",
                    "The camera starts immediately on click — even before choosing a garment — and lets you change pieces live.",
                )


def render_studio_photo_view(
    *,
    tryon_service: TryOnService,
    active_garment: ActiveGarment,
    session_config: TryOnConfig,
    show_pipeline_stages: bool,
) -> None:
    """Mode 2: Full-resolution upload or camera snapshot virtual try-on."""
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
                if session_config.engine_mode == "neural" and not tryon_service.neural_available:
                    st.info("Neural checkpoint is not loaded yet; falling back to Geometric Warp.")
                run_key = (
                    person_hash,
                    active_garment.key,
                    json.dumps(session_config.to_dict(), sort_keys=True),
                    show_pipeline_stages,
                    tryon_service.neural_available,
                )
                if (
                    st.session_state.cached_tryon_key == run_key
                    and isinstance(st.session_state.cached_tryon_result, TryOnResult)
                ):
                    result = st.session_state.cached_tryon_result
                else:
                    try:
                        with st.spinner("Fitting garment..."):
                            result = tryon_service.process_photo(
                                person_rgb,
                                garment_source=active_garment.source,
                                clothing_type=active_garment.clothing_type,
                                config=session_config,
                                return_intermediates=show_pipeline_stages,
                            )
                    except Exception as exc:
                        st.error(f"Fitting error: {exc}")
                        return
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


def render_compare_modes_view(
    *,
    tryon_service: TryOnService,
    active_garment: ActiveGarment,
    session_config: TryOnConfig,
) -> None:
    """Mode 3: Side-by-side comparison of Original vs Geometric Warp vs Trained Neural Refiner."""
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
            cmp_key = (
                cmp_hash,
                active_garment.key,
                json.dumps(session_config.to_dict(), sort_keys=True),
                tryon_service.neural_available,
            )
            if (
                st.session_state.cached_compare_key == cmp_key
                and isinstance(st.session_state.cached_compare_result, ComparisonBundle)
            ):
                bundle = st.session_state.cached_compare_result
            else:
                try:
                    with st.spinner("Running side-by-side comparison..."):
                        bundle = tryon_service.compare_modes(
                            cmp_rgb,
                            garment_source=active_garment.source,
                            clothing_type=active_garment.clothing_type,
                            base_config=session_config,
                        )
                except Exception as exc:
                    st.error(f"Comparison error: {exc}")
                    return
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
                        "Run `python 04_Virtual_TryOn/train_neural_refiner.py` to generate trained weights.",
                    )
        else:
            render_placeholder(
                "Upload a photo and select a piece",
                "Compare the original frame, geometric TPS warp, and trained neural refiner side by side.",
            )


def render_model_analytics_view(*, tryon_service: TryOnService) -> None:
    """Mode 4: Real training/validation convergence curves and anti-overfitting audit metrics."""
    report = tryon_service.load_training_report()
    with st.container(border=True):
        st.markdown('<div class="section-kicker">Validation & Generalization</div>', unsafe_allow_html=True)
        st.markdown('<h2 class="section-heading">Trained Model Analytics</h2>', unsafe_allow_html=True)

        if report is None:
            render_placeholder(
                "Training report not generated yet",
                "Run `python 04_Virtual_TryOn/train_neural_refiner.py` to populate held-out validation curves here.",
            )
            return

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
            st.caption(
                "Unseen Held-Out Test Subjects: Agnostic · Warped · Warp Baseline · Trained Neural · Ground Truth"
            )
            st.image(str(grid_p), width="stretch")
