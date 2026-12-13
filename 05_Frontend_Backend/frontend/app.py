"""
Atelier — Virtual Fitting Room Presentation Entrypoint (Composition Root).

Clean Layered Architecture (SOLID):
- `services/camera_service.py`: Background webcam service composing 01_Computer_Vision.CameraManager
- `services/catalog_service.py`: Modesty-filtered catalog repository with path-traversal protection
- `services/tryon_service.py`: Domain facade over 04_Virtual_TryOn.TryOnEngine
- `ui/{styles,state,components,views}.py`: Pure presentation tokens, state, widgets & mode views
"""

from __future__ import annotations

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
from services.backend_service import BackendClient  # noqa: E402
from services.catalog_service import CatalogRepository  # noqa: E402
from services.tryon_service import TryOnService  # noqa: E402
from tryon_config import TryOnConfig  # noqa: E402
from ui.components import (  # noqa: E402
    array_to_data_uri,
    decode_uploaded_image,
    render_collection_grid,
    render_selected_garment_card,
    render_topbar,
)
from ui.state import (  # noqa: E402
    ActiveGarment,
    clear_catalog_selection,
    init_session_state,
    invalidate_tryon_caches,
)
from ui.styles import ATELIER_CSS  # noqa: E402
from ui.views import (  # noqa: E402
    render_compare_modes_view,
    render_live_mirror_view,
    render_model_analytics_view,
    render_studio_photo_view,
)


@st.cache_resource(show_spinner=False)
def get_tryon_service() -> TryOnService:
    return TryOnService(project_root=PROJECT_ROOT)


@st.cache_resource(show_spinner=False)
def get_camera_service() -> CameraStreamService:
    return CameraStreamService(default_width=640, default_height=480, default_fps=20)


@st.cache_resource(show_spinner=False)
def get_catalog_repo() -> CatalogRepository:
    return CatalogRepository(project_root=PROJECT_ROOT)


@st.cache_resource(show_spinner=False)
def get_backend_client() -> BackendClient:
    return BackendClient()


# ---------------------------------------------------------------------------
# Bootstrap & Dependency Wiring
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
backend_client = get_backend_client()

if "backend_session_id" not in st.session_state:
    backend_session = backend_client.create_session()
    st.session_state.backend_session_id = (
        backend_session.get("session_id") if backend_session else None
    )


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
        custom_clothing_type = st.selectbox(
            "Category",
            ["Tops", "Outerwear", "Dresses", "Bottoms"],
            key="custom_garment_clothing_type",
        )

    active_garment = ActiveGarment(
        source=None, key="", clothing_type="Tops", label="", subtitle="", preview_uri=None
    )
    selected_garment_id: str | None = None

    if custom_garment_file is not None:
        g_arr, g_hash, g_err = decode_uploaded_image(custom_garment_file, keep_alpha=True)
        if g_err:
            st.error(g_err)
        elif g_arr is not None:
            active_garment = ActiveGarment(
                source=g_arr,
                key=f"upload:{g_hash}:{custom_clothing_type}",
                clothing_type=custom_clothing_type,
                label=custom_garment_file.name,
                subtitle=f"Custom Upload · {custom_clothing_type}",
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

    if custom_garment_file is None and "selected_item" in locals() and selected_item is not None:
        selected_garment_id = str(selected_item.get("product_id") or "")

    backend_session_id = st.session_state.get("backend_session_id")
    sync_sig = (str(backend_session_id) if backend_session_id else None, selected_garment_id)
    if backend_session_id and sync_sig != st.session_state.get("last_synced_session"):
        updated = backend_client.update_session(
            str(backend_session_id),
            selected_garment_id=selected_garment_id,
        )
        if updated is not None:
            st.session_state.last_synced_session = sync_sig

    with st.expander("Voice & Text Commands", expanded=False):
        voice_text = st.text_input(
            "Command",
            placeholder="Next, Previous, Try OutFit, Fullscreen, Stop",
            key="voice_command_text",
            label_visibility="collapsed",
        )
        mic_col, text_col = st.columns(2, gap="small")
        with mic_col:
            listen_clicked = st.button("Listen", width="stretch")
        with text_col:
            apply_clicked = st.button("Apply", width="stretch")

        voice_result = None
        if listen_clicked:
            voice_result = backend_client.listen_voice()
        elif apply_clicked and voice_text.strip():
            voice_result = backend_client.parse_voice_command(voice_text)

        if voice_result:
            command = voice_result.get("command")
            st.caption(f"Recognized: {command or 'UNKNOWN'}")
            catalog_items = catalog_repo.items
            if catalog_items:
                current_id = st.session_state.selected_product_id
                ids = [str(item["product_id"]) for item in catalog_items]
                if command == "NEXT":
                    index = ids.index(current_id) if current_id in ids else -1
                    st.session_state.selected_product_id = ids[(index + 1) % len(ids)]
                    st.session_state.confirmed_product_id = st.session_state.selected_product_id
                    st.rerun()
                elif command == "PREVIOUS":
                    index = ids.index(current_id) if current_id in ids else 0
                    st.session_state.selected_product_id = ids[(index - 1) % len(ids)]
                    st.session_state.confirmed_product_id = st.session_state.selected_product_id
                    st.rerun()
                elif command == "TRY_OUTFIT":
                    if current_id not in ids:
                        st.session_state.selected_product_id = ids[0]
                        st.session_state.confirmed_product_id = ids[0]
                    st.rerun()
                elif command == "CHANGE_COLOR":
                    current_item = catalog_repo.get_by_id(current_id)
                    current_color = str(current_item.get("color") or "") if current_item else ""
                    current_type = str(current_item.get("clothing_type") or "") if current_item else ""
                    alt_item = next(
                        (
                            item
                            for item in catalog_items
                            if str(item["product_id"]) != current_id
                            and (not current_type or str(item.get("clothing_type") or "") == current_type)
                            and str(item.get("color") or "") != current_color
                        ),
                        None,
                    )
                    next_id = (
                        str(alt_item["product_id"])
                        if alt_item is not None
                        else ids[(ids.index(current_id) + 1) % len(ids)] if current_id in ids else ids[0]
                    )
                    st.session_state.selected_product_id = next_id
                    st.session_state.confirmed_product_id = next_id
                    st.rerun()
            if command in ("FULLSCREEN", "FULL_MIRROR"):
                target_mode = "full_mirror" if command == "FULL_MIRROR" else "fullscreen"
                st.session_state.display_mode = target_mode
                backend_client.update_display(target_mode)
            elif command == "SPLIT_VIEW":
                st.session_state.display_mode = "split"
                backend_client.update_display("split")
            elif command == "STOP":
                camera_service.stop()
                st.session_state.live_mirror_running = False
                st.rerun()
            elif command == "START":
                ok_cam, cam_err = camera_service.start(int(st.session_state.get("camera_index", 0)))
                st.session_state.live_camera_error = cam_err
                st.session_state.live_mirror_running = ok_cam
                st.rerun()

    backend_health = backend_client.health()
    if backend_health:
        st.caption(
            f"Backend connected · {backend_health.get('catalog_items', 0)} catalog pieces"
        )
    else:
        st.caption("Backend unavailable · direct UI pipeline active")

    st.divider()

    st.markdown('<div class="sidebar-section-label">Filter Collection</div>', unsafe_allow_html=True)
    departments = catalog_repo.list_departments()
    selected_department = st.selectbox(
        "Category (Men / Women / Boys / Girls)", ["All", *departments], index=0
    )
    selected_type = st.selectbox("Clothing Type", ["All", *catalog_repo.list_types(selected_department)])
    selected_color = st.selectbox(
        "Color", ["All colors", *catalog_repo.list_colors(selected_department, selected_type)]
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
            "Trained Neural Try-On (GPU/CPU)"
            if tryon_service.neural_available
            else "Trained Neural Try-On (No Weights)",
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
            help="Checked: MediaPipe Binary (cool & fast). Unchecked: MediaPipe Multiclass (exact hair/jaw cutout).",
        )
        show_pipeline_stages = st.checkbox("Inspect pipeline stages", value=False)
        camera_index = st.number_input(
            "Camera index", min_value=0, max_value=4, value=0, step=1, key="camera_index"
        )

        if st.button("Reload neural weights", width="stretch"):
            ok_reload = tryon_service.reload_neural_weights()
            invalidate_tryon_caches()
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
# Header, Mode Routing & Collection Footer
# ---------------------------------------------------------------------------
render_topbar(active_garment, live_running=camera_service.is_running)

studio_mode = st.radio(
    "Studio mode",
    ["Live Mirror", "Studio Photo", "Compare Modes", "Model & Analytics"],
    horizontal=True,
    label_visibility="collapsed",
    key="studio_mode",
)

if studio_mode != "Live Mirror" and (st.session_state.live_mirror_running or camera_service.is_running):
    camera_service.stop()
    st.session_state.live_mirror_running = False
    tryon_service.reset_session()

if studio_mode == "Live Mirror":
    render_live_mirror_view(
        camera_service=camera_service,
        tryon_service=tryon_service,
        backend_client=backend_client,
        active_garment=active_garment,
        session_config=session_config,
        fast_live_seg=fast_live_seg,
        camera_index=int(camera_index),
        session_id=st.session_state.get("backend_session_id"),
    )
elif studio_mode == "Studio Photo":
    render_studio_photo_view(
        tryon_service=tryon_service,
        active_garment=active_garment,
        session_config=session_config,
        show_pipeline_stages=show_pipeline_stages,
    )
elif studio_mode == "Compare Modes":
    render_compare_modes_view(
        tryon_service=tryon_service,
        active_garment=active_garment,
        session_config=session_config,
    )
else:
    render_model_analytics_view(tryon_service=tryon_service)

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
