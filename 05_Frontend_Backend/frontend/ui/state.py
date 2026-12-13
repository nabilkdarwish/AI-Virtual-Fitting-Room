"""Typed session state initialization and helpers (single source of truth)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st


@dataclass
class ActiveGarment:
    """Resolved garment selection from either the catalog or a custom upload."""

    source: Path | np.ndarray | None
    key: str
    clothing_type: str
    label: str
    subtitle: str
    preview_uri: str | None
    is_custom_upload: bool = False


def init_session_state() -> None:
    """Guarantee all session keys exist with deterministic defaults."""
    defaults: dict[str, Any] = {
        "studio_mode": "Live Mirror",
        "display_mode": "split",
        "selected_product_id": "",
        "confirmed_product_id": "",
        "last_synced_session": None,
        "catalog_page": 0,
        "filter_signature": (),
        "live_mirror_running": False,
        "live_show_pose": False,
        "live_camera_error": None,
        "cached_tryon_key": None,
        "cached_tryon_result": None,
        "cached_compare_key": None,
        "cached_compare_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def invalidate_tryon_caches() -> None:
    st.session_state.cached_tryon_key = None
    st.session_state.cached_tryon_result = None
    st.session_state.cached_compare_key = None
    st.session_state.cached_compare_result = None


def select_catalog_item(product_id: str) -> None:
    st.session_state.selected_product_id = str(product_id)
    st.session_state.confirmed_product_id = str(product_id)


def clear_catalog_selection() -> None:
    st.session_state.selected_product_id = ""
    st.session_state.confirmed_product_id = ""
    invalidate_tryon_caches()
