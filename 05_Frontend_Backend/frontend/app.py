"""Streamlit interface for the AI Virtual Fitting Room."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]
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
        st.image(str(path), use_container_width=(width == "stretch"))
    else:
        st.caption("Product image not found in Dataset/Catalog.")   


st.set_page_config(
    page_title="Virtual Fitting Room",
    page_icon="🪞",
    layout="wide",
    initial_sidebar_state="expanded",
)

catalog = load_catalog()
if not catalog:
    st.error("Unable to load the catalog. Ensure Dataset/Catalog/catalog_metadata.json exists.")
    st.stop()

catalog_by_id = {str(item.get("product_id")): item for item in catalog}
st.session_state.setdefault("selected_product_id", "")
st.session_state.setdefault("confirmed_product_id", "")
st.session_state.setdefault("catalog_page", 0)

st.title("🪞 Virtual Fitting Room")
st.caption("Take or upload a photo, then choose an item from the clothing catalog.")

with st.sidebar:
    st.header("Filter catalog")
    categories = sorted(
        {str(item.get("target_category", "Other")) for item in catalog}
    )
    selected_category = st.selectbox("Category", ["All", *categories])
    category_items = catalog if selected_category == "All" else [
        item for item in catalog if item.get("target_category") == selected_category
    ]

    clothing_types = sorted(
        {str(item.get("clothing_type", "Other")) for item in category_items}
    )
    selected_type = st.selectbox("Clothing type", ["All", *clothing_types])

    colors = sorted(
        {str(item.get("color", "Other")) for item in category_items}
    )
    selected_color = st.selectbox("Color", ["All colors", *colors])
    search_text = st.text_input("Search by product name or ID")

    st.divider()
    st.subheader("Selected item")
    selected_item = catalog_by_id.get(st.session_state.selected_product_id)
    if selected_item:
        show_garment_image(selected_item)
        st.write(display_name(selected_item))
        st.caption(f"Product ID: {selected_item.get('product_id', '—')}")
        if st.button("Clear selection", use_container_width=True):
            st.session_state.selected_product_id = ""
            st.session_state.confirmed_product_id = ""
            st.rerun()
    else:
        st.caption("Choose an item from the catalog to preview it here.")

left, right = st.columns([1, 1.25], gap="large")
with left:
    st.subheader("Your photo")
    image_source = st.radio(
        "Photo source",
        ["Take a photo", "Upload an image"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if image_source == "Take a photo":
        person_image = st.camera_input("Take a photo")
    else:
        person_image = st.file_uploader(
            "Choose a JPG or PNG image",
            type=["jpg", "jpeg", "png"],
        )

    if person_image:
        st.image(person_image, caption="Photo to use", use_container_width=True)
    else:
        st.info("Take or upload a photo to preview it here.")

with right:
    st.subheader("Selection preview")
    if selected_item:
        preview_columns = st.columns(2)
        with preview_columns[0]:
            if person_image:
                st.image(person_image, caption="Your photo", use_container_width=True)
            else:
                st.info("No photo selected.")
        with preview_columns[1]:
            show_garment_image(selected_item)
            st.caption(display_name(selected_item))

        if st.button("Confirm selection", type="primary", use_container_width=True):
            st.session_state.confirmed_product_id = str(selected_item.get("product_id", ""))
        if st.session_state.confirmed_product_id == str(selected_item.get("product_id", "")):
            st.success(f"Saved selection for product {selected_item.get('product_id')}.")
        st.caption(
            "This is a preview of your photo and selected item. Generating a try-on image requires connecting a Virtual Try-On model."
        )
    else:
        st.info("Choose an item from the catalog to see it next to your photo.")

st.divider()
st.subheader("Clothing catalog")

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
                    "Selected ✓" if is_selected else "Select item",
                    key=f"select-{product_id}",
                    type="primary" if is_selected else "secondary",
                    use_container_width=True,
                ):
                    st.session_state.selected_product_id = product_id
                    st.session_state.confirmed_product_id = ""
                    st.rerun()
