"""Catalog repository unifying curated HD Studio garments and Fashion Catalog metadata."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

_BAD_SUBCATEGORIES = {"innerwear", "loungewear and nightwear", "saree"}
_BAD_ARTICLE_TYPES = {
    "bra",
    "briefs",
    "boxers",
    "innerwear vests",
    "camisoles",
    "night suits",
    "bath robe",
    "lounge pants",
    "shorts",
    "leggings",
    "tights",
    "sarees",
    "dupatta",
    "swimwear",
    "trunk",
    "trunks",
    "babydolls",
    "shapewear",
    "lingerie",
    "stockings",
    "robe",
    "nightdress",
    "lounge shorts",
    "capris",
}
_BAD_NAME_RE = re.compile(
    r"\b(bra|bras|brief|briefs|boxer|boxers|trunk|trunks|panties|panty|lingerie|underwear|innerwear|"
    r"bikini|swimwear|swimsuit|swim|thong|camisole|cami|babydoll|nightdress|nighty|nightie|nightwear|"
    r"shapewear|corset|bustier|bralette|chemise|slip|slips|loungewear|sleepwear|sando|halter|"
    r"strapless|tube|spaghetti|mini\s*skirt|crop\s*top|backless|off\s*shoulder|bodysuit|leotard|"
    r"stockings|tights|leggings|socks|thermal|undershirt|underpant|jockstrap|robe|pyjama|pajama|"
    r"shorts|vest|saree|dupatta|capri|capris)\b",
    re.IGNORECASE,
)


def is_appropriate_garment(item: dict[str, Any]) -> bool:
    """Enforce modesty & appropriateness filter excluding innerwear, swimwear, and revealing items."""
    sub = str(item.get("sub_category", "")).strip().lower()
    art = str(item.get("article_type", "")).strip().lower()
    name = str(item.get("product_name", ""))
    if sub in _BAD_SUBCATEGORIES or art in _BAD_ARTICLE_TYPES:
        return False
    if _BAD_NAME_RE.search(name):
        return False
    return True


class CatalogRepository:
    """Read-only catalog access with modesty filtering, path safety, and fast category queries."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.hd_catalog_file = (
            self.project_root / "Dataset" / "Catalog" / "HD_Studio" / "hd_studio_catalog.json"
        )
        self.base_catalog_file = self.project_root / "Dataset" / "Catalog" / "catalog_metadata.json"
        self._items: list[dict[str, Any]] = []
        self._by_id: dict[str, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        items: list[dict[str, Any]] = []
        hd_items: list[dict[str, Any]] = []
        for path in (self.hd_catalog_file,):
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    hd_items.extend(data)
            except (OSError, json.JSONDecodeError):
                continue

        items.extend(hd_items)
        try:
            base_data = json.loads(self.base_catalog_file.read_text(encoding="utf-8"))
            if isinstance(base_data, list):
                items.extend(base_data)
        except (OSError, json.JSONDecodeError):
            pass

        # Deduplicate while keeping verified HD pieces first & filtering out innerwear/inappropriate items
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for item in items:
            pid = str(item.get("product_id", ""))
            if not pid or pid in seen:
                continue
            if not is_appropriate_garment(item):
                continue
            if self.resolve_image_path(item) is None:
                continue
            seen.add(pid)
            unique.append(item)

        self._items = unique
        self._by_id = {str(it["product_id"]): it for it in unique}

    @property
    def items(self) -> list[dict[str, Any]]:
        return self._items

    def get_by_id(self, product_id: str) -> dict[str, Any] | None:
        return self._by_id.get(str(product_id))

    @staticmethod
    def display_name(item: dict[str, Any]) -> str:
        return str(item.get("product_name") or item.get("product_id") or "Garment")

    def resolve_image_path(self, item: dict[str, Any]) -> Path | None:
        rel = item.get("image_path")
        if not rel:
            return None
        candidate = (self.project_root / str(rel)).resolve()
        try:
            candidate.relative_to(self.project_root)
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    def list_departments(self) -> list[str]:
        preferred = ["Men", "Women", "Boys", "Girls"]
        present = {str(item.get("target_category", "Other")) for item in self._items}
        ordered = [d for d in preferred if d in present]
        for extra in sorted(present):
            if extra not in ordered:
                ordered.append(extra)
        return ordered

    def list_types(self, department: str) -> list[str]:
        subset = (
            self._items
            if department == "All"
            else [i for i in self._items if i.get("target_category") == department]
        )
        return sorted({str(i.get("clothing_type", "Other")) for i in subset})

    def list_colors(self, department: str, clothing_type: str = "All") -> list[str]:
        subset = self._items
        if department != "All":
            subset = [i for i in subset if i.get("target_category") == department]
        if clothing_type != "All":
            subset = [i for i in subset if i.get("clothing_type") == clothing_type]
        return sorted({str(i.get("color", "Other")) for i in subset if i.get("color")})

    def filter_items(
        self,
        *,
        department: str = "All",
        clothing_type: str = "All",
        color: str = "All colors",
        query: str = "",
        hd_only: bool = False,
    ) -> list[dict[str, Any]]:
        q = query.strip().casefold()
        out: list[dict[str, Any]] = []
        for item in self._items:
            if department != "All" and item.get("target_category") != department:
                continue
            if clothing_type != "All" and item.get("clothing_type") != clothing_type:
                continue
            if color != "All colors" and item.get("color") != color:
                continue
            if hd_only and not bool(item.get("is_hd", False)):
                continue
            if q:
                hay = (
                    f"{self.display_name(item)} {item.get('product_id', '')} "
                    f"{item.get('target_category', '')} {item.get('clothing_type', '')} "
                    f"{item.get('color', '')}"
                ).casefold()
                if q not in hay:
                    continue
            out.append(item)
        return out

    @staticmethod
    def encode_thumbnail_data_uri(path: Path | None) -> str | None:
        if path is None or not path.is_file():
            return None
        try:
            raw = path.read_bytes()
        except OSError:
            return None
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
