"""Catalog repository unifying crisp HD Studio pieces and the Fashion Catalog metadata."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any


class CatalogRepository:
    """Read-only catalog access with path-traversal protection and fast filtering."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.hd_catalog_file = self.project_root / "Dataset" / "Catalog" / "HD_Studio" / "hd_studio_catalog.json"
        self.base_catalog_file = self.project_root / "Dataset" / "Catalog" / "catalog_metadata.json"
        self._items: list[dict[str, Any]] = []
        self._by_id: dict[str, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        items: list[dict[str, Any]] = []
        for path in (self.hd_catalog_file, self.base_catalog_file):
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    items.extend(data)
            except (OSError, json.JSONDecodeError):
                continue

        # Deduplicate while preserving HD Studio items first
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for item in items:
            pid = str(item.get("product_id", ""))
            if not pid or pid in seen:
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
        raw = {str(item.get("target_category", "Other")) for item in self._items}
        # Surface "HD Studio" first whenever available
        ordered = []
        if "HD Studio" in raw:
            ordered.append("HD Studio")
            raw.remove("HD Studio")
        ordered.extend(sorted(raw))
        return ordered

    def list_types(self, department: str) -> list[str]:
        subset = self._items if department == "All" else [i for i in self._items if i.get("target_category") == department]
        return sorted({str(i.get("clothing_type", "Other")) for i in subset})

    def list_colors(self, department: str) -> list[str]:
        subset = self._items if department == "All" else [i for i in self._items if i.get("target_category") == department]
        return sorted({str(i.get("color", "Other")) for i in subset})

    def filter_items(
        self,
        *,
        department: str = "All",
        clothing_type: str = "All",
        color: str = "All colors",
        query: str = "",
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
            if q:
                hay = f"{self.display_name(item)} {item.get('product_id', '')} {item.get('color', '')}".casefold()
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
