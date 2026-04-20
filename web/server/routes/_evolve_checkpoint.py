"""Shared helper for turning a fhe-evolve checkpoint dir into the
visualizer payload that the frontend's D3 components consume.

Used by:
- ``replay.py`` (theater mode - reads finished run's latest checkpoint)
- ``evolve_stream.py`` (live mode - streams each new checkpoint as it lands)

Payload shape matches ``CheckpointData`` in ``web/lib/api.ts``:
    {archive, nodes, edges, [checkpoint_dir]}

``nodes`` are Program records augmented with ``id`` and ``island`` indices;
``edges`` are ``{source, target}`` rows derived from each node's ``parent_id``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_checkpoint_payload(checkpoint_dir: Path) -> dict[str, Any]:
    """Return the CheckpointData-shaped payload for one checkpoint dir.

    Returns ``{"archive": [], "nodes": [], "edges": []}`` when the
    directory is missing, malformed, or empty. Never raises.
    """
    empty = {"archive": [], "nodes": [], "edges": []}
    if not checkpoint_dir.exists() or not checkpoint_dir.is_dir():
        return empty

    meta_path = checkpoint_dir / "metadata.json"
    programs_dir = checkpoint_dir / "programs"
    if not meta_path.exists() or not programs_dir.exists():
        return empty

    try:
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return empty

    nodes: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    id_map: dict[str, dict[str, Any]] = {}
    for island_idx, id_list in enumerate(meta.get("islands", [])):
        for pid in id_list:
            key = pid
            suffix = 1
            while key in seen_ids:
                key = f"{pid}-copy{suffix}"
                suffix += 1
            seen_ids.add(key)
            prog_path = programs_dir / f"{pid}.json"
            if not prog_path.exists():
                continue
            try:
                with prog_path.open("r", encoding="utf-8") as f:
                    prog = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            prog["id"] = key
            prog["island"] = island_idx
            nodes.append(prog)
            id_map[key] = prog

    edges: list[dict[str, str]] = []
    for prog in nodes:
        parent_id = prog.get("parent_id")
        if parent_id and parent_id in id_map:
            edges.append({"source": parent_id, "target": prog["id"]})

    return {
        "archive": meta.get("archive", []),
        "nodes": nodes,
        "edges": edges,
        "checkpoint_dir": str(checkpoint_dir),
    }


def find_latest_checkpoint_dir(checkpoints_root: Path) -> Path | None:
    """Return the most recent ``checkpoint_*`` subdir of ``checkpoints_root``."""
    if not checkpoints_root.exists():
        return None
    candidates = [
        c for c in checkpoints_root.iterdir()
        if c.is_dir() and c.name.startswith("checkpoint_")
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)
