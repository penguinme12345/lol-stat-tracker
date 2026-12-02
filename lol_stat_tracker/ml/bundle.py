"""Shared models trained on a PC and shipped with the code.

`export` writes the active shared models (win chance, role models, rank benchmarks) from a local database to a folder
as the registry's own compressed blobs plus a manifest. The server calls `import_bundle` at startup, which copies any
new or changed blob into its `ml_models` table. Nothing is unpickled at import: a model is loaded the first time a
page needs it, which keeps the server's memory small.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from sqlalchemy import update
from sqlalchemy.orm import Session

from lol_stat_tracker.ml import population, registry, winprob
from lol_stat_tracker.web.models import MLModel

logger = logging.getLogger(__name__)

BUNDLE_DIR = Path(__file__).resolve().parent.parent / "web" / "published_models"
MANIFEST = "manifest.json"

# (registry name, feature version) of every shared model the site uses.
SHARED_MODELS = [
    (winprob.MODEL_NAME, winprob.STATE_VERSION),
    (population.MODEL_NAME, population.POPULATION_VERSION),
    (population.BENCHMARK_NAME, population.POPULATION_VERSION),
]


def export(session: Session, out_dir: Path | None = None) -> list[dict[str, Any]]:
    """Write the active shared models to `out_dir`. Returns the manifest entries written."""
    out_dir = out_dir or BUNDLE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, version in SHARED_MODELS:
        row = registry.active_row(session, name, version)
        if row is None:
            continue
        filename = f"{name}.bin"
        (out_dir / filename).write_bytes(row.blob)
        entries.append(
            {
                "name": name,
                "feature_version": row.feature_version,
                "n_games": row.n_games,
                "trained_at": row.trained_at.isoformat() if row.trained_at else None,
                "file": filename,
                "sha256": hashlib.sha256(row.blob).hexdigest(),
                "metrics": row.metrics,
            }
        )
    (out_dir / MANIFEST).write_text(json.dumps({"models": entries}, indent=1, default=str) + "\n")
    return entries


def import_bundle(session: Session, bundle_dir: Path | None = None, keep_server_trained: bool = False) -> list[str]:
    """Make each bundled model the active one unless it already is. Returns the names imported.

    With keep_server_trained, a model the server trained itself (no bundle checksum) stays active; the bundle only
    fills in models the server doesn't have yet.
    """
    bundle_dir = bundle_dir or BUNDLE_DIR
    manifest_path = bundle_dir / MANIFEST
    if not manifest_path.exists():
        return []
    imported = []
    for entry in json.loads(manifest_path.read_text()).get("models", []):
        blob = (bundle_dir / entry["file"]).read_bytes()
        sha = hashlib.sha256(blob).hexdigest()
        if sha != entry["sha256"]:
            logger.error("Bundled model %s doesn't match its manifest; skipped", entry["name"])
            continue
        current = registry.active_row(session, entry["name"], entry["feature_version"])
        if current is not None:
            current_sha = (current.metrics or {}).get("bundle_sha256")
            if current_sha == sha or (keep_server_trained and current_sha is None):
                continue
        session.execute(update(MLModel).where(MLModel.name == entry["name"]).values(active=False))
        session.add(
            MLModel(
                name=entry["name"],
                feature_version=entry["feature_version"],
                n_games=entry["n_games"],
                metrics={**(entry.get("metrics") or {}), "bundle_sha256": sha},
                blob=blob,
                active=True,
            )
        )
        session.flush()
        imported.append(entry["name"])
    if imported:
        logger.info("Imported bundled models: %s", ", ".join(imported))
    return imported
