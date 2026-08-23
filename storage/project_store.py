"""Project persistence for the knowledge web (ADR-006).

A Project is the container that makes artifacts and confound tags outlive a
session. Projects live under ``local_data/projects/{project_id}/`` with a
``manifest.json`` describing the project and an ``artifacts/`` directory
holding one JSON payload per artifact.

Usage:
    from storage.project_store import ProjectStore

    store = ProjectStore()
    project = store.create("Q3 churn deep-dive")
    store.add_artifact(project.project_id, "analysis_result", "Telco churn run",
                       payload=result_dict, dataset="telco.csv")
    for art in store.list_artifacts(project.project_id):
        ...
"""
from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.logging import get_logger
from utils.security import secure_join

logger = get_logger(__name__)


def _projects_root() -> Path:
    return Path(os.getenv("LOCAL_DATA_DIR", "local_data")) / "projects"


def _slugify(name: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", name.lower()).strip()
    slug = re.sub(r"[\s_-]+", "-", slug)
    return slug[:40] or "project"


@dataclass
class Project:
    """A named container for datasets, artifacts, and confound tags."""

    project_id: str
    name: str
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    datasets: List[str] = field(default_factory=list)
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    confound_tags: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Project":
        return cls(
            project_id=data["project_id"],
            name=data.get("name", data["project_id"]),
            created_at=data.get("created_at", ""),
            datasets=list(data.get("datasets", [])),
            artifacts=list(data.get("artifacts", [])),
            confound_tags=list(data.get("confound_tags", [])),
        )


class ProjectStore:
    """CRUD for projects and their artifacts on the local filesystem."""

    def __init__(self, base_dir: Optional[Path] = None):
        self.base_dir = Path(base_dir) if base_dir else _projects_root()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    # ----- paths -----
    def _project_dir(self, project_id: str) -> Path:
        return secure_join(self.base_dir, project_id)

    def _manifest_path(self, project_id: str) -> Path:
        return secure_join(self._project_dir(project_id), "manifest.json")

    # ----- lifecycle -----
    def create(self, name: str) -> Project:
        """Create and persist a new project."""
        project_id = f"{_slugify(name)}-{uuid.uuid4().hex[:6]}"
        project = Project(project_id=project_id, name=name)
        (self._project_dir(project_id) / "artifacts").mkdir(parents=True, exist_ok=True)
        self.save(project)
        logger.info(f"Created project {project_id}")
        return project

    def load(self, project_id: str) -> Project:
        """Load a project manifest. Raises FileNotFoundError if absent."""
        path = self._manifest_path(project_id)
        with open(path, "r", encoding="utf-8") as f:
            return Project.from_dict(json.load(f))

    def save(self, project: Project) -> None:
        """Persist the project manifest."""
        path = self._manifest_path(project.project_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(project.to_dict(), f, indent=2, default=str)

    def list_projects(self) -> List[Dict[str, Any]]:
        """List all projects (id, name, created_at, artifact count), newest first."""
        projects = []
        for manifest in sorted(self.base_dir.glob("*/manifest.json")):
            try:
                with open(manifest, "r", encoding="utf-8") as f:
                    data = json.load(f)
                projects.append({
                    "project_id": data["project_id"],
                    "name": data.get("name", data["project_id"]),
                    "created_at": data.get("created_at", ""),
                    "artifact_count": len(data.get("artifacts", [])),
                })
            except Exception as e:
                logger.warning(f"Skipping unreadable manifest {manifest}: {e}")
        projects.sort(key=lambda p: p["created_at"], reverse=True)
        return projects

    # ----- artifacts -----
    def add_artifact(
        self,
        project_id: str,
        artifact_type: str,
        name: str,
        payload: Dict[str, Any],
        dataset: Optional[str] = None,
    ) -> str:
        """Store an artifact payload and register it in the manifest.

        Returns the artifact_id.
        """
        project = self.load(project_id)
        artifact_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        artifact_dir = secure_join(self._project_dir(project_id), "artifacts")
        artifact_dir.mkdir(parents=True, exist_ok=True)
        payload_path = secure_join(artifact_dir, f"{artifact_id}.json")
        with open(payload_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)

        entry = {
            "artifact_id": artifact_id,
            "type": artifact_type,
            "name": name,
            "dataset": dataset,
            "created_at": datetime.now().isoformat(),
            "path": str(payload_path),
        }
        project.artifacts.append(entry)
        if dataset and dataset not in project.datasets:
            project.datasets.append(dataset)
        self.save(project)
        logger.info(f"Added artifact {artifact_id} to project {project_id}")
        return artifact_id

    def list_artifacts(self, project_id: str) -> List[Dict[str, Any]]:
        """List artifact manifest entries, newest first."""
        project = self.load(project_id)
        return sorted(project.artifacts, key=lambda a: a.get("created_at", ""), reverse=True)

    def load_artifact(self, project_id: str, artifact_id: str) -> Dict[str, Any]:
        """Load a stored artifact payload by id."""
        artifact_dir = secure_join(self._project_dir(project_id), "artifacts")
        path = secure_join(artifact_dir, f"{artifact_id}.json")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


_store: Optional[ProjectStore] = None


def get_project_store() -> ProjectStore:
    """Get the global project store instance."""
    global _store
    if _store is None:
        _store = ProjectStore()
    return _store
