"""Tests for storage.project_store (P1-4 project persistence)."""
import pytest

from storage.project_store import Project, ProjectStore


@pytest.fixture
def store(tmp_path):
    return ProjectStore(base_dir=tmp_path / "projects")


def test_create_and_load_roundtrip(store):
    project = store.create("Q3 Churn Deep-Dive")
    assert project.project_id.startswith("q3-churn-deep-dive-")

    loaded = store.load(project.project_id)
    assert loaded.name == "Q3 Churn Deep-Dive"
    assert loaded.artifacts == []
    assert loaded.datasets == []
    assert loaded.confound_tags == []


def test_add_artifact_registers_and_persists_payload(store):
    project = store.create("proj")
    payload = {"analysis_type": "regression", "metrics": {"r2": 0.9}}

    artifact_id = store.add_artifact(
        project.project_id, "analysis_result", "First run",
        payload=payload, dataset="sales.csv",
    )

    arts = store.list_artifacts(project.project_id)
    assert len(arts) == 1
    assert arts[0]["artifact_id"] == artifact_id
    assert arts[0]["type"] == "analysis_result"
    assert arts[0]["dataset"] == "sales.csv"

    # Payload round-trips
    assert store.load_artifact(project.project_id, artifact_id) == payload

    # Dataset reference recorded on the project
    assert store.load(project.project_id).datasets == ["sales.csv"]


def test_list_artifacts_newest_first(store):
    project = store.create("proj")
    first = store.add_artifact(project.project_id, "analysis_result", "a", {"n": 1})
    second = store.add_artifact(project.project_id, "analysis_result", "b", {"n": 2})
    arts = store.list_artifacts(project.project_id)
    # Ordered by created_at descending: the later artifact comes first
    assert [a["artifact_id"] for a in arts] == [second, first]


def test_list_projects_summarizes(store):
    p1 = store.create("Alpha")
    store.create("Beta")
    store.add_artifact(p1.project_id, "analysis_result", "run", {"x": 1})

    listing = store.list_projects()
    assert len(listing) == 2
    by_name = {p["name"]: p for p in listing}
    assert by_name["Alpha"]["artifact_count"] == 1
    assert by_name["Beta"]["artifact_count"] == 0


def test_load_missing_project_raises(store):
    with pytest.raises(FileNotFoundError):
        store.load("nope-000000")


def test_project_ids_are_path_safe(store):
    project = store.create("  ../..  Weird / Name!  ")
    # Slug never escapes the projects dir
    assert ".." not in project.project_id
    assert "/" not in project.project_id and "\\" not in project.project_id
    assert store.load(project.project_id).name
