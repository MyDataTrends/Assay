"""Tests for orchestration.confound_tags (P2-3, ADR-006/ADR-007)."""
import pandas as pd
import pytest

from orchestration.confound_tags import (
    ConfoundTagStore,
    auto_tags_from_result,
    parse_manual_confound,
)


@pytest.fixture
def store(tmp_path):
    return ConfoundTagStore(db_path=tmp_path / "learning.db")


def test_add_and_get_roundtrip(store):
    tag_id = store.add_tag("proj-1", "Sales data excludes returns",
                           domain="sales.csv", artifact_id="a1", severity="high")
    assert tag_id > 0
    tags = store.get_tags("proj-1")
    assert len(tags) == 1
    assert tags[0]["description"] == "Sales data excludes returns"
    assert tags[0]["severity"] == "high"
    assert tags[0]["artifact_id"] == "a1"


def test_domain_filter_includes_untagged(store):
    store.add_tag("proj-1", "specific to sales", domain="sales.csv")
    store.add_tag("proj-1", "project-wide concern", domain=None)
    store.add_tag("proj-1", "different dataset", domain="hr.csv")

    tags = store.get_tags("proj-1", domain="sales.csv")
    descriptions = {t["description"] for t in tags}
    assert descriptions == {"specific to sales", "project-wide concern"}


def test_projects_are_isolated(store):
    store.add_tag("proj-1", "one")
    assert store.get_tags("proj-2") == []


def test_invalid_severity_normalized(store):
    store.add_tag("proj-1", "x", severity="catastrophic")
    assert store.get_tags("proj-1")[0]["severity"] == "medium"


def test_parse_manual_confound():
    assert parse_manual_confound(
        "Note that this finding may be confounded by seasonal effects"
    ) == "this finding may be confounded by seasonal effects"
    assert parse_manual_confound("could be confounded by survivorship bias")
    assert parse_manual_confound("filter rows where sales > 100") is None
    assert parse_manual_confound("what patterns do you notice?") is None


def test_auto_tags_name_specific_missing_columns():
    df = pd.DataFrame({
        "clean": [1.0] * 10,
        "holey": [None] * 6 + [1.0] * 4,
    })
    tags = auto_tags_from_result({}, df)
    assert len(tags) == 1
    assert "holey" in tags[0]["description"]
    assert "60%" in tags[0]["description"]
    assert tags[0]["severity"] == "high"


def test_auto_tags_from_modeling_failure():
    result = {"modeling_failed": True,
              "failure_reason": "Model did not meet quality thresholds (r2=0.10)"}
    tags = auto_tags_from_result(result)
    assert any("r2=0.10" in t["description"] for t in tags)


def test_auto_tags_empty_for_clean_run():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    assert auto_tags_from_result({"metrics": {"r2": 0.95}}, df) == []
