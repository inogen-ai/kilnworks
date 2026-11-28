from uuid import uuid4

import pytest

from kilnworks.core.errors import UnknownDataset, UnknownStrategy
from kilnworks.core.strategies import (
    DATASET_NAME_RE,
    DEFAULT_DATASET,
    DEFAULT_DATASET_ID,
    SourceItem,
    StrategyRegistry,
)
from tests.support import InMemoryDatasets


class _Stub:
    def __init__(self, name: str):
        self.name = name


def test_registry_get_unknown_names_the_known_ones():
    registry = StrategyRegistry([_Stub("vector"), _Stub("hybrid")])
    message = "unknown strategy 'graph'; available: vector, hybrid"
    with pytest.raises(UnknownStrategy, match=message):
        registry.get("graph")


def test_registry_get_returns_registered_strategy():
    vector = _Stub("vector")
    assert StrategyRegistry([vector, _Stub("hybrid")]).get("vector") is vector


def test_registry_names_keep_registration_order():
    assert StrategyRegistry([_Stub("vector"), _Stub("hybrid")]).names() == ["vector", "hybrid"]


def test_registry_rejects_duplicate_names():
    with pytest.raises(ValueError):
        StrategyRegistry([_Stub("vector"), _Stub("vector")])


def test_dataset_name_pattern():
    assert DATASET_NAME_RE.match("q3-reports")
    assert not DATASET_NAME_RE.match("../etc")
    assert not DATASET_NAME_RE.match("Has Space")


def test_in_memory_datasets_seeded_with_default():
    default = InMemoryDatasets().get(DEFAULT_DATASET)
    assert default.id == DEFAULT_DATASET_ID
    assert default.active_strategy == "vector"


def test_in_memory_datasets_unknown_raises():
    with pytest.raises(UnknownDataset, match="unknown dataset 'nope'"):
        InMemoryDatasets().get("nope")


def test_in_memory_create_rejects_bad_and_duplicate_names():
    datasets = InMemoryDatasets()
    datasets.create("q3-reports")
    with pytest.raises(ValueError):
        datasets.create("q3-reports")
    with pytest.raises(ValueError):
        datasets.create("Has Space")


def _item(tags: list[str]) -> SourceItem:
    return SourceItem(
        document_id=uuid4(), source_uri="u", title="t", text="x", acl_tags=tags
    )


def test_in_memory_acl_signatures_are_sorted_tuples():
    datasets = InMemoryDatasets()
    datasets.add_item("default", _item(["b", "a"]))
    assert datasets.acl_signatures(DEFAULT_DATASET_ID) == {("a", "b")}


def test_in_memory_items_and_missing_content():
    datasets = InMemoryDatasets()
    item = _item(["public"])
    datasets.add_item("default", item)
    datasets.missing[DEFAULT_DATASET_ID] = 2
    assert datasets.items(DEFAULT_DATASET_ID) == [item]
    assert datasets.missing_content(DEFAULT_DATASET_ID) == 2


def test_in_memory_set_strategies():
    datasets = InMemoryDatasets()
    datasets.set_strategies(DEFAULT_DATASET_ID, "hybrid", ["vector", "hybrid"])
    got = datasets.get("default")
    assert got.active_strategy == "hybrid"
    assert got.maintained_strategies == ["vector", "hybrid"]
