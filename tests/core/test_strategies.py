from contextlib import contextmanager
from uuid import uuid4

import pytest

from kilnworks.core.errors import (
    DatasetNotReady,
    StrategyNotDeployable,
    UnknownDataset,
    UnknownStrategy,
)
from kilnworks.core.strategies import (
    DATASET_NAME_RE,
    DEFAULT_DATASET,
    DEFAULT_DATASET_ID,
    Availability,
    IndexReport,
    SourceItem,
    StrategyManager,
    StrategyRegistry,
    StrategyTraits,
    TokenUsage,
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


class _Spy:
    def __init__(self, name, *, enforces_acl=True, needs_originals=False, ok=True, fail=False):
        self.name = name
        self.traits = StrategyTraits(enforces_acl=enforces_acl, needs_originals=needs_originals)
        self._ok = ok
        self._fail = fail
        self.indexed = 0
        self.dropped = 0
        self.added: list[list[SourceItem]] = []
        self.removed: list[list] = []

    def availability(self):
        return Availability(ok=self._ok, reason="" if self._ok else f"{self.name} is offline")

    def index(self, dataset, items):
        self.indexed += 1
        if self._fail:
            raise RuntimeError("boom")
        return IndexReport(documents=len(items))

    def add(self, dataset, items):
        self.added.append(list(items))
        usage = [TokenUsage(kind="embedding", model="m", input_tokens=5 * len(items))]
        return IndexReport(documents=len(items), usage=usage)

    def remove(self, dataset, document_ids):
        self.removed.append(list(document_ids))

    def drop(self, dataset):
        self.dropped += 1


def _manager(*spies):
    datasets = InMemoryDatasets()
    return StrategyManager(StrategyRegistry(spies), datasets), datasets, datasets.get("default")


def _with_item(datasets, tags=("public",), original_path=None):
    datasets.add_item(
        "default",
        SourceItem(
            document_id=uuid4(), source_uri="u", title=str(uuid4()), text="x",
            acl_tags=list(tags), original_path=original_path,
        ),
    )


def test_build_refuses_documents_without_stored_text():
    manager, datasets, ds = _manager(_Spy("new"))
    _with_item(datasets)
    datasets.missing[ds.id] = 3
    with pytest.raises(
        DatasetNotReady,
        match=r"3 document\(s\) in dataset 'default' were ingested before datasets existed",
    ):
        manager.build(ds, "new")


def test_build_refuses_empty_dataset():
    manager, _, ds = _manager(_Spy("new"))
    with pytest.raises(DatasetNotReady, match="dataset 'default' has no documents"):
        manager.build(ds, "new")


def test_activate_builds_switches_and_drops_the_old_index():
    old, new = _Spy("vector"), _Spy("new")
    manager, datasets, ds = _manager(old, new)
    _with_item(datasets)
    report = manager.activate(ds, "new")
    assert report is not None and report.documents == 1
    assert (new.indexed, old.dropped, new.dropped) == (1, 1, 0)
    got = datasets.get("default")
    assert (got.active_strategy, got.maintained_strategies) == ("new", ["new"])


def test_activate_same_strategy_is_a_no_op():
    old = _Spy("vector")
    manager, datasets, ds = _manager(old)
    _with_item(datasets)
    assert manager.activate(ds, "vector") is None
    assert (old.indexed, old.dropped) == (0, 0)


def test_activate_already_built_does_not_reindex():
    old, new = _Spy("vector"), _Spy("new")
    manager, datasets, ds = _manager(old, new)
    _with_item(datasets)
    manager.build(ds, "new")
    assert manager.activate(ds, "new", already_built=True) is None
    assert new.indexed == 1 and old.dropped == 1
    assert (new.added, new.removed) == ([], [])
    assert datasets.get("default").active_strategy == "new"


def test_failed_build_leaves_dataset_unchanged():
    old, new = _Spy("vector"), _Spy("new", fail=True)
    manager, datasets, ds = _manager(old, new)
    _with_item(datasets)
    with pytest.raises(RuntimeError, match="boom"):
        manager.activate(ds, "new")
    got = datasets.get("default")
    assert (got.active_strategy, got.maintained_strategies) == ("vector", ["vector"])
    assert (old.dropped, new.dropped) == (0, 1)


def test_non_enforcing_strategy_blocked_on_mixed_tags():
    manager, datasets, ds = _manager(_Spy("vector"), _Spy("blind", enforces_acl=False))
    _with_item(datasets, ["a"])
    _with_item(datasets, ["b"])
    with pytest.raises(StrategyNotDeployable, match="2 different sets of access tags"):
        manager.activate(ds, "blind")
    assert datasets.get("default").active_strategy == "vector"


def test_non_enforcing_strategy_allowed_on_uniform_tags():
    manager, datasets, ds = _manager(_Spy("vector"), _Spy("blind", enforces_acl=False))
    _with_item(datasets, ["a"])
    _with_item(datasets, ["a"])
    manager.activate(ds, "blind")
    assert datasets.get("default").active_strategy == "blind"


def test_needs_originals_strategy_skipped_when_a_file_is_missing(tmp_path):
    manager, datasets, ds = _manager(_Spy("vector"), _Spy("pages", needs_originals=True))
    real = tmp_path / "a.pdf"
    real.write_bytes(b"x")
    _with_item(datasets, original_path=str(real))
    assert manager.skip_reason(ds, "pages") is None
    _with_item(datasets, original_path=None)
    _with_item(datasets, original_path=str(tmp_path / "gone.pdf"))
    expected = "2 document(s) have no original file; re-ingest them"
    assert manager.skip_reason(ds, "pages") == expected
    with pytest.raises(StrategyNotDeployable, match="re-ingest them"):
        manager.activate(ds, "pages")


def test_unavailable_strategy_cannot_be_activated():
    manager, datasets, ds = _manager(_Spy("vector"), _Spy("gpu", ok=False))
    _with_item(datasets)
    with pytest.raises(StrategyNotDeployable, match="gpu is offline"):
        manager.activate(ds, "gpu")


def test_failed_drop_after_failed_build_does_not_mask_the_build_error():
    old, new = _Spy("vector"), _Spy("new", fail=True)

    def broken_drop(dataset):
        raise OSError("cleanup failed")

    new.drop = broken_drop
    manager, datasets, ds = _manager(old, new)
    _with_item(datasets)
    with pytest.raises(RuntimeError, match="boom"):
        manager.activate(ds, "new")


def test_check_raises_before_any_build():
    manager, datasets, ds = _manager(_Spy("vector"), _Spy("new"))
    with pytest.raises(DatasetNotReady, match="has no documents"):
        manager.check(ds, "new")
    _with_item(datasets)
    manager.check(ds, "new")


def _item_in(datasets, title, text="x"):
    item = SourceItem(
        document_id=uuid4(), source_uri=title, title=title, text=text, acl_tags=["public"]
    )
    datasets.add_item("default", item)
    return item


def test_activate_adds_documents_ingested_after_the_build():
    old, new = _Spy("vector"), _Spy("new")
    manager, datasets, ds = _manager(old, new)
    _item_in(datasets, "a")
    manager.build(ds, "new")
    late = _item_in(datasets, "b")
    report = manager.activate(ds, "new", already_built=True)
    assert [[i.document_id for i in batch] for batch in new.added] == [[late.document_id]]
    assert new.removed == []
    assert report is not None and report.usage == [
        TokenUsage(kind="embedding", model="m", input_tokens=5)
    ]
    assert datasets.get("default").active_strategy == "new"


def test_activate_re_adds_documents_changed_after_the_build():
    old, new = _Spy("vector"), _Spy("new")
    manager, datasets, ds = _manager(old, new)
    item = _item_in(datasets, "a", text="first version")
    _item_in(datasets, "b")
    manager.build(ds, "new")
    datasets._items[ds.id][0] = item.model_copy(update={"text": "second version"})
    manager.activate(ds, "new", already_built=True)
    assert [[i.text for i in batch] for batch in new.added] == [["second version"]]
    assert new.removed == []


def test_activate_re_adds_documents_whose_tags_changed_after_the_build():
    old, new = _Spy("vector"), _Spy("new")
    manager, datasets, ds = _manager(old, new)
    item = _item_in(datasets, "a")
    manager.build(ds, "new")
    datasets._items[ds.id][0] = item.model_copy(update={"acl_tags": ["staff"]})
    manager.activate(ds, "new", already_built=True)
    assert [[i.acl_tags for i in batch] for batch in new.added] == [[["staff"]]]


def test_activate_removes_documents_deleted_after_the_build():
    old, new = _Spy("vector"), _Spy("new")
    manager, datasets, ds = _manager(old, new)
    _item_in(datasets, "a")
    gone = _item_in(datasets, "b")
    manager.build(ds, "new")
    datasets._items[ds.id].remove(gone)
    manager.activate(ds, "new", already_built=True)
    assert new.added == []
    assert new.removed == [[gone.document_id]]


def test_activate_unchanged_dataset_reconciles_nothing():
    old, new = _Spy("vector"), _Spy("new")
    manager, datasets, ds = _manager(old, new)
    _item_in(datasets, "a")
    manager.activate(ds, "new")
    assert (new.indexed, new.added, new.removed) == (1, [], [])


def test_activate_already_built_without_a_snapshot_rebuilds_fully():
    old, new = _Spy("vector"), _Spy("new")
    manager, datasets, ds = _manager(old, new)
    _item_in(datasets, "a")
    manager.activate(ds, "new", already_built=True)
    assert new.indexed == 1
    assert datasets.get("default").active_strategy == "new"


def test_activate_reconciles_inside_the_dataset_lock():
    events: list[str] = []
    old, new = _Spy("vector"), _Spy("new")
    manager, datasets, ds = _manager(old, new)
    _item_in(datasets, "a")
    manager.build(ds, "new")
    _item_in(datasets, "b")

    @contextmanager
    def lock(dataset_id):
        events.append("lock")
        yield
        events.append("unlock")

    datasets.lock = lock
    original_add, original_drop = new.add, old.drop
    new.add = lambda d, items: events.append("add") or original_add(d, items)
    old.drop = lambda d: events.append("drop") or original_drop(d)
    manager.activate(ds, "new", already_built=True)
    assert events == ["lock", "add", "unlock", "drop"]
