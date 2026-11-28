from collections.abc import Sequence
from uuid import UUID, uuid4

from kilnworks.core.errors import UnknownDataset
from kilnworks.core.strategies import (
    DATASET_NAME_RE,
    DEFAULT_DATASET,
    DEFAULT_DATASET_ID,
    Dataset,
    SourceItem,
)


class InMemoryDatasets:
    """DatasetStore over dicts, pre-seeded with the `default` dataset."""

    def __init__(self) -> None:
        default = Dataset(id=DEFAULT_DATASET_ID, name=DEFAULT_DATASET)
        self._by_name: dict[str, Dataset] = {DEFAULT_DATASET: default}
        self._items: dict[UUID, list[SourceItem]] = {DEFAULT_DATASET_ID: []}
        self.missing: dict[UUID, int] = {}

    def create(self, name: str) -> Dataset:
        if not DATASET_NAME_RE.match(name):
            raise ValueError(f"invalid dataset name {name!r}")
        if name in self._by_name:
            raise ValueError(f"dataset {name!r} already exists")
        dataset = Dataset(id=uuid4(), name=name)
        self._by_name[name] = dataset
        self._items[dataset.id] = []
        return dataset

    def get(self, name: str) -> Dataset:
        try:
            return self._by_name[name]
        except KeyError:
            raise UnknownDataset(f"unknown dataset {name!r}") from None

    def list(self) -> list[Dataset]:
        return list(self._by_name.values())

    def set_strategies(self, dataset_id: UUID, active: str, maintained: Sequence[str]) -> None:
        for dataset in self._by_name.values():
            if dataset.id == dataset_id:
                dataset.active_strategy = active
                dataset.maintained_strategies = list(maintained)
                return

    def items(self, dataset_id: UUID) -> list[SourceItem]:
        return sorted(self._items.get(dataset_id, []), key=lambda item: item.title)

    def missing_content(self, dataset_id: UUID) -> int:
        return self.missing.get(dataset_id, 0)

    def acl_signatures(self, dataset_id: UUID) -> set[tuple[str, ...]]:
        return {tuple(sorted(item.acl_tags)) for item in self._items.get(dataset_id, [])}

    def add_item(self, dataset_name: str, item: SourceItem) -> None:
        self._items[self.get(dataset_name).id].append(item)
