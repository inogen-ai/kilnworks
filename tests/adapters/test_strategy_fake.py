from uuid import uuid4

from kilnworks.adapters.strategies.fake import FakeBlankStrategy, FakeEchoStrategy
from kilnworks.core.strategies import Dataset, SourceItem
from tests.support import InMemoryDatasets


def _item(title, text):
    return SourceItem(
        document_id=uuid4(), source_uri=f"file:///{title}.md", title=title, text=text,
        acl_tags=["public"],
    )


def test_echo_returns_best_matching_document_text():
    datasets = InMemoryDatasets()
    datasets.add_item("default", _item("kilns", "Stoneware fires at cone 10."))
    datasets.add_item("default", _item("glazes", "Celadon glaze is green."))
    dataset = datasets.get("default")
    answer = FakeEchoStrategy(datasets).answer(dataset, "what color is celadon glaze?", ["public"])
    assert answer.text == "Celadon glaze is green."
    assert [e.title for e in answer.evidence] == ["glazes"]


def test_echo_on_empty_dataset_returns_empty_text():
    datasets = InMemoryDatasets()
    answer = FakeEchoStrategy(datasets).answer(datasets.get("default"), "anything", ["public"])
    assert answer.text == ""
    assert answer.evidence == []


def test_echo_index_operations_are_noops():
    datasets = InMemoryDatasets()
    strategy = FakeEchoStrategy(datasets)
    dataset = datasets.get("default")
    assert strategy.index(dataset, []).documents == 0
    assert strategy.add(dataset, []).chunks == 0
    strategy.remove(dataset, [])
    strategy.drop(dataset)
    assert strategy.name == "fake-echo"
    assert strategy.traits.enforces_acl is False


def test_blank_always_says_i_dont_know():
    dataset = Dataset(id=uuid4(), name="x")
    answer = FakeBlankStrategy().answer(dataset, "q", ["public"])
    assert answer.text == "I don't know."
    assert answer.evidence == []
    assert FakeBlankStrategy().traits.enforces_acl is True
