from types import SimpleNamespace

import pytest

from kilnworks.costmeter.prices import BUILTIN_PRICES, PriceTable, load_price_table


def usage(model, input_tokens, output_tokens=0):
    return SimpleNamespace(model=model, input_tokens=input_tokens, output_tokens=output_tokens)


def test_cost_is_per_million_tokens():
    assert PriceTable({"m": (2.0, 8.0)}).cost("m", 500_000, 250_000) == pytest.approx(3.0)


def test_unknown_model_is_unpriced():
    assert PriceTable({}).cost("x", 10) is None


def test_total_sums_priced_usages():
    table = PriceTable({"m": (1.0, 2.0)})
    total = table.total([usage("m", 10**6), usage("m", 0, 10**6)])
    assert total == pytest.approx(3.0)


def test_total_is_none_if_any_usage_is_unpriced():
    table = PriceTable({"m": (1.0, 2.0)})
    assert table.total([usage("m", 10), usage("other", 10)]) is None


def test_total_of_nothing_is_zero():
    assert PriceTable({}).total([]) == 0.0


def test_free_models_and_overrides():
    table = load_price_table('{"m": [1, 2]}', free_models=["llama3.2"])
    assert table.cost("llama3.2", 10**6) == 0.0 and table.cost("m", 10**6, 10**6) == 3.0


def test_overrides_win_over_free_models_and_builtins():
    name = next(iter(BUILTIN_PRICES))
    table = load_price_table(f'{{"{name}": [0, 0]}}')
    assert table.cost(name, 10**6, 10**6) == 0.0


def test_malformed_overrides_raise_value_error():
    with pytest.raises(ValueError, match="KILNWORKS_MODEL_PRICES is not valid JSON"):
        load_price_table("{nope")
