import json
from collections.abc import Iterable, Mapping

# Model -> (USD per million input tokens, USD per million output tokens).
# Sources, checked 2026-11-28:
#   OpenAI:    https://developers.openai.com/api/docs/pricing (standard tier)
#   Anthropic: https://platform.claude.com/docs/en/about-claude/pricing (base input/output)
# Embedding models have no output price, so their output side is 0.0.
BUILTIN_PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
    "claude-opus-4-8": (5.00, 25.00),
}


class PriceTable:
    def __init__(self, prices: Mapping[str, tuple[float, float]]):
        self._prices = dict(prices)

    def cost(self, model: str, input_tokens: int, output_tokens: int = 0) -> float | None:
        """USD cost, or None when the model has no known price."""
        price = self._prices.get(model)
        if price is None:
            return None
        per_input, per_output = price
        return (input_tokens * per_input + output_tokens * per_output) / 1_000_000

    def total(self, usages: Iterable) -> float | None:
        """Summed cost of objects with .model/.input_tokens/.output_tokens;
        None if any of them is unpriced."""
        total = 0.0
        for usage in usages:
            cost = self.cost(usage.model, usage.input_tokens, usage.output_tokens)
            if cost is None:
                return None
            total += cost
        return total


def load_price_table(overrides_json: str = "", free_models: Iterable[str] = ()) -> PriceTable:
    prices = dict(BUILTIN_PRICES)
    for model in free_models:
        prices[model] = (0.0, 0.0)
    if overrides_json.strip():
        try:
            overrides = json.loads(overrides_json)
            prices.update(
                {model: (float(p[0]), float(p[1])) for model, p in overrides.items()}
            )
        except json.JSONDecodeError as exc:
            raise ValueError(f"KILNWORKS_MODEL_PRICES is not valid JSON: {exc}") from exc
        except (AttributeError, TypeError, IndexError, ValueError) as exc:
            raise ValueError(
                "KILNWORKS_MODEL_PRICES is not valid JSON: expected "
                f'{{"model": [input_usd_per_million, output_usd_per_million]}} ({exc})'
            ) from exc
    return PriceTable(prices)
