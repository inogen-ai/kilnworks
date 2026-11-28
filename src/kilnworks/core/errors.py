class ProviderError(Exception):
    """A provider call failed for good. Message always names the provider."""

    def __init__(self, provider: str, message: str):
        self.provider = provider
        super().__init__(f"{provider}: {message}")


class TransientProviderError(ProviderError):
    """A provider failure worth retrying (rate limit, timeout, 5xx)."""


class UnknownDataset(ValueError):
    """No dataset with the requested name exists."""


class UnknownStrategy(ValueError):
    """No RAG strategy with the requested name is registered."""


class StrategyNotDeployable(ValueError):
    """The strategy cannot serve the dataset as it stands."""


class DatasetNotReady(ValueError):
    """The dataset is missing something (e.g. stored content) its strategy needs."""
