import pytest


@pytest.fixture(autouse=True)
def _private_cache(tmp_path_factory, monkeypatch):
    """Every test gets its own empty result cache, never the user's."""
    monkeypatch.setenv("MODELSENTRY_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))
