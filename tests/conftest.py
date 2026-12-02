"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def no_shipped_models(tmp_path_factory, monkeypatch):
    """Apps in tests start without the models committed in published_models, so each test controls its own."""
    from lol_stat_tracker.ml import bundle

    monkeypatch.setattr(bundle, "BUNDLE_DIR", tmp_path_factory.mktemp("no_bundle"))
