"""Tests for raven.client.api.initialize — the device validation runs once, whichever initialization came first.

`raven.client.util.initialize_api` keeps only the settings it is given first and validates no devices, so a
process that ran it first and `api.initialize` later must still get its devices validated. Nothing here talks
to Raven-server.
"""

import concurrent.futures
from unittest.mock import patch

import pytest

from unpythonic.env import env as envcls

from raven.client import api
from raven.client import config as client_config
from raven.client import util


@pytest.fixture
def fresh_client(monkeypatch):
    """A client not yet initialized, its configuration a throwaway, and `deviceinfo.validate` recording its calls.

    Yields the list of the dicts `validate` was called with.
    """
    monkeypatch.setattr(util, "api_initialized", False)
    monkeypatch.setattr(util, "api_config", envcls(raven_default_headers={}))
    monkeypatch.setattr(api, "_devices_validated", False)
    calls = []
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    with patch.object(api.deviceinfo, "validate", side_effect=calls.append):
        yield calls, executor
    executor.shutdown(wait=False)


def _settings(executor, url="http://127.0.0.1:1"):
    return dict(raven_server_url=url, raven_api_key_file=None, maybe_network_retry=None, executor=executor)


class TestDeviceValidation:
    def test_light_initialization_validates_nothing(self, fresh_client):
        calls, executor = fresh_client
        util.initialize_api(**_settings(executor))
        assert calls == []

    def test_api_initialize_after_light_initialization_still_validates(self, fresh_client):
        calls, executor = fresh_client
        util.initialize_api(**_settings(executor, url="http://127.0.0.1:1"))
        api.initialize(**_settings(executor, url="http://127.0.0.1:2"))
        assert util.api_config.raven_server_url == "http://127.0.0.1:1", \
            "the second initialization took its settings, so this fixture cannot show validation outliving the first-wins rule"
        assert calls == [client_config.devices]

    def test_api_initialize_validates_once(self, fresh_client):
        calls, executor = fresh_client
        api.initialize(**_settings(executor))
        api.initialize(**_settings(executor))
        assert calls == [client_config.devices]

    def test_failed_validation_is_tried_again(self, fresh_client):
        calls, executor = fresh_client
        with patch.object(api.deviceinfo, "validate", side_effect=RuntimeError("two GPU backends")):
            with pytest.raises(RuntimeError):
                api.initialize(**_settings(executor))
        api.initialize(**_settings(executor))
        assert calls == [client_config.devices]
