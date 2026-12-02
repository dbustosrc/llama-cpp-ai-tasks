"""Use Home Assistant's maintained fixtures, without a production connection."""

import sys

import pytest

pytest_plugins = ["pytest_homeassistant.plugins"] if sys.platform != "win32" else []


@pytest.fixture(autouse=True)
def custom_integrations(request):
    """Allow loading this integration from the checkout."""
    if sys.platform != "win32":
        request.getfixturevalue("enable_custom_integrations")
    yield
