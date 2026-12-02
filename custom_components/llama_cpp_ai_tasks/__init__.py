"""llama.cpp models as Home Assistant data and evaluation tasks."""

from dataclasses import dataclass

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_API_KEY, Platform
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .client import APIError, AuthenticationError, Client, Model
from .const import CONF_BASE_URL


@dataclass
class RuntimeData:
    """Connection and discovered metadata, without another model process."""

    client: Client
    models: list[Model]


type TaskConfigEntry = ConfigEntry[RuntimeData]


async def async_setup_entry(hass: HomeAssistant, entry: TaskConfigEntry) -> bool:
    """Connect and register AI Task entities."""
    client = Client(
        async_get_clientsession(hass),
        entry.data[CONF_BASE_URL],
        entry.data.get(CONF_API_KEY, ""),
    )
    try:
        models = await client.models()
    except AuthenticationError as err:
        raise ConfigEntryAuthFailed(str(err)) from err
    except APIError as err:
        raise ConfigEntryNotReady(str(err)) from err
    entry.runtime_data = RuntimeData(client, models)
    await hass.config_entries.async_forward_entry_setups(entry, [Platform.AI_TASK])
    entry.async_on_unload(entry.add_update_listener(_async_reload))
    return True


async def _async_reload(hass: HomeAssistant, entry: TaskConfigEntry) -> None:
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(hass: HomeAssistant, entry: TaskConfigEntry) -> bool:
    """Unload without changing the inference server."""
    return await hass.config_entries.async_unload_platforms(entry, [Platform.AI_TASK])
