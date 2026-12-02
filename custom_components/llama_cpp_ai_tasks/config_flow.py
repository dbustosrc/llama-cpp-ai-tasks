"""Configure an existing inference server and select an advertised model."""

import probatio
from homeassistant import config_entries
from homeassistant.const import CONF_API_KEY, CONF_MODEL
from homeassistant.core import callback
from homeassistant.helpers import selector
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .client import APIError, AuthenticationError, Client, normalize_url
from .const import (
    CONF_BASE_URL,
    CONF_ENABLE_THINKING,
    CONF_MAX_TOKENS,
    CONF_SUPPORTS_IMAGES,
    CONF_TEMPERATURE,
    CONF_TIMEOUT,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT,
    DOMAIN,
)


def model_selector(models):
    """Offer only models actually advertised by the endpoint."""
    return selector.SelectSelector(
        selector.SelectSelectorConfig(
            options=[model.id for model in models], mode=selector.SelectSelectorMode.DROPDOWN
        )
    )


class LlamaConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):
    """Connect first, then select a model."""

    VERSION = 1

    @staticmethod
    @callback
    def async_get_options_flow(config_entry):
        return LlamaOptionsFlow()

    async def async_step_user(self, user_input=None):
        errors = {}
        if user_input is not None:
            try:
                self._connection = {
                    CONF_BASE_URL: normalize_url(user_input[CONF_BASE_URL]),
                    CONF_API_KEY: user_input.get(CONF_API_KEY, ""),
                }
                client = Client(async_get_clientsession(self.hass), **self._connection)
                self._models = await client.models()
            except ValueError:
                errors[CONF_BASE_URL] = "invalid_url"
            except AuthenticationError:
                errors["base"] = "invalid_auth"
            except APIError:
                errors["base"] = "cannot_connect"
            else:
                return await self.async_step_model()
        return self.async_show_form(
            step_id="user",
            errors=errors,
            data_schema=probatio.Schema(
                {
                    probatio.Required(
                        CONF_BASE_URL, default=(user_input or {}).get(CONF_BASE_URL, "")
                    ): selector.TextSelector(
                        selector.TextSelectorConfig(type=selector.TextSelectorType.URL)
                    ),
                    probatio.Optional(CONF_API_KEY): selector.TextSelector(
                        selector.TextSelectorConfig(type=selector.TextSelectorType.PASSWORD)
                    ),
                }
            ),
        )

    async def async_step_model(self, user_input=None):
        errors = {}
        if user_input is not None:
            if user_input[CONF_MODEL] not in {model.id for model in self._models}:
                errors[CONF_MODEL] = "model_unavailable"
            else:
                data = {**self._connection, CONF_MODEL: user_input[CONF_MODEL]}
                self._async_abort_entries_match(
                    {CONF_BASE_URL: data[CONF_BASE_URL], CONF_MODEL: data[CONF_MODEL]}
                )
                return self.async_create_entry(title=data[CONF_MODEL], data=data)
        return self.async_show_form(
            step_id="model",
            errors=errors,
            data_schema=probatio.Schema(
                {
                    probatio.Required(CONF_MODEL, default=self._models[0].id): model_selector(
                        self._models
                    )
                }
            ),
        )


class LlamaOptionsFlow(config_entries.OptionsFlow):
    """Change the connection, model and per-request generation limits."""

    async def async_step_init(self, user_input=None):
        errors = {}
        models = None
        current = {**self.config_entry.data, **self.config_entry.options}
        if user_input is not None:
            try:
                connection = {
                    CONF_BASE_URL: normalize_url(user_input[CONF_BASE_URL]),
                    CONF_API_KEY: user_input.get(CONF_API_KEY, ""),
                }
                client = Client(async_get_clientsession(self.hass), **connection)
                models = await client.models(timeout=user_input[CONF_TIMEOUT])
                if user_input[CONF_MODEL] not in {model.id for model in models}:
                    errors[CONF_MODEL] = "model_unavailable"
                else:
                    self.hass.config_entries.async_update_entry(
                        self.config_entry,
                        data={**connection, CONF_MODEL: user_input[CONF_MODEL]},
                        title=user_input[CONF_MODEL],
                    )
                    return self.async_create_entry(
                        title="",
                        data={
                            key: value
                            for key, value in user_input.items()
                            if key not in {CONF_BASE_URL, CONF_API_KEY}
                        },
                    )
            except ValueError:
                errors[CONF_BASE_URL] = "invalid_url"
            except AuthenticationError:
                errors["base"] = "invalid_auth"
            except APIError:
                errors["base"] = "cannot_connect"
        # The model dropdown is refreshed from the configured endpoint each time.
        if models is None:
            try:
                client = Client(
                    async_get_clientsession(self.hass),
                    current[CONF_BASE_URL],
                    current.get(CONF_API_KEY, ""),
                )
                models = await client.models()
            except APIError:
                # Options remain usable when setup failed or the server is offline.
                from .client import Model

                models = [Model(current[CONF_MODEL])]
        values = user_input or current
        return self.async_show_form(
            step_id="init",
            errors=errors,
            data_schema=probatio.Schema(
                {
                    probatio.Required(CONF_BASE_URL, default=values[CONF_BASE_URL]): str,
                    probatio.Optional(
                        CONF_API_KEY, default=values.get(CONF_API_KEY, "")
                    ): selector.TextSelector(
                        selector.TextSelectorConfig(type=selector.TextSelectorType.PASSWORD)
                    ),
                    probatio.Required(CONF_MODEL, default=values[CONF_MODEL]): model_selector(
                        models
                    ),
                    probatio.Required(
                        CONF_MAX_TOKENS, default=values.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS)
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=64, max=8192, step=1, mode=selector.NumberSelectorMode.BOX
                        )
                    ),
                    probatio.Required(
                        CONF_TIMEOUT, default=values.get(CONF_TIMEOUT, DEFAULT_TIMEOUT)
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=10, max=300, step=1, mode=selector.NumberSelectorMode.BOX
                        )
                    ),
                    probatio.Required(
                        CONF_TEMPERATURE, default=values.get(CONF_TEMPERATURE, DEFAULT_TEMPERATURE)
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=0, max=2, step=0.05, mode=selector.NumberSelectorMode.BOX
                        )
                    ),
                    probatio.Required(
                        CONF_ENABLE_THINKING, default=values.get(CONF_ENABLE_THINKING, False)
                    ): bool,
                    probatio.Required(
                        CONF_SUPPORTS_IMAGES,
                        default=values.get(
                            CONF_SUPPORTS_IMAGES,
                            next(
                                (m.supports_images for m in models if m.id == values[CONF_MODEL]),
                                False,
                            ),
                        ),
                    ): bool,
                }
            ),
        )
