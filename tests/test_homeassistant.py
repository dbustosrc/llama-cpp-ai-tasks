"""Native Home Assistant setup, configuration and AI Task service contracts."""

import json
from dataclasses import asdict
from unittest.mock import AsyncMock, Mock, patch

import probatio
import pytest
from homeassistant.components import ai_task, conversation
from homeassistant.components.ai_task.evaluation import EvaluationTask
from homeassistant.config_entries import SOURCE_USER
from homeassistant.const import CONF_API_KEY, CONF_MODEL
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry

from custom_components.llama_cpp_ai_tasks import RuntimeData
from custom_components.llama_cpp_ai_tasks.ai_task import LlamaTaskEntity
from custom_components.llama_cpp_ai_tasks.client import APIError, AuthenticationError, Model
from custom_components.llama_cpp_ai_tasks.const import CONF_BASE_URL, DOMAIN

MODELS = [Model("vision-model", True), Model("text-model")]
DATA = {
    CONF_BASE_URL: "http://llama-server.local:8080/v1",
    CONF_MODEL: "vision-model",
    CONF_API_KEY: "",
}


@pytest.fixture(autouse=True)
async def initialize_homeassistant(hass):
    """Initialize registries before conversation dependency startup callbacks."""
    assert await async_setup_component(hass, "homeassistant", {})


@pytest.fixture
def mock_models():
    with patch(
        "custom_components.llama_cpp_ai_tasks.client.Client.models", return_value=MODELS
    ) as mocked:
        yield mocked


async def test_config_flow_discovers_models(hass, mock_models):
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": SOURCE_USER})
    assert result["step_id"] == "user"
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_BASE_URL: DATA[CONF_BASE_URL]}
    )
    assert result["step_id"] == "model"
    assert result["data_schema"]({CONF_MODEL: "text-model"})[CONF_MODEL] == "text-model"
    with patch("custom_components.llama_cpp_ai_tasks.async_setup_entry", return_value=True):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_MODEL: "text-model"}
        )
        await hass.async_block_till_done()
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_MODEL] == "text-model"


@pytest.mark.parametrize(
    "error,key",
    [(APIError("offline"), "cannot_connect"), (AuthenticationError("auth"), "invalid_auth")],
)
async def test_connection_failure(hass, mock_models, error, key):
    mock_models.side_effect = error
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}, data={CONF_BASE_URL: DATA[CONF_BASE_URL]}
    )
    assert result["errors"] == {"base": key}


async def test_invalid_url_and_duplicate(hass, mock_models):
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}, data={CONF_BASE_URL: "ftp://invalid"}
    )
    assert result["errors"] == {CONF_BASE_URL: "invalid_url"}
    entry = MockConfigEntry(domain=DOMAIN, data=DATA)
    entry.add_to_hass(hass)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_BASE_URL: DATA[CONF_BASE_URL]}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_MODEL: DATA[CONF_MODEL]}
    )
    assert result["reason"] == "already_configured"


async def test_services_and_features(hass, mock_models):
    assert await async_setup_component(hass, "homeassistant", {})
    entry = MockConfigEntry(domain=DOMAIN, data=DATA, title="Vision model")
    entry.add_to_hass(hass)
    with patch(
        "custom_components.llama_cpp_ai_tasks.client.Client.complete", return_value="A useful name"
    ) as complete:
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        entities = er.async_entries_for_config_entry(er.async_get(hass), entry.entry_id)
        assert len(entities) == 1
        entity_id = entities[0].entity_id
        state = hass.states.get(entity_id)
        assert state.attributes["supported_features"] == 11  # data + images + evaluate
        result = await hass.services.async_call(
            "ai_task",
            "generate_data",
            {"entity_id": entity_id, "task_name": "Name", "instructions": "Suggest a name"},
            blocking=True,
            return_response=True,
        )
        assert result["data"] == "A useful name"
        assert result["conversation_id"]
        assert complete.call_args.kwargs["max_tokens"] == 1024
        assert complete.call_args.kwargs["enable_thinking"] is False
        complete.return_value = '{"answers":{"is_warm":{"noul":0.85},"mode":{"probabilities":{"cool":0.8,"wait":0.2}},"severity":{"probabilities":[0.1,0.9]}}}'
        result = await hass.services.async_call(
            "ai_task",
            "evaluate",
            {
                "entity_id": entity_id,
                "task_name": "Recommendation",
                "state": {"temperature": 29},
                "questions": {
                    "is_warm": {"type": "noul", "instructions": "Is it warm?"},
                    "mode": {
                        "type": "choice",
                        "instructions": "Choose",
                        "criteria": {"cool": "Cool", "wait": "Wait"},
                    },
                    "severity": {
                        "type": "score",
                        "instructions": "Rate",
                        "criteria": ["low", "high"],
                    },
                },
            },
            blocking=True,
            return_response=True,
        )
        assert result["answers"]["is_warm"] == {"type": "noul", "noul": 0.85}
        assert result["answers"]["mode"]["choice"] == "cool"
        assert result["answers"]["severity"]["score"] == pytest.approx(0.9)
        assert await hass.config_entries.async_unload(entry.entry_id)
        assert hass.states.get(entity_id).state == "unavailable"


async def test_structured_data_and_history(hass):
    client = AsyncMock()
    client.complete.return_value = '{"summary":"Clear"}'
    entry = MockConfigEntry(domain=DOMAIN, data=DATA)
    entry.runtime_data = RuntimeData(client, MODELS)
    entity = LlamaTaskEntity(entry)
    entity.hass = hass
    entity.entity_id = "ai_task.example"
    chat = AsyncMock()
    chat.conversation_id = "session"
    chat.content = [
        conversation.SystemContent("Be helpful"),
        conversation.UserContent("Before"),
        conversation.AssistantContent("ai_task.example", "Previous reply"),
        conversation.UserContent("Now"),
    ]
    # The chat log's append operation is synchronous.
    chat.async_add_assistant_content_without_tools = Mock()
    structure = probatio.Schema({probatio.Required("summary"): str})
    task = ai_task.GenDataTask(name="Summary", instructions="Now", structure=structure)
    result = await entity._async_generate_data(task, chat)
    assert result.data == {"summary": "Clear"}
    assert [msg["role"] for msg in client.complete.call_args.args[1]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert client.complete.call_args.kwargs["schema"]["properties"]["summary"]["type"] == "string"
    client.complete.return_value = '{"summary":42}'
    with pytest.raises(HomeAssistantError, match="structure"):
        await entity._async_generate_data(task, chat)
    task.llm_api = object()
    with pytest.raises(HomeAssistantError, match="without tool"):
        await entity._async_generate_data(task, chat)


async def test_vision_decisions_and_rejected_images(hass, tmp_path):
    client = AsyncMock()
    client.complete.return_value = '{"answers":{"visible":{"noul":0.9}}}'
    entry = MockConfigEntry(domain=DOMAIN, data=DATA)
    entry.runtime_data = RuntimeData(client, MODELS)
    entity = LlamaTaskEntity(entry)
    entity.hass = hass
    image_path = tmp_path / "synthetic.png"
    image_path.write_bytes(b"synthetic-image-bytes")
    attachment = conversation.Attachment("test-image", "image/png", image_path)
    task = EvaluationTask(
        name="Scene",
        questions={"visible": {"type": "noul", "instructions": "Visible?"}},
        attachments=[attachment],
    )
    result = await entity._async_evaluate(task)
    assert asdict(result.answers["visible"]) == {"noul": 0.9, "type": "noul"}
    content = client.complete.call_args.args[1][1]["content"]
    assert content[1]["image_url"]["url"] == "data:image/png;base64,c3ludGhldGljLWltYWdlLWJ5dGVz"
    assert "questions" in json.loads(content[0]["text"])
    task.attachments = [conversation.Attachment("test", "video/mp4", image_path)]
    with pytest.raises(HomeAssistantError, match="Only JPEG"):
        await entity._async_evaluate(task)
    text_entry = MockConfigEntry(domain=DOMAIN, data={**DATA, CONF_MODEL: "text-model"})
    text_entry.runtime_data = RuntimeData(client, MODELS)
    text_entity = LlamaTaskEntity(text_entry)
    text_entity.hass = hass
    assert text_entity.supported_features == 9
    with pytest.raises(HomeAssistantError, match="disabled"):
        await text_entity._async_evaluate(task)


async def test_options_change_model(hass, mock_models):
    entry = MockConfigEntry(domain=DOMAIN, data=DATA)
    entry.add_to_hass(hass)
    entry.runtime_data = RuntimeData(AsyncMock(models=AsyncMock(return_value=MODELS)), MODELS)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert result["type"] is FlowResultType.FORM
    values = result["data_schema"]({CONF_BASE_URL: DATA[CONF_BASE_URL], CONF_MODEL: "text-model"})
    with patch("custom_components.llama_cpp_ai_tasks._async_reload"):
        result = await hass.config_entries.options.async_configure(result["flow_id"], values)
        await hass.async_block_till_done()
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.data[CONF_MODEL] == "text-model"
    assert entry.options["max_tokens"] == 1024
