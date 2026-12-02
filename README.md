# llama.cpp AI Tasks

Use models already exposed by **llama.cpp** in Home Assistant's **Data generation tasks** and **Decisions** selectors. One AI Task entity per selected model supports both tasks. The integration does not download models, start inference processes or change server settings.

Requires **Home Assistant 2026.11.3 or newer**, a reachable llama.cpp server with `/v1/models` and `/v1/chat/completions`, and a model/chat template supporting JSON-schema constrained output. An image-capable model also needs its visual projector loaded on the server.

## Install with Marketplace / HACS

This is a custom repository, not an entry in the default catalog.

1. Add `https://github.com/dbustosrc/llama-cpp-ai-tasks` through **Settings → Marketplace → Add from link**. In older HACS interfaces, use **Custom repositories**, category **Integration**.
2. Install the latest stable release and restart Home Assistant.
3. Open **Settings → Devices & services → Add integration → llama.cpp AI Tasks**.
4. Enter your server URL, for example `http://llama-server.local:8080/v1`, and its API key if required. The `/v1` suffix is added automatically when omitted.
5. Choose a model discovered from the server. Add the integration again for other exposed models.
6. Open **AI suggestions** and select that entity in **Data generation tasks** and **Decisions**, then save.

The entity does not appear in **Image generation tasks**: understanding images and producing images are different model capabilities.

## Configuration

The integration's **Options** let you change the server, API key and selected model without reinstalling. The model list is refreshed from the endpoint; after changing the URL, save once to refresh the dropdown if necessary. Changing the model preserves the entity's unique ID. A server model must remain exposed; if it disappears, requests fail explicitly rather than silently using a different loaded model.

| Setting | Default | Range / behavior |
| --- | --- | --- |
| Maximum output tokens | 1024 | 64–8192, independent of the server's context size |
| Request timeout | 120 seconds | 10–300 seconds, total time for each HTTP request, including queueing |
| Temperature | 0.1 | 0–2 |
| Enable thinking | Off | Sets `chat_template_kwargs.enable_thinking`; requires a compatible model template |
| Image attachments | Detected | Detected from model metadata; manually enable for older servers that omit it |

Requests are non-streaming and are not retried automatically. Truncated completions, refusals and invalid structures raise task errors. The server's context, GPU allocation, slot count and sampling defaults outside these fields are left to the server administrator.

### Data generation

Supports ordinary text, structured data validated against Home Assistant's requested schema, conversation continuation and image attachments. It uses the existing `ai_task.generate_data` action. Tool execution through `llm_api` is not supported.

```yaml
action: ai_task.generate_data
data:
  entity_id: ai_task.your_model
  task_name: Describe a scene
  instructions: Briefly describe visible objects in this image.
  attachments:
    - media_content_id: media-source://camera/camera.example
      media_content_type: image/jpeg
response_variable: scene
```

### Decisions

Supports Home Assistant's `ai_task.evaluate` action and all three question types:

- **noul**: estimated probability of yes, between 0 and 1.
- **choice**: probabilities for the supplied options; the integration selects the highest probability. Ties choose the first supplied option.
- **score**: probabilities over ordered levels; the score is the expected **zero-based level index**.

The integration requests schema-constrained JSON from Chat Completions and validates every answer. Missing questions, invented choices, non-finite/out-of-range values and distributions not summing to 1 (tolerance 0.001) are rejected. Choices and scores are calculated locally from the validated distribution.

**These probabilities are model-generated estimates, not calibrated probabilities or a native SystemOne/decision head.** This adapter enables the Decisions interface for ordinary chat models; it does not turn them into native single-pass evaluators. Task results do not execute device actions. Your automation decides how to use them.

```yaml
action: ai_task.evaluate
data:
  entity_id: ai_task.your_model
  task_name: Choose a ventilation recommendation
  state:
    indoor_temperature: 28
    outdoor_temperature: 21
  questions:
    ventilation:
      type: choice
      instructions: Which recommendation best fits these temperatures?
      criteria:
        ventilate: Recommend ventilation
        wait: Keep the current ventilation setting
response_variable: decision
```

State and image attachments are shared evidence for all questions. JPEG, PNG, WebP and GIF attachments are accepted, up to 20 MiB per image. Home Assistant resolves media sources; the integration sends the resolved image bytes as a data URL to the configured server. No camera is contacted directly by the integration.

## En español

Añade este repositorio desde **Marketplace → Añadir desde enlace** (o repositorio personalizado de HACS), instala la versión estable y reinicia Home Assistant. Después añade **llama.cpp AI Tasks**, introduce la URL del servidor y elige el modelo. En **AI suggestions**, selecciona la misma entidad en **Data generation tasks** y **Decisions**.

Reutiliza el modelo existente. Puedes cambiar el modelo y los límites desde las opciones. Las imágenes requieren un modelo visual con su proyector cargado. Las decisiones usan probabilidades estimadas por el LLM y validadas por la integración; las automatizaciones conservan el control de las acciones.

## Development

Use Python 3.14 and an isolated environment:

```sh
python -m venv .venv
python -m pip install -r requirements_test.txt
python -m pytest -q
python -m ruff check .
```

Tests use the real Home Assistant API and local simulated inference servers. They do not require access to a production Home Assistant or LLM. GitHub Actions runs the same suite on Linux, plus integration and Marketplace metadata validation. See [CHANGELOG.md](CHANGELOG.md) for releases.

References: [Home Assistant AI Task entities](https://developers.home-assistant.io/docs/core/entity/ai-task/), [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server), [Marketplace integration requirements](https://www.hacs.xyz/docs/publish/integration/).
