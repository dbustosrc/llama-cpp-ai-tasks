"""Constants for llama.cpp AI Tasks."""

DOMAIN = "llama_cpp_ai_tasks"
CONF_BASE_URL = "base_url"
CONF_MAX_TOKENS = "max_tokens"
CONF_TEMPERATURE = "temperature"
CONF_TIMEOUT = "timeout"
CONF_ENABLE_THINKING = "enable_thinking"
CONF_SUPPORTS_IMAGES = "supports_images"
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TIMEOUT = 120
DEFAULT_TEMPERATURE = 0.1
MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}
