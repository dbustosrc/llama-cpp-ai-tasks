# Changelog

## 0.1.0 — 2026-12-02

- Discover and select existing llama.cpp chat models through the UI.
- Expose each selected model for both Data generation tasks and Decisions.
- Generate validated structured data and typed `noul`, `choice` and `score` evaluations through JSON-schema Chat Completions.
- Support image attachments for vision models, with automatic detection and a manual option for older servers.
- Configure the model, connection, output token limit, timeout, temperature and thinking setting without changing inference server configuration.
- Include English and Spanish UI translations and a stable Marketplace/HACS release package.

Decision probabilities are generated estimates, not calibrated native decision-head outputs. Image generation and tool execution are not included.
