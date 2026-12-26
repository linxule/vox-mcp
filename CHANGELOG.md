# Changelog

## Unreleased

- Python 3.11 or newer is now required for MCP SDK 2.4.1. On Python 3.10, stay on Vox MCP 0.10.0 until you can upgrade Python.
- Refresh the development lock, including the file cache used by the dependency checker.

## 0.10.0 — 2026-11-29

### Model selection changes

- Remove Gemini 2.5 Pro, Gemini 2.5 Flash, and their versioned aliases `gemini-2.5` and `flash-2.5` from the built-in native selection. Remove Gemini 2.5 and Gemini 3.1 Pro Preview from the curated OpenRouter list. Retired built-in IDs are not silently mapped to a newer model. An explicitly qualified OpenRouter ID still passes through as supplied; that does not establish availability.
- Choose Gemini 3.8 Flash for fast or balanced work and Gemini 4 Argon for extended reasoning. Add Gemini 4 Carbon, Neon and Hydrogen, GPT-6.2 Astra and Sol, Claude 5.5 and Fable 5.2 choices, and Kimi K3.1 Pro. The pinned Claude 3 Opus snapshot remains available to select where the account has access. See [model selection and verification](MODEL_SELECTION.md).
- The native OpenAI selection also removes GPT-5, GPT-4.1, and the older o-series entries. Check any explicit IDs in saved defaults, `DEFAULT_MODEL`, environment allowlists, and prompts before upgrading. Reconnect and use `listmodels` to check the configured choices. Start a new thread with an explicit model if a continued thread names a removed ID; historical thread records retain their original model labels.
- Clarify how attached files and prior turns reach the selected provider, and how Vox wraps the answer in an MCP result.

## 0.9.0 — 2026-11-07

- Move to the MCP Python SDK 2.x (`mcp>=2.3.0,<3`). Tool listing and results are unchanged for clients: input-schema violations and tool failures still arrive as `isError` results, not protocol errors. The server also accepts 2026-07-28 protocol connections and reports the same server name and version over both handshakes.
- Declare `jsonschema` directly and raise the Pydantic floor to 2.12, as the SDK requires.
- Update locked dependencies to clear open security advisories.
- Add in-process protocol tests over the legacy `initialize` handshake and 2026-07-28 connections.

## 0.8.0 — 2026-09-26

- Refresh native catalogs and curated OpenRouter routes. Preferred native models are GPT-6 Astra, Kimi K3, Grok 4.6, Claude Opus 5.5 (then Fable 5.1), DeepSeek V4.1 Flash, and Gemini 3.8 Flash / 3.1 Pro Preview. Keep GPT-6 Sol/Luna and Grok 4.7 explicitly selectable. Preserve Claude 3 Opus and historical versioned selections; remove retired Gemini 2.0 models and label 2.5 as legacy.
- Add `vox-mcp config set-default MODEL`, `config show`, and `config reset-default`, using non-secret local settings with environment precedence. Commands work without credentials; reconnect to apply changes. `listmodels` reports the loaded default and source. Existing threads retain their selected model.
- Preserve provider reasoning defaults when thinking mode is omitted, including through the MCP tool path. Add model-specific effort mappings and Kimi K3 output-token handling.
- Fix OpenAI Responses image serialization, output caps, token accounting, and stateless requests. Forward validated images to Anthropic instead of silently dropping them; give OpenRouter vision entries an explicit local image budget.
- Add request-shape, MCP dispatch, image, preference, settings isolation, and packaging regressions. Provider documentation and exact route distinctions are recorded in MODEL_SELECTION.md. Validation uses mocked inference; account-specific access is not verified.

## 0.7.0 — 2026-09-26

- Add explicit Cloudflare and Vercel AI Gateway routes, optional model catalogs and allowlists, gateway-only startup, and configuration metadata. Cloudflare uses its current account REST API; Vercel uses its OpenAI-compatible Chat Completions API. Gateway model IDs remain intact in conversation memory.
- Isolate each chat execution so overlapping requests cannot exchange model metadata or file context. Serialize continuations within one conversation, and save successful exchanges only after provider completion so failed requests do not pollute history.
- Include newly attached continuation files in provider prompts; treat literal history markers as user text and prevent callers from forging internal request metadata. Reject continuations without space for a complete exchange and reject unsupported explicit gateway thinking controls before inference.
- Fix startup when Anthropic, Moonshot, or DeepSeek is the only configured provider.
- Keep HTTP proxy isolation local to each client and preserve routing headers; remove a client-construction fallback that could silently drop gateway selection.
- Update Google GenAI to 2.25.0 and Ruff to 0.16.9. Bound Google GenAI and Pydantic to their supported major versions.
- Add offline HTTP, routing, restriction, startup, conversation concurrency, and failed-request regressions. Gateway support is text-only with explicitly labelled local token estimates; live paid inference is not part of release validation.

## 0.6.0 — 2026-09-14

### Breaking

- **The entire xAI provider was non-functional and is now fixed.** Every model ID vox could send to xAI had been retired upstream: `conf/xai_models.json` declared only `grok-4`, `grok-3`, and `grok-3-fast`, none of which xAI serves any more. The catalog is replaced with the current lineup, verified against two independent witnesses — the model table xAI publishes at <https://docs.x.ai/docs/models> (which carries zero occurrences of `grok-3`/`grok-4`, and links a "Model Retirement on May 15" migration guide) and OpenRouter's keyless `/api/v1/models` catalog (which serves `x-ai/grok-4.5`, `x-ai/grok-4.3`, `x-ai/grok-4.20*`, `x-ai/grok-build-0.1`, and no Grok 3 or 4 of any kind).

  New catalog: `grok-4.5` (500K context, flagship, configurable `reasoning_effort`) and `grok-4.3` (1M context).

  **Only chat models are carried.** xAI's model table lists more Grok deployments than vox exposes, and the filter is not taste - it is whether the model answers on the endpoint vox actually calls (`/v1/chat/completions`):

  - **`grok-build-0.1` is not a chat model.** xAI documents it exclusively on the Code API (`/v1/responses`); it appears on no chat/completions page. Advertising it in a chat catalog meant vox listed a model it could not call. It is gone, and asking for it now fails at validation rather than at the wire.
  - **The `grok-4.20-*` line is dropped** as unnecessary surface. Every variant carries the same 1M context as `grok-4.3` (xAI's own model pages say `1,000,000`; a 2M figure circulating on third-party resellers is not attested by the vendor), so it bought no capability the catalog lacked, while tripling the number of IDs to keep true.

  The trim is deliberate: **a model in the catalog is a promise vox can call it.** Every entry it keeps is one whose upstream claims someone has to re-verify, and an ID that cannot be served is worse than an absent one - it fails late, at the provider, instead of early, at validation.

  **Alias changes.** `grok` still resolves, now to the flagship `grok-4.5`. The aliases `grok4`, `grok-4`, `grok3`, `grok3fast`, and `grokfast` are **removed** rather than repointed: each named a specific retired model, and silently redirecting `grok-4` to `grok-4.5` would be a lie about which model answered. A request for a retired ID now fails loudly at validation instead of being rejected by the xAI API. New shorthands are short forms of an ID that exists: `grok45`/`grok4.5`, `grok43`/`grok4.3`.

  Two families of alias are deliberately **not** carried, even though xAI's own model table attests both:

  - **Cross-model aliases** (`grok-code-fast-1`, `grok-code-fast` → `grok-build-0.1`). These name a real, historically distinct model. xAI happens to resolve them onto Grok Build today, but encoding that equivalence here means vox asserts a mapping it does not control: if xAI un-aliases them, vox keeps silently substituting. A wrong ID that errors loudly teaches the caller; a silent substitution returns plausible output from the wrong model and nobody finds out. (Grok Build is not in the catalog at all now, but the reason to refuse these aliases was never that the target was absent — it was that the mapping is not ours to assert.)
  - **Moving pointers** (`grok-latest`, `grok-4.5-latest`, `grok-build-latest`). A `*-latest` name means something different upstream over time — `grok-latest` currently resolves to `grok-4.3`, not the flagship. Baking a moving pointer into a static registry is precisely the failure this release is fixing.

- **OpenRouter's `x-ai/grok-4` entry** (equally dead) is replaced by `x-ai/grok-4.5` and `x-ai/grok-4.3`.

### Behavior changes

- **xAI category preferences repointed at live models.** `EXTENDED_REASONING` → `grok-4.5`, `FAST_RESPONSE` → `grok-4.5`, `BALANCED` → `grok-4.5`. Previously every category resolved to a retired ID.
- **`max_output_tokens` is now omitted for xAI models.** xAI publishes no output-token limit for any Grok model, so the field is left unset rather than guessed. The old values (`131072`) were inherited from the retired models' entries. The field only feeds the capability-rank bonus; it does not shape the request.

### Fixes and maintenance

- Corrected model context/output metadata and the OpenRouter Mistral alias. GPT-5.1 and its Codex variants use a 400,000-token context window; the Mistral alias points to `mistralai/mistral-large-2512`.
- Request parameter exclusions are now explicit model capabilities instead of inferred from temperature support. The offline integrity suite checks provider registrations, aliases, model capacities, and category preferences.
- Tests use temporary conversation stores and verify persisted headers/turns, preventing writes into the developer's real `~/.vox` history.
- Updated locked dependencies to address MCP, cryptography, and pyasn1 advisories. Supported SDK lines remain MCP 1.x, OpenAI 2.x, and Anthropic 0.x; MCP 2 requires a separate server API migration.
- Dependabot maintains the uv lock within those supported ranges. CI validates the lock, tests Python 3.10/3.13, and audits locked dependencies.

## 0.5.0 — 2026 Anthropic lineup

### Breaking

- **OpenRouter Anthropic entries refreshed to the 2026 lineup** (verified against the live OpenRouter `/api/v1/models` catalog). `anthropic/claude-opus-4.1` (deprecated upstream, retires 2026-08-05), `anthropic/claude-sonnet-4.5`, `anthropic/claude-sonnet-4.1`, and `anthropic/claude-3.5-haiku` (both dead upstream) are replaced by `anthropic/claude-fable-5`, `anthropic/claude-opus-4.8`, `anthropic/claude-sonnet-5`, and `anthropic/claude-haiku-4.5`. The generic aliases `opus`, `sonnet`, `haiku` now resolve to the new models. Removed versioned aliases (e.g. `sonnet4.5`) no longer resolve; unknown names pass through unchanged. No versioned aliases were added — the native Anthropic provider owns those, so dual-key setups can't be silently re-routed.

### Behavior changes

- **Native Anthropic catalog refreshed to the 2026 lineup** (verified against the Claude API models overview). Added `claude-fable-5`, `claude-opus-4-8`, `claude-sonnet-5` (1M context, 128K output) and `claude-haiku-4-5` (200K context, 64K output). The Fable 5 / Opus 4.8 / Sonnet 5 trio uses server-side adaptive thinking: vox sends no thinking block and omits temperature entirely (`supports_temperature=False` — the API rejects any non-default temperature/top_p/top_k with a 400). `claude-3-opus` stays in the catalog: retired for general access Jan 2026, but researcher-access keys can still call the pinned snapshot.
- **Extended-thinking requests can no longer 400 on budget/temperature conflicts.** When a thinking block is sent (Haiku 4.5 via `thinking_mode`), `max_tokens` now grows to fit the thinking budget (Anthropic requires `budget_tokens < max_tokens`; the old default of 4000 would have rejected larger budgets), and any explicit temperature is dropped — Anthropic rejects non-default temperature alongside thinking. If the budget cannot fit under the model's output limit, thinking is skipped rather than sending a request the API will refuse.
- **`max_image_size_mb` corrected 32 → 10 for Anthropic models.** 10 MB is the per-image limit on the direct Claude API; 32 MB is the whole-request cap.

## 0.4.0 — Temperature passthrough, Gemini Interactions API, concurrency fix

### Behavior changes

- **Temperature is now a pure passthrough.** Vox no longer fabricates a default temperature (previously `1.0`) — when the caller omits `temperature` it is omitted from the provider request so the model applies its own server-side default. This aligns with 2026 provider guidance (Gemini 3 degrades below 1.0; OpenAI reasoning and Anthropic Opus 4.7+ reject non-default values; Kimi/DeepSeek reasoners ignore it). An explicit temperature is still validated and clamped per the model's constraint. **Kimi K2 thinking now omits temperature entirely** (Moonshot guidance: "not modifiable — do not pass it explicitly") rather than sending `1.0`, correcting the 0.3.0 note. The MCP temperature schema ceiling is raised `0–1` → `0–2` to match provider capability (per-model clamping still applies).
- **Gemini uses the stateless Interactions API by default.** Gemini requests now go through Google's GA Interactions API (`store=false`); vox keeps owning conversation memory. On any failure it falls back to the (fully supported) `generateContent` endpoint and skips Interactions for the rest of the session. Set `VOX_GEMINI_USE_INTERACTIONS=false` to force `generateContent`. Gemini 3 `thinking_level` (minimal/low/medium/high) is now supported; image inputs use `generateContent`.

### Fixes

- **Concurrent tool calls no longer drop the MCP connection.** The blocking provider call is offloaded via `asyncio.to_thread`, keeping the event loop (and stdio streams) responsive under the MCP SDK's concurrent request dispatch. Lazy provider-client initialization is now thread-safe (double-checked locking).

### Dependencies & CI

- Bumped `google-genai` 1.x → 2.x (required for the Interactions API and the corrected Gemini 3 `thinking_level` enum), plus `mcp`, `openai`, `anthropic`, and `pydantic` to current.
- Added a verify CI workflow (ruff lint + format check + pytest on Python 3.10 & 3.13) and grouped Dependabot.

## 0.3.0 — Drop deprecated kimi-k2-thinking-turbo

### Breaking

- **Removed `kimi-k2-thinking-turbo`** (deprecated upstream by Moonshot). The aliases `kimi` and `kimi-k2` now resolve to `kimi-k2.6`, so callers using `model: kimi` continue to work but now hit the multimodal K2.6 endpoint (vision-capable, `temperature=1.0` enforced via `FixedTemperatureConstraint`). Callers that depended on the wider temperature range (`0.0–1.0`) on the old turbo model will have temperature clamped to `1.0`.

## 0.2.0 — Model swap: Kimi K2.6 + DeepSeek V4 Pro

### Breaking

- **Removed `kimi-k2.5`** (and its aliases `k2.5`, `kimi-k25`). Replaced by `kimi-k2.6` (256K context, 64K output, multimodal with vision, always-on thinking). Aliases: `k2.6`, `kimi-k26`. Thinking mode requires `temperature=1.0` (now enforced via `FixedTemperatureConstraint`).
- **Removed `deepseek-reasoner`** (and its aliases `deepseek-r1`, `ds-reasoner`, `r1`). Replaced by `deepseek-v4-pro` (1M context, 384K output, always-on thinking). Aliases: `deepseek`, `deepseek-v4`, `v4`, `v4-pro`. Provider now injects `extra_body={"thinking": {"type": "enabled"}}` since V4 Pro is a single endpoint with a thinking toggle, unlike R1.

### Notes

- OpenRouter routing is unaffected; R1 references in `_TEMP_UNSUPPORTED_PATTERNS` retained for OpenRouter's `deepseek/deepseek-r1-*` models.

## 0.1.0 — Initial public release

First public release of Vox MCP, extracted from a private development repository.

### Features

- **8 providers**: Google Gemini, OpenAI, Anthropic, xAI (Grok), DeepSeek, Moonshot (Kimi), OpenRouter, and custom OpenAI-compatible endpoints (Ollama, vLLM, LM Studio)
- **3 tools**: `chat` (multi-model gateway with file/image context), `listmodels` (model discovery), `dump_threads` (thread export as JSON or Markdown)
- **Conversation memory**: in-memory threads with `continuation_id` for multi-turn exchanges across any provider
- **Thread persistence**: append-only JSONL shadow persistence with cold-reload from disk
- **Markdown export**: thread export with YAML frontmatter
- **Thinking mode support**: per-model constraint architecture (token budgets, effort levels, always-on reasoning)
- **Temperature constraints**: fixed, range, and discrete temperature handling per model
- **Model restrictions**: per-provider allowlists via environment variables
- **Auto mode**: agent-driven model selection when `DEFAULT_MODEL=auto`

### Architecture

- Pure API passthrough — no system prompt injection, no response modification
- Provider-independent model capability system via JSON configs in `conf/`
- Each provider registers independently based on its own API key presence
