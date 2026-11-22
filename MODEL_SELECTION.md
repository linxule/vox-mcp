# Model selection and verification

Verified against public provider documentation on 2026-11-22. These are curated
provider preferences, not a live ranking or a promise of access on every account.
No paid inference was used for this release; endpoint requests are covered by
SDK/HTTP mocks and the published package is checked for MCP startup and discovery.

## Built-in preferences

| Provider | Preferred model | Other current choices |
| --- | --- | --- |
| OpenAI | `gpt-6.2-astra` for every category | `gpt-6.2-sol`, `gpt-6-astra`, `gpt-6-sol`, `gpt-6-luna` |
| Moonshot | `kimi-k3.1-pro` | Explicit `kimi-k3` and `kimi-k2.6` retained |
| xAI | `grok-4.6` | `grok-4.7`, `grok-4.5`, `grok-4.3` remain explicitly selectable |
| Anthropic | `claude-opus-5-5`, then `claude-fable-5-2` | Fable 5.1/5, Sonnet 5.5/5, Haiku 5.5/4.5, Opus 4.8, pinned Claude 3 Opus |
| DeepSeek | `deepseek-flash` (V4.1 Flash) | Explicit `deepseek-v4-pro` retained |
| Gemini | `gemini-3.8-flash` for fast/balanced; `gemini-4-argon` for extended reasoning | `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen` |

`chat` uses the fast category for its automatic fallback. An explicit model,
continuation model, or configured default takes precedence. With multiple providers,
Vox keeps its existing provider priority (Google, OpenAI, xAI, Anthropic, Moonshot,
DeepSeek, custom, Cloudflare, Vercel, OpenRouter); these preferences do not reorder
providers. See [default configuration](README.md#set-your-default-model).

Generic aliases such as `deepseek`, `kimi`, `grok`, `flash`, `fable`, and OpenRouter
`opus`/`sonnet`/`haiku`/`pro` advance to these selections. Exact historical IDs and
versioned aliases do not silently switch models. Claude 3 Opus's pinned snapshot
(`claude-3-opus-20240229`) and aliases remain unchanged for accounts with researcher
access. Legacy/deprecated catalog entries (`gemini-2.5-*`, `gemini-3.1-pro-preview`,
`o3*`, `o4-mini`, `gpt-4.1`, `gpt-5*`, `deepseek-r1-0528`, `gpt-4o-2024-05-13`) were
retired from the built-in registries.

## Provider contracts

- [OpenAI model guidance](https://developers.openai.com/api/docs/guides/latest-model)
  and GPT-6.2 (`gpt-6.2-astra`, `gpt-6.2-sol`) / GPT-6 (`gpt-6-astra`, `gpt-6-sol`,
  `gpt-6-luna`): native stateless Responses (`store=False`), text/image input,
  1,050,000 context and 128,000 output. Vox leaves reasoning effort unset unless
  requested; universal `minimal` maps to `low`, and `max` to `max`.
- [DeepSeek Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/)
  and [thinking](https://api-docs.deepseek.com/guides/thinking_mode/): the native ID
  is `deepseek-flash`, with vision and a 393,216 output ceiling. Effort accepts
  low/high/max; Vox maps minimal/low to low and medium/high to high.
- Gemini 4 (`gemini-4-argon`, `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`)
  and [Gemini 3.8 Flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash/),
  [Interactions](https://ai.google.dev/gemini-api/docs/interactions-overview), and
  [deprecations](https://ai.google.dev/gemini-api/docs/deprecations): all current
  models support stateless Interactions (`store=False`) with a 1M context window
  and 64K standard output. Images and fallback use `generateContent`. `minimal` maps
  to `low`; `max` maps to `high` on either path (`google-genai` 2.x `ThinkingLevel`).
- Kimi K3.1 Pro (`kimi-k3.1-pro`) and [Kimi K3](https://platform.kimi.ai/docs/guide/kimi-k3-quickstart):
  native Chat Completions uses `max_completion_tokens`, fixed sampling values
  omitted from requests, and low/high/max effort with upstream default `max` (no
  thinking toggle; `kimi-k2.6` keeps its `extra_body` toggle).
- [Grok 4.6](https://docs.x.ai/developers/models/grok-4.6),
  [API examples](https://x.ai/api), and
  [reasoning](https://docs.x.ai/developers/model-capabilities/text/reasoning):
  Chat Completions, 500,000 context, images, no published text output ceiling.
  Both 4.6 and 4.7 accept `xhigh`; Vox maps `max` to `xhigh`. Default `high` is left upstream.
- [Claude lineup](https://platform.claude.com/docs/en/models/overview) (`claude-fable-5-2`,
  `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`, plus previous 5.x/4.x
  snapshots and preserved `claude-3-opus-20240229`): Messages API, adaptive thinking
  and effort (`output_config.effort`), 1M context / 128K output on current 5.x tiers.
  Fable defaults to high effort; Opus/Sonnet/Haiku 5.5 to medium. Vox omits effort
  unless requested.
- [OpenRouter's public catalog](https://openrouter.ai/api/v1/models) independently
  supplies gateway IDs, limits, and effort support. For example native
  `deepseek-flash` is `deepseek/deepseek-v4.1-flash` there, and native
  `claude-opus-5-5` is `anthropic/claude-opus-5.5`. Gateway output limits differ
  from native limits; their metadata is kept separate. Mistral Large 2512 remains
  current. Cloudflare/Vercel routes continue to use explicitly configured IDs.

OpenRouter vision entries use a local combined image budget of 10 MiB where no
limit was configured. This is a Vox upload budget, not a provider guarantee;
upstream per-image and request limits can be stricter. Image blocks follow the
[OpenRouter image input contract](https://openrouter.ai/docs/guides/overview/multimodal/image-understanding).
