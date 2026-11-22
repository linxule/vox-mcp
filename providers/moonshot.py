"""Moonshot AI provider implementation for Kimi models."""

import logging

from .openai_compatible import OpenAICompatibleProvider
from .shared import ModelCapabilities, ModelResponse, ProviderType
from .shared.temperature import FixedTemperatureConstraint
from .shared.thinking import AlwaysOnThinkingConstraint, EffortLevelThinkingConstraint

logger = logging.getLogger(__name__)


class MoonshotProvider(OpenAICompatibleProvider):
    """Moonshot AI provider for Kimi models.

    Moonshot AI provides OpenAI-compatible APIs for their Kimi models,
    which are optimized for agentic capabilities, tool calling, and research tasks.
    """

    FRIENDLY_NAME = "Moonshot AI"

    # Define Kimi models with their capabilities
    MODEL_CAPABILITIES = {
        # Native contract: Kimi K3.1 Pro / K3 (max_completion_tokens, low/high/max effort, default max)
        "kimi-k3.1-pro": ModelCapabilities(
            provider=ProviderType.MOONSHOT,
            model_name="kimi-k3.1-pro",
            friendly_name="Kimi K3.1 Pro",
            context_window=1_048_576,
            max_output_tokens=1_048_576,
            output_token_parameter="max_completion_tokens",
            supports_temperature=False,
            unsupported_params=["top_p", "presence_penalty", "frequency_penalty", "n"],
            supports_json_mode=True,
            supports_function_calling=True,
            supports_extended_thinking=True,
            thinking_constraint=EffortLevelThinkingConstraint(
                effort_map={"minimal": "low", "low": "low", "medium": "high", "high": "high", "max": "max"},
                default_mode="max",
            ),
            supports_images=True,
            max_image_size_mb=20.0,
            aliases=["kimi", "k3.1", "k3.1-pro"],
            intelligence_score=20,
            description="Kimi K3.1 Pro (1M context) - Flagship multimodal reasoning; always-on thinking with low/high/max effort",
        ),
        # Native contract: https://platform.kimi.ai/docs/guide/kimi-k3-quickstart
        "kimi-k3": ModelCapabilities(
            provider=ProviderType.MOONSHOT,
            model_name="kimi-k3",
            friendly_name="Kimi K3",
            context_window=1_048_576,
            max_output_tokens=1_048_576,
            output_token_parameter="max_completion_tokens",
            supports_temperature=False,
            unsupported_params=["top_p", "presence_penalty", "frequency_penalty", "n"],
            supports_json_mode=True,
            supports_function_calling=True,
            supports_extended_thinking=True,
            thinking_constraint=EffortLevelThinkingConstraint(
                effort_map={"minimal": "low", "low": "low", "medium": "high", "high": "high", "max": "max"},
                default_mode="max",
            ),
            supports_images=True,
            max_image_size_mb=20.0,
            aliases=["k3"],
            intelligence_score=20,
            description="Kimi K3 (1M context) - Multimodal reasoning; always-on thinking with low/high/max effort",
        ),
        "kimi-k2.6": ModelCapabilities(
            provider=ProviderType.MOONSHOT,
            model_name="kimi-k2.6",
            friendly_name="Kimi K2.6",
            context_window=262_144,
            max_output_tokens=65_536,
            temperature_constraint=FixedTemperatureConstraint(1.0),
            supports_json_mode=True,
            supports_function_calling=True,
            supports_extended_thinking=True,
            thinking_constraint=AlwaysOnThinkingConstraint(),
            supports_images=True,
            max_image_size_mb=20.0,
            aliases=["kimi-k2", "k2.6", "kimi-k26"],
            intelligence_score=20,
            description="Kimi K2.6 (256K context) - Multimodal model with vision and always-on thinking; temperature is not sent (Kimi K2 thinking ignores it)",
        ),
    }

    def __init__(self, api_key: str, **kwargs):
        """Initialize Moonshot AI provider.

        Args:
            api_key: Moonshot AI API key from https://platform.moonshot.cn
            **kwargs: Additional configuration passed to OpenAI-compatible provider
        """
        # Moonshot AI API endpoint
        # Use .cn endpoint (where account/API key is registered)
        kwargs.setdefault("base_url", "https://api.moonshot.cn/v1")
        super().__init__(api_key, **kwargs)

    def get_capabilities(self, model_name: str) -> ModelCapabilities:
        """Get model capabilities for the specified model."""
        resolved_name = self._resolve_model_name(model_name)

        if resolved_name not in self.MODEL_CAPABILITIES:
            raise ValueError(f"Unsupported Moonshot model: {model_name}")

        # Apply model restrictions if configured
        from utils.model_restrictions import get_restriction_service

        restriction_service = get_restriction_service()
        if not restriction_service.is_allowed(ProviderType.MOONSHOT, resolved_name, model_name):
            raise ValueError(f"Moonshot model '{model_name}' is not allowed by current restrictions.")

        return self.MODEL_CAPABILITIES[resolved_name]

    def get_preferred_model(self, category, allowed_models: list[str]) -> str | None:
        """Prefer the current flagship while respecting the caller's allowlist."""
        for model in ["kimi-k3.1-pro", "kimi-k3", "kimi-k2.6"]:
            if model in allowed_models:
                return model
        return allowed_models[0] if allowed_models else None

    def get_provider_type(self) -> ProviderType:
        """Return the provider type."""
        return ProviderType.MOONSHOT

    def validate_model_name(self, model_name: str) -> bool:
        """Check if the model name is supported by this provider."""
        resolved_name = self._resolve_model_name(model_name)
        return resolved_name in self.MODEL_CAPABILITIES

    def generate_content(
        self,
        prompt: str,
        model_name: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        **kwargs,
    ) -> ModelResponse:
        """Generate content using Moonshot AI models.

        Args:
            prompt: User prompt
            model_name: Moonshot model name or alias
            system_prompt: Optional system prompt
            temperature: Ignored — Kimi K2 thinking models do not accept it
            max_output_tokens: Maximum tokens to generate
            **kwargs: Additional generation parameters

        Returns:
            ModelResponse with generated content and metadata
        """
        # Resolve model aliases before API call
        resolved_model_name = self._resolve_model_name(model_name)

        # Validate the model
        if not self.validate_model_name(model_name):
            raise ValueError(f"Model '{model_name}' is not supported by Moonshot AI provider")

        # Get model capabilities to adjust parameters
        capabilities = self.get_capabilities(model_name)

        # Kimi K2 thinking models do not accept a temperature parameter. Per
        # Moonshot's official guidance: "temperature is not modifiable — use the
        # default and do not pass it explicitly." Always omit it (thinking is
        # enabled for K2.6 below, always on for K3); any caller value is dropped.
        temperature = None

        # Moonshot API requires explicit extra_body to control thinking mode on K2.6.
        # K3 / K3.1 Pro use always-on thinking with reasoning_effort and no thinking toggle.
        if not resolved_model_name.startswith("kimi-k3") and capabilities.supports_extended_thinking:
            extra_body = kwargs.setdefault("extra_body", {})
            if isinstance(extra_body, dict):
                extra_body.setdefault("thinking", {"type": "enabled"})

        # Call parent implementation with resolved model name
        return super().generate_content(
            prompt=prompt,
            model_name=resolved_model_name,
            system_prompt=system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            **kwargs,
        )

    def supports_thinking_mode(self, model_name: str) -> bool:
        """Check if the model supports extended thinking mode.

        Returns True for models with extended thinking capabilities (e.g., kimi-k2.6).
        """
        try:
            resolved_name = self._resolve_model_name(model_name)
            if resolved_name in self.MODEL_CAPABILITIES:
                capabilities = self.MODEL_CAPABILITIES[resolved_name]
                return getattr(capabilities, "supports_extended_thinking", False)
            return False
        except Exception:
            return False
