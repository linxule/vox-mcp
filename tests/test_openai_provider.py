"""Tests for OpenAI provider implementation."""

import os
from unittest.mock import MagicMock, patch

from providers.openai import OpenAIModelProvider
from providers.shared import ProviderType


class TestOpenAIProvider:
    """Test OpenAI provider functionality."""

    def setup_method(self):
        """Set up clean state before each test."""
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

    def teardown_method(self):
        """Clean up after each test to avoid singleton issues."""
        import utils.model_restrictions

        utils.model_restrictions._restriction_service = None

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"})
    def test_initialization(self):
        """Test provider initialization."""
        provider = OpenAIModelProvider("test-key")
        assert provider.api_key == "test-key"
        assert provider.get_provider_type() == ProviderType.OPENAI
        assert provider.base_url == "https://api.openai.com/v1"

    def test_initialization_with_custom_url(self):
        """Test provider initialization with custom base URL."""
        provider = OpenAIModelProvider("test-key", base_url="https://custom.openai.com/v1")
        assert provider.api_key == "test-key"
        assert provider.base_url == "https://custom.openai.com/v1"

    def test_model_validation(self):
        """Test model name validation."""
        provider = OpenAIModelProvider("test-key")

        # Valid current models
        assert provider.validate_model_name("gpt-6.2-astra") is True
        assert provider.validate_model_name("gpt-6.2-sol") is True
        assert provider.validate_model_name("gpt-6-astra") is True
        assert provider.validate_model_name("gpt-6-sol") is True
        assert provider.validate_model_name("gpt-6-luna") is True

        # Valid aliases
        assert provider.validate_model_name("gpt6.2-astra") is True
        assert provider.validate_model_name("gpt6.2-sol") is True
        assert provider.validate_model_name("gpt6-astra") is True
        assert provider.validate_model_name("gpt6-sol") is True
        assert provider.validate_model_name("gpt6-luna") is True

        # Retired / invalid models
        for retired in ("o3", "o3-mini", "o3-pro", "o4-mini", "gpt-4.1", "gpt-5", "gpt-5.1", "invalid-model", "gpt-4"):
            assert provider.validate_model_name(retired) is False

    def test_resolve_model_name(self):
        """Test model name resolution."""
        provider = OpenAIModelProvider("test-key")

        # Shorthand resolution
        assert provider._resolve_model_name("gpt6.2-astra") == "gpt-6.2-astra"
        assert provider._resolve_model_name("gpt6.2-sol") == "gpt-6.2-sol"
        assert provider._resolve_model_name("gpt6-astra") == "gpt-6-astra"
        assert provider._resolve_model_name("gpt6-sol") == "gpt-6-sol"
        assert provider._resolve_model_name("gpt6-luna") == "gpt-6-luna"

        # Full name passthrough
        assert provider._resolve_model_name("gpt-6.2-astra") == "gpt-6.2-astra"
        assert provider._resolve_model_name("gpt-6.2-sol") == "gpt-6.2-sol"
        assert provider._resolve_model_name("gpt-6-astra") == "gpt-6-astra"
        assert provider._resolve_model_name("gpt-6-sol") == "gpt-6-sol"
        assert provider._resolve_model_name("gpt-6-luna") == "gpt-6-luna"

    def test_get_capabilities_gpt62_astra(self):
        """Test getting model capabilities for GPT-6.2 Astra."""
        provider = OpenAIModelProvider("test-key")

        capabilities = provider.get_capabilities("gpt-6.2-astra")
        assert capabilities.model_name == "gpt-6.2-astra"
        assert capabilities.friendly_name == "OpenAI (GPT-6.2 Astra)"
        assert capabilities.context_window == 1_050_000
        assert capabilities.max_output_tokens == 128_000
        assert capabilities.provider == ProviderType.OPENAI
        assert capabilities.supports_extended_thinking is True
        assert capabilities.supports_system_prompts is True
        assert capabilities.supports_streaming is True
        assert capabilities.supports_function_calling is True
        assert capabilities.supports_temperature is False
        assert capabilities.use_openai_response_api is True

    def test_get_capabilities_with_alias(self):
        """Test getting model capabilities with alias resolves correctly."""
        provider = OpenAIModelProvider("test-key")

        capabilities = provider.get_capabilities("gpt6.2-sol")
        assert capabilities.model_name == "gpt-6.2-sol"
        assert capabilities.friendly_name == "OpenAI (GPT-6.2 Sol)"
        assert capabilities.context_window == 1_050_000
        assert capabilities.provider == ProviderType.OPENAI

    @patch("providers.openai_compatible.OpenAI")
    def test_generate_content_resolves_alias_before_api_call(self, mock_openai_class):
        """Test that generate_content resolves aliases before making API calls."""
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client

        mock_response = MagicMock()
        mock_response.output_text = "Test response"
        mock_response.model = "gpt-6.2-sol"
        mock_response.id = "test-id"
        mock_response.created_at = 1234567890
        mock_response.usage = MagicMock()
        mock_response.usage.input_tokens = 10
        mock_response.usage.output_tokens = 5
        mock_response.usage.total_tokens = 15

        mock_client.responses.create.return_value = mock_response

        provider = OpenAIModelProvider("test-key")
        result = provider.generate_content(prompt="Test prompt", model_name="gpt6.2-sol")

        mock_client.responses.create.assert_called_once()
        call_kwargs = mock_client.responses.create.call_args[1]
        assert call_kwargs["model"] == "gpt-6.2-sol"
        assert result.content == "Test response"
        assert result.model_name == "gpt-6.2-sol"
        assert result.metadata["endpoint"] == "responses"

    @patch("providers.openai_compatible.OpenAI")
    def test_generate_content_no_alias_passthrough(self, mock_openai_class):
        """Test that full model names pass through unchanged."""
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client

        mock_response = MagicMock()
        mock_response.output_text = "4"
        mock_response.model = "gpt-6.2-astra"
        mock_response.id = "test-id"
        mock_response.created_at = 1234567890
        mock_response.usage = MagicMock()
        mock_response.usage.input_tokens = 10
        mock_response.usage.output_tokens = 5
        mock_response.usage.total_tokens = 15
        mock_client.responses.create.return_value = mock_response

        provider = OpenAIModelProvider("test-key")
        result = provider.generate_content(prompt="What is 2 + 2?", model_name="gpt-6.2-astra")

        call_kwargs = mock_client.responses.create.call_args[1]
        assert call_kwargs["model"] == "gpt-6.2-astra"
        assert result.content == "4"
        assert result.model_name == "gpt-6.2-astra"
        assert result.metadata["endpoint"] == "responses"

    def test_extended_thinking_capabilities(self):
        """Thinking-mode support should be reflected via ModelCapabilities."""
        provider = OpenAIModelProvider("test-key")

        for alias in (
            "gpt-6.2-astra",
            "gpt-6.2-sol",
            "gpt-6-astra",
            "gpt-6-sol",
            "gpt-6-luna",
            "gpt6.2-astra",
            "gpt6.2-sol",
            "gpt6-luna",
        ):
            assert provider.get_capabilities(alias).supports_extended_thinking is True

        assert not provider.validate_model_name("invalid-model")
