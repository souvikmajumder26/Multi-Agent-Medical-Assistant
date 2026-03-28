"""Unit tests for the multi-provider LLM configuration system."""

import os
import unittest
from unittest.mock import patch, MagicMock


class TestCreateLlm(unittest.TestCase):
    """Tests for _create_llm factory function."""

    # ------------------------------------------------------------------
    # Azure (default) provider
    # ------------------------------------------------------------------

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "azure",
        "deployment_name": "test-deploy",
        "model_name": "gpt-4o",
        "azure_endpoint": "https://test.openai.azure.com",
        "openai_api_key": "az-key-123",
        "openai_api_version": "2024-02-01",
    }, clear=False)
    def test_azure_provider_returns_azure_chat(self):
        """Default azure provider should create AzureChatOpenAI."""
        import importlib
        import config as cfg
        importlib.reload(cfg)
        from langchain_openai import AzureChatOpenAI

        llm = cfg._create_llm(temperature=0.5)
        self.assertIsInstance(llm, AzureChatOpenAI)

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "azure",
        "deployment_name": "d",
        "model_name": "m",
        "azure_endpoint": "https://e",
        "openai_api_key": "k",
        "openai_api_version": "v",
    }, clear=False)
    def test_azure_preserves_temperature(self):
        """Azure provider should preserve the requested temperature."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        llm = cfg._create_llm(temperature=0.7)
        self.assertAlmostEqual(llm.temperature, 0.7)

    # ------------------------------------------------------------------
    # OpenAI provider
    # ------------------------------------------------------------------

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-test-key",
        "OPENAI_MODEL": "gpt-4o-mini",
    }, clear=False)
    def test_openai_provider_returns_chat_openai(self):
        """openai provider should create ChatOpenAI."""
        import importlib
        import config as cfg
        importlib.reload(cfg)
        from langchain_openai import ChatOpenAI

        llm = cfg._create_llm(temperature=0.3)
        self.assertIsInstance(llm, ChatOpenAI)
        self.assertEqual(llm.model_name, "gpt-4o-mini")

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-test",
    }, clear=False)
    def test_openai_default_model(self):
        """openai provider should default to gpt-4o."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        # Remove OPENAI_MODEL if set
        os.environ.pop("OPENAI_MODEL", None)
        llm = cfg._create_llm(temperature=0.3)
        self.assertEqual(llm.model_name, "gpt-4o")

    # ------------------------------------------------------------------
    # MiniMax provider
    # ------------------------------------------------------------------

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-test-key",
    }, clear=False)
    def test_minimax_provider_returns_chat_openai(self):
        """minimax provider should create ChatOpenAI with MiniMax base_url."""
        import importlib
        import config as cfg
        importlib.reload(cfg)
        from langchain_openai import ChatOpenAI

        llm = cfg._create_llm(temperature=0.5)
        self.assertIsInstance(llm, ChatOpenAI)
        self.assertIn("minimax", llm.openai_api_base.lower())

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-key",
    }, clear=False)
    def test_minimax_default_model(self):
        """minimax provider should default to MiniMax-M2.7."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        os.environ.pop("MINIMAX_MODEL", None)
        llm = cfg._create_llm(temperature=0.5)
        self.assertEqual(llm.model_name, "MiniMax-M2.7")

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-key",
        "MINIMAX_MODEL": "MiniMax-M2.7-highspeed",
    }, clear=False)
    def test_minimax_custom_model(self):
        """minimax provider should respect MINIMAX_MODEL env var."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        llm = cfg._create_llm(temperature=0.5)
        self.assertEqual(llm.model_name, "MiniMax-M2.7-highspeed")

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-key",
    }, clear=False)
    def test_minimax_temperature_clamped_zero(self):
        """MiniMax should clamp temperature=0.0 to 0.01."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        llm = cfg._create_llm(temperature=0.0)
        self.assertGreaterEqual(llm.temperature, 0.01)

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-key",
    }, clear=False)
    def test_minimax_temperature_clamped_high(self):
        """MiniMax should clamp temperature > 1.0 to 1.0."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        llm = cfg._create_llm(temperature=1.5)
        self.assertLessEqual(llm.temperature, 1.0)

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-key",
    }, clear=False)
    def test_minimax_temperature_valid_range_preserved(self):
        """MiniMax should preserve temperatures in valid range (0.0, 1.0]."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        llm = cfg._create_llm(temperature=0.5)
        self.assertAlmostEqual(llm.temperature, 0.5)

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-key",
    }, clear=False)
    def test_minimax_base_url(self):
        """MiniMax base URL should point to api.minimax.io."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        llm = cfg._create_llm(temperature=0.5)
        self.assertEqual(llm.openai_api_base, "https://api.minimax.io/v1")

    # ------------------------------------------------------------------
    # Provider env var case-insensitivity
    # ------------------------------------------------------------------

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "MiniMax",
        "MINIMAX_API_KEY": "mm-key",
    }, clear=False)
    def test_provider_case_insensitive(self):
        """LLM_PROVIDER should be case-insensitive."""
        import importlib
        import config as cfg
        importlib.reload(cfg)
        from langchain_openai import ChatOpenAI

        llm = cfg._create_llm(temperature=0.5)
        self.assertIsInstance(llm, ChatOpenAI)
        self.assertIn("minimax", llm.openai_api_base.lower())


class TestCreateEmbeddings(unittest.TestCase):
    """Tests for _create_embeddings factory function."""

    @patch.dict(os.environ, {
        "EMBEDDING_PROVIDER": "azure",
        "embedding_deployment_name": "emb-deploy",
        "embedding_model_name": "text-embedding-ada-002",
        "embedding_azure_endpoint": "https://emb.openai.azure.com",
        "embedding_openai_api_key": "emb-key",
        "embedding_openai_api_version": "2024-02-01",
    }, clear=False)
    def test_azure_embeddings_default(self):
        """Default azure should create AzureOpenAIEmbeddings."""
        import importlib
        import config as cfg
        importlib.reload(cfg)
        from langchain_openai import AzureOpenAIEmbeddings

        emb = cfg._create_embeddings()
        self.assertIsInstance(emb, AzureOpenAIEmbeddings)

    @patch.dict(os.environ, {
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-emb-test",
    }, clear=False)
    def test_openai_embeddings(self):
        """openai embedding provider should create OpenAIEmbeddings."""
        import importlib
        import config as cfg
        importlib.reload(cfg)
        from langchain_openai import OpenAIEmbeddings

        emb = cfg._create_embeddings()
        self.assertIsInstance(emb, OpenAIEmbeddings)

    @patch.dict(os.environ, {
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-emb-test",
        "OPENAI_EMBEDDING_MODEL": "text-embedding-3-large",
    }, clear=False)
    def test_openai_embeddings_custom_model(self):
        """openai embedding provider should respect OPENAI_EMBEDDING_MODEL."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        emb = cfg._create_embeddings()
        self.assertEqual(emb.model, "text-embedding-3-large")


class TestConfigClasses(unittest.TestCase):
    """Tests that Config classes use the factory functions correctly."""

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-key",
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-emb",
    }, clear=False)
    def test_all_configs_use_minimax_llm(self):
        """When LLM_PROVIDER=minimax, all config LLMs should use MiniMax."""
        import importlib
        import config as cfg
        importlib.reload(cfg)
        from langchain_openai import ChatOpenAI

        config = cfg.Config()
        # Check each config class that has an llm attribute
        for name, sub in [
            ("agent_decision", config.agent_decision),
            ("conversation", config.conversation),
            ("web_search", config.web_search),
            ("medical_cv", config.medical_cv),
        ]:
            self.assertIsInstance(sub.llm, ChatOpenAI, f"{name}.llm should be ChatOpenAI for MiniMax")
            self.assertIn("minimax", sub.llm.openai_api_base.lower(),
                          f"{name}.llm should use MiniMax API base")

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-key",
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-emb",
    }, clear=False)
    def test_rag_config_all_models_use_minimax(self):
        """RAG config has multiple LLM models - all should use MiniMax."""
        import importlib
        import config as cfg
        importlib.reload(cfg)
        from langchain_openai import ChatOpenAI

        rag = cfg.RAGConfig()
        for attr in ["llm", "summarizer_model", "chunker_model", "response_generator_model"]:
            model = getattr(rag, attr)
            self.assertIsInstance(model, ChatOpenAI, f"rag.{attr} should be ChatOpenAI for MiniMax")
            self.assertIn("minimax", model.openai_api_base.lower())

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-key",
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-emb",
    }, clear=False)
    def test_rag_config_embeddings_use_openai(self):
        """When EMBEDDING_PROVIDER=openai, RAG embeddings should use OpenAI."""
        import importlib
        import config as cfg
        importlib.reload(cfg)
        from langchain_openai import OpenAIEmbeddings

        rag = cfg.RAGConfig()
        self.assertIsInstance(rag.embedding_model, OpenAIEmbeddings)

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-key",
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-emb",
    }, clear=False)
    def test_minimax_rag_chunker_temperature_clamped(self):
        """RAG chunker uses temp=0.01 which should work with MiniMax."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        rag = cfg.RAGConfig()
        self.assertGreater(rag.chunker_model.temperature, 0.0,
                           "MiniMax chunker temp should be > 0.0")

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-key",
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-emb",
    }, clear=False)
    def test_config_temperatures_differ_per_role(self):
        """Different config classes should have different temperatures."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        config = cfg.Config()
        temps = {
            "agent_decision": config.agent_decision.llm.temperature,
            "conversation": config.conversation.llm.temperature,
            "web_search": config.web_search.llm.temperature,
        }
        # Conversation should be warmer than agent_decision
        self.assertGreater(temps["conversation"], temps["agent_decision"])

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "azure",
        "deployment_name": "d",
        "model_name": "m",
        "azure_endpoint": "https://e",
        "openai_api_key": "k",
        "openai_api_version": "v",
        "EMBEDDING_PROVIDER": "azure",
        "embedding_deployment_name": "ed",
        "embedding_model_name": "em",
        "embedding_azure_endpoint": "https://ee",
        "embedding_openai_api_key": "ek",
        "embedding_openai_api_version": "ev",
    }, clear=False)
    def test_default_azure_backward_compat(self):
        """Default config (azure) should produce AzureChatOpenAI instances."""
        import importlib
        import config as cfg
        importlib.reload(cfg)
        from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

        config = cfg.Config()
        self.assertIsInstance(config.agent_decision.llm, AzureChatOpenAI)
        self.assertIsInstance(config.rag.embedding_model, AzureOpenAIEmbeddings)


class TestProviderModuleVars(unittest.TestCase):
    """Tests for module-level provider variables."""

    @patch.dict(os.environ, {"LLM_PROVIDER": "minimax"}, clear=False)
    def test_llm_provider_minimax(self):
        import importlib
        import config as cfg
        importlib.reload(cfg)
        self.assertEqual(cfg.LLM_PROVIDER, "minimax")

    @patch.dict(os.environ, {}, clear=False)
    def test_llm_provider_default_azure(self):
        import importlib
        import config as cfg
        os.environ.pop("LLM_PROVIDER", None)
        importlib.reload(cfg)
        self.assertEqual(cfg.LLM_PROVIDER, "azure")

    @patch.dict(os.environ, {"EMBEDDING_PROVIDER": "openai"}, clear=False)
    def test_embedding_provider_openai(self):
        import importlib
        import config as cfg
        importlib.reload(cfg)
        self.assertEqual(cfg.EMBEDDING_PROVIDER, "openai")


if __name__ == "__main__":
    unittest.main()
