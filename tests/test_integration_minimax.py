"""Integration tests for MiniMax provider configuration.

These tests verify that the MiniMax provider can be configured end-to-end
and that the resulting LLM instances are wired correctly. They do NOT make
real API calls — they validate the configuration plumbing only.

To run a live smoke test against the MiniMax API, set MINIMAX_API_KEY in the
environment and run: pytest tests/test_integration_minimax.py -k live
"""

import os
import unittest
from unittest.mock import patch, MagicMock


class TestMiniMaxIntegrationConfig(unittest.TestCase):
    """Integration tests: full Config() with MiniMax provider."""

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-integration-key",
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-integration-key",
    }, clear=False)
    def test_full_config_minimax_llm_openai_embeddings(self):
        """Full Config() with MiniMax LLM + OpenAI embeddings should initialise."""
        import importlib
        import config as cfg
        importlib.reload(cfg)
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        config = cfg.Config()

        # All LLM instances should be ChatOpenAI pointing to MiniMax
        llm_attrs = [
            ("agent_decision.llm", config.agent_decision.llm),
            ("conversation.llm", config.conversation.llm),
            ("web_search.llm", config.web_search.llm),
            ("medical_cv.llm", config.medical_cv.llm),
            ("rag.llm", config.rag.llm),
            ("rag.summarizer_model", config.rag.summarizer_model),
            ("rag.chunker_model", config.rag.chunker_model),
            ("rag.response_generator_model", config.rag.response_generator_model),
        ]
        for name, llm in llm_attrs:
            self.assertIsInstance(llm, ChatOpenAI, f"{name} type check")
            self.assertEqual(llm.openai_api_base, "https://api.minimax.io/v1",
                             f"{name} base_url check")
            self.assertEqual(llm.model_name, "MiniMax-M2.7", f"{name} model check")

        # Embeddings should be OpenAI
        self.assertIsInstance(config.rag.embedding_model, OpenAIEmbeddings)

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-key",
        "MINIMAX_MODEL": "MiniMax-M2.7-highspeed",
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-key",
    }, clear=False)
    def test_minimax_custom_model_propagates(self):
        """MINIMAX_MODEL env var should propagate to all LLM instances."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        config = cfg.Config()
        for name, llm in [
            ("agent_decision", config.agent_decision.llm),
            ("conversation", config.conversation.llm),
            ("rag.llm", config.rag.llm),
        ]:
            self.assertEqual(llm.model_name, "MiniMax-M2.7-highspeed",
                             f"{name} should use MiniMax-M2.7-highspeed")

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "MINIMAX_API_KEY": "mm-key",
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-key",
    }, clear=False)
    def test_minimax_temperatures_clamped_across_config(self):
        """All MiniMax LLM instances should have temperature in (0.0, 1.0]."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        config = cfg.Config()
        llms = [
            ("agent_decision", config.agent_decision.llm),
            ("conversation", config.conversation.llm),
            ("web_search", config.web_search.llm),
            ("medical_cv", config.medical_cv.llm),
            ("rag.llm", config.rag.llm),
            ("rag.summarizer", config.rag.summarizer_model),
            ("rag.chunker", config.rag.chunker_model),
            ("rag.response_gen", config.rag.response_generator_model),
        ]
        for name, llm in llms:
            self.assertGreater(llm.temperature, 0.0,
                               f"{name}: temperature must be > 0.0 for MiniMax")
            self.assertLessEqual(llm.temperature, 1.0,
                                 f"{name}: temperature must be <= 1.0 for MiniMax")


@unittest.skipUnless(
    os.getenv("MINIMAX_API_KEY"),
    "Set MINIMAX_API_KEY to run live MiniMax integration tests"
)
class TestMiniMaxLiveSmoke(unittest.TestCase):
    """Live smoke tests — require a valid MINIMAX_API_KEY."""

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", "sk-placeholder"),
    }, clear=False)
    def test_live_minimax_invoke(self):
        """Send a trivial prompt to MiniMax and verify we get a response."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        llm = cfg._create_llm(temperature=0.5)
        response = llm.invoke("Say 'hello' and nothing else.")
        self.assertIsNotNone(response)
        self.assertTrue(len(response.content) > 0)

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", "sk-placeholder"),
    }, clear=False)
    def test_live_minimax_json_output(self):
        """MiniMax should handle JSON-structured prompts (used in agent_decision)."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        llm = cfg._create_llm(temperature=0.3)
        prompt = (
            'Respond with valid JSON only: {"status": "ok", "message": "hello"}'
        )
        response = llm.invoke(prompt)
        self.assertIn("ok", response.content.lower())

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "minimax",
        "EMBEDDING_PROVIDER": "openai",
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", "sk-placeholder"),
    }, clear=False)
    def test_live_minimax_medical_query(self):
        """MiniMax should handle a simple medical knowledge query."""
        import importlib
        import config as cfg
        importlib.reload(cfg)

        llm = cfg._create_llm(temperature=0.3)
        response = llm.invoke("What is the normal range for human body temperature? Answer in one sentence.")
        self.assertIsNotNone(response)
        self.assertTrue(len(response.content) > 10)


if __name__ == "__main__":
    unittest.main()
