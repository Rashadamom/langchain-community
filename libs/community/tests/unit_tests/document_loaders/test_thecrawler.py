"""Test TheCrawlerLoader."""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from langchain_community.document_loaders import TheCrawlerLoader


def _crawl_response() -> dict:
    return {
        "ok": True,
        "items": [
            {
                "url": "https://example.com",
                "title": "Example",
                "description": "Example description",
                "markdown": "# Example\n\nHello world",
                "status": "success",
                "errorType": None,
                "statusCode": 200,
            },
            {
                "url": "https://example.org",
                "title": "Example Org",
                "description": None,
                "markdown": "# Org\n\nSecond page",
                "status": "success",
                "errorType": None,
                "statusCode": 200,
            },
        ],
        "successCount": 2,
        "errorCount": 0,
        "creditsCharged": 2,
        "balance": 998,
    }


def _extract_response() -> dict:
    return {
        "ok": True,
        "results": [
            {
                "url": "https://shop.example.com/p/1",
                "status": "success",
                "data": {"name": "Widget", "price": 9.99},
                "errorType": None,
            }
        ],
        "successCount": 1,
        "errorCount": 0,
        "creditsCharged": 4,
        "balance": 994,
    }


class TestTheCrawlerLoader:
    """Test TheCrawlerLoader."""

    def test_invalid_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid mode"):
            TheCrawlerLoader(urls=["https://example.com"], mode="invalid", api_key="x")  # type: ignore[arg-type]

    def test_crawl_requires_seed(self) -> None:
        with pytest.raises(ValueError, match="crawl mode requires"):
            TheCrawlerLoader(api_key="x")

    def test_extract_requires_urls(self) -> None:
        with pytest.raises(ValueError, match="extract mode requires urls"):
            TheCrawlerLoader(
                mode="extract",
                api_key="x",
                extract_prompt="x",
                llm_base_url="https://example.com/v1/chat/completions",
                llm_model="m",
            )

    def test_extract_requires_schema_or_prompt(self) -> None:
        with pytest.raises(ValueError, match="extract_json_schema or extract_prompt"):
            TheCrawlerLoader(
                urls=["https://example.com"],
                mode="extract",
                api_key="x",
                llm_base_url="https://example.com/v1/chat/completions",
                llm_model="m",
            )

    def test_extract_requires_llm_config(self) -> None:
        with pytest.raises(ValueError, match="llm_base_url and llm_model"):
            TheCrawlerLoader(
                urls=["https://example.com"],
                mode="extract",
                api_key="x",
                extract_prompt="x",
            )

    @patch("langchain_community.document_loaders.thecrawler.requests.post")
    def test_crawl_mode_yields_documents(self, mock_post: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.ok = True
        mock_response.status_code = 200
        mock_response.json.return_value = _crawl_response()
        mock_post.return_value = mock_response

        loader = TheCrawlerLoader(
            urls=["https://example.com", "https://example.org"],
            api_key="mai_live_test",
        )
        docs = list(loader.lazy_load())

        assert len(docs) == 2
        assert isinstance(docs[0], Document)
        assert docs[0].page_content == "# Example\n\nHello world"
        assert docs[0].metadata["url"] == "https://example.com"
        assert docs[0].metadata["title"] == "Example"
        # markdown must not be duplicated into metadata
        assert "markdown" not in docs[0].metadata

        # Verify the HTTP request shape
        call_args = mock_post.call_args
        assert call_args.args[0] == "https://www.miaibot.ai/api/v1/crawl"
        assert call_args.kwargs["headers"]["Authorization"] == "Bearer mai_live_test"
        body = call_args.kwargs["json"]
        assert body["urls"] == ["https://example.com", "https://example.org"]

    @patch("langchain_community.document_loaders.thecrawler.requests.post")
    def test_extract_mode_yields_structured_data(self, mock_post: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.ok = True
        mock_response.status_code = 200
        mock_response.json.return_value = _extract_response()
        mock_post.return_value = mock_response

        loader = TheCrawlerLoader(
            urls=["https://shop.example.com/p/1"],
            mode="extract",
            api_key="mai_live_test",
            extract_json_schema={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            llm_base_url="https://api.openai.com/v1/chat/completions",
            llm_model="gpt-4o-mini",
        )
        docs = list(loader.lazy_load())

        assert len(docs) == 1
        assert isinstance(docs[0], Document)
        # Structured data is JSON-stringified into page_content
        assert "Widget" in docs[0].page_content
        assert docs[0].metadata["url"] == "https://shop.example.com/p/1"
        assert docs[0].metadata["data"] == {"name": "Widget", "price": 9.99}

        call_args = mock_post.call_args
        assert call_args.args[0] == "https://www.miaibot.ai/api/v1/extract"
        body = call_args.kwargs["json"]
        assert body["urls"] == ["https://shop.example.com/p/1"]
        assert body["extractJsonSchema"]["properties"]["name"]["type"] == "string"
        assert body["llmBaseUrl"] == "https://api.openai.com/v1/chat/completions"
        assert body["llmModel"] == "gpt-4o-mini"

    @patch("langchain_community.document_loaders.thecrawler.requests.post")
    def test_error_response_raises(self, mock_post: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.ok = False
        mock_response.status_code = 402
        mock_response.text = "{}"
        mock_response.json.return_value = {
            "error": "Insufficient credits",
            "balance": 0,
        }
        mock_post.return_value = mock_response

        loader = TheCrawlerLoader(urls=["https://example.com"], api_key="mai_live_test")
        with pytest.raises(RuntimeError, match="Insufficient credits"):
            list(loader.lazy_load())

    @patch("langchain_community.document_loaders.thecrawler.requests.post")
    def test_extra_params_forwarded(self, mock_post: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.ok = True
        mock_response.status_code = 200
        mock_response.json.return_value = _crawl_response()
        mock_post.return_value = mock_response

        loader = TheCrawlerLoader(
            urls=["https://example.com"],
            api_key="mai_live_test",
            extra_params={
                "extractMarkdown": True,
                "stripBoilerplate": True,
                "chunkSize": 1200,
            },
        )
        list(loader.lazy_load())

        body = mock_post.call_args.kwargs["json"]
        assert body["extractMarkdown"] is True
        assert body["stripBoilerplate"] is True
        assert body["chunkSize"] == 1200

    @patch("langchain_community.document_loaders.thecrawler.requests.post")
    def test_sitemap_seed(self, mock_post: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.ok = True
        mock_response.status_code = 200
        mock_response.json.return_value = {"ok": True, "items": []}
        mock_post.return_value = mock_response

        loader = TheCrawlerLoader(
            sitemap_url="https://example.com/sitemap.xml",
            api_key="mai_live_test",
        )
        list(loader.lazy_load())

        body = mock_post.call_args.kwargs["json"]
        assert body["sitemapUrl"] == "https://example.com/sitemap.xml"
        assert "urls" not in body

    def test_api_key_from_env(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("THECRAWLER_API_KEY", "mai_live_from_env")
        loader = TheCrawlerLoader(urls=["https://example.com"])
        assert loader.api_key == "mai_live_from_env"

    def test_custom_api_url(self) -> None:
        loader = TheCrawlerLoader(
            urls=["https://example.com"],
            api_key="x",
            api_url="https://custom.example.com/",
        )
        # trailing slash stripped
        assert loader.api_url == "https://custom.example.com"
