"""TheCrawler document loader.

Wraps the hosted TheCrawler REST API at ``https://www.miaibot.ai`` to fetch
URLs, sitemaps, or Google search results and return them as ``Document``
objects with boilerplate-stripped markdown as ``page_content`` and the rich
``PageData`` payload as ``metadata``.
"""

from typing import Any, Iterator, List, Literal, Optional

import requests
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_core.utils import get_from_env

DEFAULT_API_URL = "https://www.miaibot.ai"
DEFAULT_TIMEOUT_SECS = 120


class TheCrawlerLoader(BaseLoader):
    """Load web pages as ``Document`` objects using the hosted TheCrawler API.

    TheCrawler is an AGPL-3.0 web scraper and LLM-powered structured extractor.
    This loader calls the hosted REST API at ``https://www.miaibot.ai`` which
    proxies to the underlying engine. Per page, the API returns
    boilerplate-stripped markdown, headings, links, JSON-LD, microdata,
    commerce data, forms, detected analytics trackers, and structured error
    fields (``errorType``, ``errorRetryable``) suitable for programmatic
    retry logic. PDF and DOCX URLs are auto-detected and parsed.

    Setup:
        Sign up at https://www.miaibot.ai to obtain an API key of the form
        ``mai_live_<32-hex>``. Then either pass it via ``api_key`` or set the
        ``THECRAWLER_API_KEY`` environment variable.

        .. code-block:: bash

            pip install -U langchain-community
            export THECRAWLER_API_KEY="mai_live_..."

    Instantiate:
        .. code-block:: python

            from langchain_community.document_loaders import TheCrawlerLoader

            loader = TheCrawlerLoader(
                urls=["https://example.com", "https://example.org"],
                mode="crawl",
                # extra_params={"extractMarkdown": True, "stripBoilerplate": True},
            )

    Load:
        .. code-block:: python

            docs = loader.load()
            print(docs[0].page_content[:200])
            print(docs[0].metadata)

    Lazy load:
        .. code-block:: python

            for doc in loader.lazy_load():
                ...

    Structured extraction:
        Pass ``mode="extract"`` together with ``extract_json_schema`` (a JSON
        Schema dict) and an OpenAI-compatible ``llm_base_url`` plus
        ``llm_model``. The remote LLM endpoint must be reachable from the
        hosted infrastructure (private LAN URLs will not work).

        .. code-block:: python

            loader = TheCrawlerLoader(
                urls=["https://shop.example.com/products/123"],
                mode="extract",
                extract_json_schema={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "price": {"type": "number"},
                    },
                    "required": ["name"],
                },
                llm_base_url="https://api.openai.com/v1/chat/completions",
                llm_model="gpt-4o-mini",
            )
            docs = loader.load()
            print(docs[0].metadata["data"])
    """

    def __init__(
        self,
        urls: Optional[List[str]] = None,
        *,
        search_query: Optional[str] = None,
        sitemap_url: Optional[str] = None,
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        mode: Literal["crawl", "extract"] = "crawl",
        extract_json_schema: Optional[dict] = None,
        extract_prompt: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        llm_model: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        timeout_secs: int = DEFAULT_TIMEOUT_SECS,
        extra_params: Optional[dict] = None,
    ) -> None:
        """Initialize the loader.

        Args:
            urls: List of URLs to crawl. Required for ``crawl`` mode unless
                ``search_query`` or ``sitemap_url`` is provided. Required for
                ``extract`` mode.
            search_query: Run a Google search and crawl the top results.
                Only valid in ``crawl`` mode. Mutually exclusive seed type.
            sitemap_url: URL of a ``sitemap.xml`` (or sitemap index) to expand
                and crawl. Only valid in ``crawl`` mode.
            api_key: TheCrawler API key (format ``mai_live_<32-hex>``). Falls
                back to the ``THECRAWLER_API_KEY`` environment variable.
            api_url: Base URL of the API. Defaults to
                ``https://www.miaibot.ai``. Falls back to the
                ``THECRAWLER_API_URL`` environment variable when set.
            mode: ``"crawl"`` for plain crawl or ``"extract"`` for
                LLM-powered structured extraction.
            extract_json_schema: JSON Schema (as a dict) describing the
                output to extract. Used in ``extract`` mode.
            extract_prompt: Natural-language extraction prompt. Used in
                ``extract`` mode. Either ``extract_json_schema`` or
                ``extract_prompt`` (or both) must be provided.
            llm_base_url: OpenAI-compatible chat-completions endpoint used
                by ``extract`` mode (for example
                ``https://api.openai.com/v1/chat/completions``).
            llm_model: Model name string for the LLM endpoint.
            llm_api_key: Optional bearer token forwarded to the LLM endpoint.
            timeout_secs: HTTP request timeout in seconds. Default is 120.
            extra_params: Additional crawl options forwarded as-is to the
                API body (for example ``{"usePlaywright": True,
                "maxPages": 20}``).

        Raises:
            ValueError: If required arguments for the chosen mode are missing
                or if both ``urls`` and a search/sitemap seed are supplied.
        """
        if mode not in ("crawl", "extract"):
            msg = f"Invalid mode '{mode}'. Allowed: 'crawl', 'extract'."
            raise ValueError(msg)

        seed_count = sum(1 for s in (urls, search_query, sitemap_url) if s)
        if mode == "crawl" and seed_count == 0:
            msg = "crawl mode requires one of: urls, search_query, sitemap_url."
            raise ValueError(msg)
        if mode == "crawl" and seed_count > 1:
            msg = "Provide only one of urls, search_query, or sitemap_url per call."
            raise ValueError(msg)
        if mode == "extract" and not urls:
            msg = "extract mode requires urls."
            raise ValueError(msg)
        if mode == "extract" and not (extract_json_schema or extract_prompt):
            msg = "extract mode requires extract_json_schema or extract_prompt."
            raise ValueError(msg)
        if mode == "extract" and not (llm_base_url and llm_model):
            msg = "extract mode requires llm_base_url and llm_model."
            raise ValueError(msg)

        self.api_key = api_key or get_from_env("api_key", "THECRAWLER_API_KEY")
        self.api_url = (
            api_url
            or get_from_env("api_url", "THECRAWLER_API_URL", default=DEFAULT_API_URL)
        ).rstrip("/")
        self.urls = urls
        self.search_query = search_query
        self.sitemap_url = sitemap_url
        self.mode = mode
        self.extract_json_schema = extract_json_schema
        self.extract_prompt = extract_prompt
        self.llm_base_url = llm_base_url
        self.llm_model = llm_model
        self.llm_api_key = llm_api_key
        self.timeout_secs = timeout_secs
        self.extra_params = extra_params or {}

    def _build_body(self) -> dict:
        body: dict = dict(self.extra_params)
        if self.urls:
            body["urls"] = list(self.urls)
        if self.search_query:
            body["searchQuery"] = self.search_query
        if self.sitemap_url:
            body["sitemapUrl"] = self.sitemap_url
        if self.mode == "extract":
            if self.extract_json_schema is not None:
                body["extractJsonSchema"] = self.extract_json_schema
            if self.extract_prompt is not None:
                body["extractPrompt"] = self.extract_prompt
            body["llmBaseUrl"] = self.llm_base_url
            body["llmModel"] = self.llm_model
            if self.llm_api_key is not None:
                body["llmApiKey"] = self.llm_api_key
        return body

    def _post(self, path: str, body: dict) -> dict:
        url = f"{self.api_url}{path}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "langchain-community/thecrawler-loader",
        }
        response = requests.post(
            url, headers=headers, json=body, timeout=self.timeout_secs
        )
        try:
            payload = response.json()
        except ValueError as exc:
            msg = (
                f"TheCrawler API returned non-JSON response "
                f"(status {response.status_code})."
            )
            raise RuntimeError(msg) from exc
        if not response.ok:
            err = payload.get("error") if isinstance(payload, dict) else None
            msg = (
                f"TheCrawler API error (status {response.status_code}): "
                f"{err or response.text[:200]}"
            )
            raise RuntimeError(msg)
        return payload

    @staticmethod
    def _item_to_document(item: Any, mode: str) -> Optional[Document]:
        if not isinstance(item, dict):
            return None
        # Both crawl items (PageData) and extract items share these top-level
        # fields. For extract, the parsed structured object is in `data`; for
        # crawl, `markdown` holds the boilerplate-stripped markdown.
        if mode == "extract":
            data = item.get("data")
            if data is None:
                # Fall back to markdown when the LLM phase failed but the
                # crawl phase produced text.
                page_content = item.get("markdown") or ""
            elif isinstance(data, str):
                page_content = data
            else:
                # Stringify dict / list payloads so they fit Document.
                import json

                page_content = json.dumps(data, ensure_ascii=False)
        else:
            page_content = item.get("markdown") or item.get("text") or ""

        if not page_content:
            return None

        # Build a flat metadata dict, dropping the bulky `markdown` /
        # `text` fields that are already in page_content.
        metadata = {
            k: v
            for k, v in item.items()
            if k not in ("markdown", "text") and v is not None
        }
        return Document(page_content=page_content, metadata=metadata)

    def lazy_load(self) -> Iterator[Document]:
        """Call the API once and yield one ``Document`` per returned item."""
        body = self._build_body()
        if self.mode == "crawl":
            payload = self._post("/api/v1/crawl", body)
            items = payload.get("items", []) if isinstance(payload, dict) else []
        else:
            payload = self._post("/api/v1/extract", body)
            items = payload.get("results", []) if isinstance(payload, dict) else []

        if not isinstance(items, list):
            return

        for item in items:
            doc = self._item_to_document(item, self.mode)
            if doc is not None:
                yield doc
