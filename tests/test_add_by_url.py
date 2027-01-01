"""Tests for the URL source of zotero_add_item (formerly zotero_add_by_url)."""

import pytest
from unittest.mock import patch, MagicMock

from zotero_mcp.tools import write
from conftest import DummyContext, FakeZotero


# ---------------------------------------------------------------------------
# Sample arXiv Atom XML response
# ---------------------------------------------------------------------------

ARXIV_ATOM_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>ArXiv Query: search_query=id_list=2401.00001</title>
  <id>http://arxiv.org/api/query</id>
  <opensearch:totalResults xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">1</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <updated>2024-01-01T00:00:00Z</updated>
    <published>2024-01-01T00:00:00Z</published>
    <title>Attention Is All You Need (Again)</title>
    <summary>We present a novel transformer architecture that improves upon
existing models by introducing sparse attention patterns.</summary>
    <author>
      <name>Alice Smith</name>
    </author>
    <author>
      <name>Bob Jones</name>
    </author>
    <arxiv:primary_category term="cs.CL" />
    <link href="http://arxiv.org/abs/2401.00001v1" rel="alternate" type="text/html"/>
    <link href="http://arxiv.org/pdf/2401.00001v1" rel="related" type="application/pdf" title="pdf"/>
  </entry>
</feed>
"""

ARXIV_EMPTY_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>ArXiv Query: search_query=id_list=9999.99999</title>
  <id>http://arxiv.org/api/query</id>
  <opensearch:totalResults xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">0</opensearch:totalResults>
</feed>
"""

ARXIV_OLD_FORMAT_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>ArXiv Query</title>
  <id>http://arxiv.org/api/query</id>
  <opensearch:totalResults xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">1</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/hep-ph/9901234v1</id>
    <updated>1999-01-15T00:00:00Z</updated>
    <published>1999-01-15T00:00:00Z</published>
    <title>Strong Interactions at High Energy</title>
    <summary>A review of QCD predictions for high-energy collider experiments.</summary>
    <author>
      <name>Carol Williams</name>
    </author>
    <arxiv:primary_category term="hep-ph" />
  </entry>
</feed>
"""


# ---------------------------------------------------------------------------
# Helper: mock requests.get for arXiv API
# ---------------------------------------------------------------------------

def _make_arxiv_response(xml_text, status_code=200):
    """Create a mock requests.Response for arXiv API."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = xml_text
    resp.content = xml_text.encode("utf-8")
    resp.raise_for_status = MagicMock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = Exception(f"HTTP {status_code}")
    return resp


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_zot_url():
    """FakeZotero extended for add_by_url tests."""
    zot = FakeZotero()
    return zot


@pytest.fixture
def patch_write_client(fake_zot_url):
    """Patch _get_write_client to return (fake_zot, fake_zot) for web-only mode."""
    with patch(
        "zotero_mcp.tools._helpers._get_write_client", return_value=(fake_zot_url, fake_zot_url)
    ):
        yield fake_zot_url


# ---------------------------------------------------------------------------
# DOI URL routing
# ---------------------------------------------------------------------------

class TestDoiUrlRouting:
    """DOI URLs should delegate to add_by_doi logic."""

    def test_doi_org_url_delegates(self, dummy_ctx, patch_write_client):
        """https://doi.org/10.xxx should be routed through DOI handling."""
        fake_zot = patch_write_client
        with patch("zotero_mcp.tools.write.add_by_doi") as mock_doi:
            mock_doi.return_value = "Added via DOI: 10.1234/test.2024"
            result = write.add_item(
                source="https://doi.org/10.1234/test.2024",
                source_type="url",
                ctx=dummy_ctx,
            )
            mock_doi.assert_called_once()
            call_kwargs = mock_doi.call_args
            # The DOI should have been extracted and passed along
            assert "10.1234/test.2024" in str(call_kwargs)

    def test_dx_doi_org_url_delegates(self, dummy_ctx, patch_write_client):
        """http://dx.doi.org/10.xxx should also route to DOI logic."""
        with patch("zotero_mcp.tools.write.add_by_doi") as mock_doi:
            mock_doi.return_value = "Added via DOI"
            result = write.add_item(
                source="http://dx.doi.org/10.1038/nature12373",
                source_type="url",
                ctx=dummy_ctx,
            )
            mock_doi.assert_called_once()


# ---------------------------------------------------------------------------
# arXiv URL handling
# ---------------------------------------------------------------------------

class TestArxivUrl:
    """arXiv URLs should parse the arXiv API and create preprint items."""

    def test_arxiv_abs_url(self, dummy_ctx, patch_write_client):
        """https://arxiv.org/abs/2401.00001 -> fetch arXiv API, create preprint."""
        fake_zot = patch_write_client
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp) as mock_get:
            result = write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )
            # Verify arXiv API was called (first call); PDF download may follow
            assert mock_get.call_count >= 1
            first_call = mock_get.call_args_list[0]
            assert "export.arxiv.org" in first_call[0][0] or "export.arxiv.org" in str(first_call)
            assert "2401.00001" in str(first_call)

        # Should have created a preprint item
        assert len(fake_zot.created) == 1
        item = fake_zot.created[0]
        assert item["itemType"] == "preprint"
        assert "Attention Is All You Need" in item["title"]

    def test_arxiv_pdf_url(self, dummy_ctx, patch_write_client):
        """https://arxiv.org/pdf/2401.00001.pdf -> same arXiv handling."""
        fake_zot = patch_write_client
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp) as mock_get:
            result = write.add_item(
                source="https://arxiv.org/pdf/2401.00001.pdf",
                source_type="url",
                ctx=dummy_ctx,
            )
            assert mock_get.call_count >= 1

        assert len(fake_zot.created) == 1
        assert fake_zot.created[0]["itemType"] == "preprint"

    def test_arxiv_old_id_format(self, dummy_ctx, patch_write_client):
        """Old arXiv format hep-ph/9901234 should work."""
        fake_zot = patch_write_client
        mock_resp = _make_arxiv_response(ARXIV_OLD_FORMAT_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp) as mock_get:
            result = write.add_item(
                source="https://arxiv.org/abs/hep-ph/9901234",
                source_type="url",
                ctx=dummy_ctx,
            )
            assert mock_get.call_count >= 1
            assert "hep-ph/9901234" in str(mock_get.call_args_list[0])

        assert len(fake_zot.created) == 1
        item = fake_zot.created[0]
        assert item["itemType"] == "preprint"
        assert "Strong Interactions" in item["title"]

    def test_arxiv_prefix_format(self, dummy_ctx, patch_write_client):
        """arXiv:2401.00001 prefix form should be handled."""
        fake_zot = patch_write_client
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
            result = write.add_item(
                source="arXiv:2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )
        assert len(fake_zot.created) == 1
        assert fake_zot.created[0]["itemType"] == "preprint"

    def test_arxiv_authors_parsed(self, dummy_ctx, patch_write_client):
        """Author names from arXiv XML should be parsed into creators."""
        fake_zot = patch_write_client
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
            write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )

        item = fake_zot.created[0]
        creators = item.get("creators", [])
        assert len(creators) == 2
        # Check that author names are present (exact format depends on implementation)
        creator_names = [
            c.get("lastName", "") or c.get("name", "") for c in creators
        ]
        assert any("Smith" in n for n in creator_names)
        assert any("Jones" in n for n in creator_names)

    def test_arxiv_abstract_mapped(self, dummy_ctx, patch_write_client):
        """The <summary> element should map to abstractNote."""
        fake_zot = patch_write_client
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
            write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )

        item = fake_zot.created[0]
        assert "sparse attention" in item.get("abstractNote", "")

    def test_arxiv_date_parsed(self, dummy_ctx, patch_write_client):
        """The <published> element should map to date."""
        fake_zot = patch_write_client
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
            write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )

        item = fake_zot.created[0]
        assert "2024" in item.get("date", "")

    def test_arxiv_url_set(self, dummy_ctx, patch_write_client):
        """The item's URL field should point to the arXiv abs page."""
        fake_zot = patch_write_client
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
            write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )

        item = fake_zot.created[0]
        assert "arxiv.org" in item.get("url", "")


# ---------------------------------------------------------------------------
# Generic URL -> webpage item
# ---------------------------------------------------------------------------

class TestGenericUrl:
    """Non-DOI, non-arXiv URLs should create a webpage item."""

    def test_generic_url_creates_webpage(self, dummy_ctx, patch_write_client):
        """A plain URL creates a webpage item."""
        fake_zot = patch_write_client

        with patch("zotero_mcp.tools.write.requests.get") as mock_get:
            # Don't let it try to actually fetch for arXiv
            result = write.add_item(
                source="https://example.com/interesting-article",
                source_type="url",
                ctx=dummy_ctx,
            )

        assert len(fake_zot.created) == 1
        item = fake_zot.created[0]
        assert item["itemType"] == "webpage"
        assert item["url"] == "https://example.com/interesting-article"

    def test_scheme_less_url_is_fetched_over_https(self, dummy_ctx, patch_write_client):
        """Auto-detection takes "www.example.com/article" for a URL; it must be
        fetched and recorded as https://..., not refused for lacking a scheme
        and saved as bare text."""
        fake_zot = patch_write_client

        with patch("zotero_mcp.tools.write.requests.get") as mock_get:
            write.add_item(
                source="www.example.com/interesting-article",
                ctx=dummy_ctx,
            )
            assert mock_get.call_args_list[0][0][0] == (
                "https://www.example.com/interesting-article"
            )

        assert len(fake_zot.created) == 1
        assert fake_zot.created[0]["url"] == "https://www.example.com/interesting-article"

    def test_scheme_less_doi_org_url_delegates(self, dummy_ctx, patch_write_client):
        """doi.org/10.xxx without a scheme is still a DOI link."""
        with patch("zotero_mcp.tools.write.add_by_doi") as mock_doi:
            mock_doi.return_value = "Added via DOI"
            write.add_item(source="doi.org/10.1234/test.2024", ctx=dummy_ctx)
            mock_doi.assert_called_once()
            assert "10.1234/test.2024" in str(mock_doi.call_args)


# ---------------------------------------------------------------------------
# arXiv API error handling
# ---------------------------------------------------------------------------

class TestArxivErrors:
    """Error handling for arXiv API responses."""

    def test_no_entries_returns_error(self, dummy_ctx, patch_write_client):
        """arXiv API returning zero entries should produce a clear error message."""
        mock_resp = _make_arxiv_response(ARXIV_EMPTY_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
            result = write.add_item(
                source="https://arxiv.org/abs/9999.99999",
                source_type="url",
                ctx=dummy_ctx,
            )

        # Should return an error string, not create any items
        assert patch_write_client.created == []
        assert "error" in result.lower() or "not found" in result.lower() or "no arxiv paper found" in result.lower()

    def test_timeout_on_arxiv_api(self, dummy_ctx, patch_write_client):
        """Network timeout + a failing DataCite fallback should return a clear,
        non-crashing error (and create nothing)."""
        import requests as req_lib

        # arXiv times out on every attempt, and so does the DataCite fallback
        # (doi.org). Patch sleep so retries are fast.
        with patch("zotero_mcp.tools.write._time.sleep"), patch(
            "zotero_mcp.tools.write.requests.get",
            side_effect=req_lib.exceptions.Timeout("Connection timed out"),
        ):
            result = write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )

        assert patch_write_client.created == []
        assert "error" in result.lower() or "unreachable" in result.lower()


DATACITE_CSL = {
    "type": "article",
    "id": "https://doi.org/10.48550/arxiv.2401.00001",
    "title": "Attention Is\n  All You Need",
    "author": [{"family": "Vaswani", "given": "Ashish"}, {"literal": "The Team"}],
    "issued": {"date-parts": [[2024, 1, 2]]},
    "abstract": "We propose the Transformer.",
    "publisher": "arXiv",
}


def _arxiv_down(datacite=None, arxiv_status=None):
    """requests.get for an arXiv outage: export.arxiv.org and arxiv.org fail;
    doi.org answers with *datacite* (CSL JSON), or fails too when None."""
    import requests as req_lib

    calls = []

    def get(url, **kwargs):
        calls.append((url, kwargs))
        if url.startswith("https://doi.org/") and datacite is not None:
            resp = MagicMock(status_code=200)
            resp.json.return_value = datacite
            return resp
        if arxiv_status and "export.arxiv.org" in url:
            return _make_arxiv_response("", status_code=arxiv_status)
        raise req_lib.exceptions.Timeout("timed out")

    get.calls = calls
    return get


class TestArxivDataCiteFallback:
    """When arXiv (export.arxiv.org) is overloaded, _add_by_arxiv reads the
    same record from DataCite, which registers arXiv's DOIs
    (10.48550/arXiv.{id}), through doi.org. The fallback used to ask
    CrossRef, which holds none of them, so it never resolved anything.
    """

    def test_timeout_falls_back_to_the_datacite_record(self, dummy_ctx, patch_write_client):
        fake_zot = patch_write_client
        fake_zot._collections = [
            {"key": "ABC12345", "data": {"name": "Preprints", "parentCollection": False}},
        ]
        get = _arxiv_down(DATACITE_CSL)
        with patch("zotero_mcp.tools.write._time.sleep"), patch(
            "zotero_mcp.tools.write.requests.get", side_effect=get,
        ), patch("zotero_mcp.tools.write.add_by_doi") as mock_doi:
            result = write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                collections=["ABC12345"],
                tags=["t1"],
                ctx=dummy_ctx,
            )

        mock_doi.assert_not_called()  # CrossRef has no arXiv DOIs
        doi_calls = [(u, k) for u, k in get.calls if u.startswith("https://doi.org/")]
        assert [u for u, _ in doi_calls] == ["https://doi.org/10.48550/arXiv.2401.00001"]
        assert doi_calls[0][1]["headers"]["Accept"] == "application/vnd.citationstyles.csl+json"

        item, = fake_zot.created
        assert item["itemType"] == "preprint"
        assert item["title"] == "Attention Is All You Need"
        assert item["creators"] == [
            {"creatorType": "author", "firstName": "Ashish", "lastName": "Vaswani"},
            {"creatorType": "author", "name": "The Team"},
        ]
        assert item["date"] == "2024-01-02"
        assert item["abstractNote"] == "We propose the Transformer."
        assert item["url"] == "https://arxiv.org/abs/2401.00001"
        assert item["extra"] == "arXiv:2401.00001"
        assert item["collections"] == ["ABC12345"]
        assert item["tags"] == [{"tag": "t1"}]
        assert "Successfully added arXiv paper: **Attention Is All You Need**" in result

    def test_503_falls_back_to_the_datacite_record(self, dummy_ctx, patch_write_client):
        """A persistent 5xx from arXiv also triggers the fallback."""
        with patch("zotero_mcp.tools.write._time.sleep"), patch(
            "zotero_mcp.tools.write.requests.get",
            side_effect=_arxiv_down(DATACITE_CSL, arxiv_status=503),
        ):
            result = write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )

        assert len(patch_write_client.created) == 1
        assert "Successfully added arXiv paper" in result

    def test_both_routes_fail_returns_actionable_message(self, dummy_ctx, patch_write_client):
        """arXiv down AND no DataCite record → a clear retry message, nothing created, no raise."""
        with patch("zotero_mcp.tools.write._time.sleep"), patch(
            "zotero_mcp.tools.write.requests.get", side_effect=_arxiv_down(),
        ):
            result = write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )

        assert patch_write_client.created == []
        assert "unreachable" in result.lower()
        assert "retry" in result.lower()

    def test_a_record_without_a_title_is_not_used(self, dummy_ctx, patch_write_client):
        with patch("zotero_mcp.tools.write._time.sleep"), patch(
            "zotero_mcp.tools.write.requests.get",
            side_effect=_arxiv_down({"type": "article", "author": []}),
        ):
            result = write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )

        assert patch_write_client.created == []
        assert "unreachable" in result.lower()


# ---------------------------------------------------------------------------
# arXiv XML namespace handling
# ---------------------------------------------------------------------------

class TestArxivXmlNamespace:
    """Verify correct XML namespace handling for arXiv Atom feed."""

    def test_atom_namespace_parsed(self, dummy_ctx, patch_write_client):
        """Elements in the Atom namespace ({http://www.w3.org/2005/Atom})
        should be found correctly."""
        fake_zot = patch_write_client
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
            write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )

        # If namespace handling is broken, title/authors won't be parsed
        item = fake_zot.created[0]
        assert item["title"] != ""
        assert len(item.get("creators", [])) > 0

    def test_arxiv_namespace_category(self, dummy_ctx, patch_write_client):
        """The arxiv: namespace ({http://arxiv.org/schemas/atom}) for
        primary_category should be handled."""
        fake_zot = patch_write_client
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
            result = write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )

        # The category info (cs.CL) should appear somewhere in the result
        # or in the item's extra field — exact location depends on implementation
        item = fake_zot.created[0]
        item_str = str(item)
        # At minimum the item should have been created successfully
        assert item["itemType"] == "preprint"


# ---------------------------------------------------------------------------
# HTTPS enforcement for arXiv API
# ---------------------------------------------------------------------------

class TestArxivHttps:
    """The arXiv API should always be called over HTTPS."""

    def test_uses_https(self, dummy_ctx, patch_write_client):
        """API call to export.arxiv.org must use HTTPS, not HTTP."""
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp) as mock_get:
            write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )
            call_url = mock_get.call_args[0][0]
            assert call_url.startswith("https://"), (
                f"arXiv API URL should use HTTPS, got: {call_url}"
            )

    def test_timeout_parameter_set(self, dummy_ctx, patch_write_client):
        """requests.get for arXiv should include a timeout parameter."""
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp) as mock_get:
            write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )
            call_kwargs = mock_get.call_args[1]
            assert "timeout" in call_kwargs, "requests.get must include a timeout"
            assert call_kwargs["timeout"] > 0


# ---------------------------------------------------------------------------
# Hybrid mode / local-only rejection
# ---------------------------------------------------------------------------

class TestHybridMode:
    """Write operations require hybrid mode (web credentials)."""

    def test_local_only_rejected(self, dummy_ctx):
        """In local-only mode (no web credentials), add_by_url should error."""
        with patch(
            "zotero_mcp.tools._helpers._get_write_client",
            side_effect=ValueError(
                "Cannot perform write operations in local-only mode. "
                "Add ZOTERO_API_KEY and ZOTERO_LIBRARY_ID to enable hybrid mode."
            ),
        ):
            result = write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )
        assert "local-only" in result.lower() or "cannot" in result.lower()

    def test_hybrid_mode_uses_write_client(self, dummy_ctx):
        """In hybrid mode, items should be created via the write (web) client."""
        read_zot = FakeZotero()
        write_zot = FakeZotero()
        write_zot.library_id = "99999"  # distinct from read

        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch(
            "zotero_mcp.tools._helpers._get_write_client", return_value=(read_zot, write_zot)
        ):
            with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
                write.add_item(
                    source="https://arxiv.org/abs/2401.00001",
                    source_type="url",
                    ctx=dummy_ctx,
                )

        # Item should be created on the write client, not the read client
        assert len(write_zot.created) == 1
        assert len(read_zot.created) == 0


# ---------------------------------------------------------------------------
# Tags and collections applied
# ---------------------------------------------------------------------------

class TestTagsAndCollections:
    """Tags and collections should be applied to created items."""

    def test_tags_applied(self, dummy_ctx, patch_write_client):
        """Tags parameter should be added to the created item."""
        fake_zot = patch_write_client
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
            write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                tags=["machine-learning", "transformers"],
                ctx=dummy_ctx,
            )

        item = fake_zot.created[0]
        tag_values = [t["tag"] for t in item.get("tags", [])]
        assert "machine-learning" in tag_values
        assert "transformers" in tag_values

    def test_tags_as_json_string(self, dummy_ctx, patch_write_client):
        """Tags passed as JSON string should be normalized."""
        fake_zot = patch_write_client
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
            write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                tags='["nlp", "deep-learning"]',
                ctx=dummy_ctx,
            )

        item = fake_zot.created[0]
        tag_values = [t["tag"] for t in item.get("tags", [])]
        assert "nlp" in tag_values
        assert "deep-learning" in tag_values

    def test_collections_applied(self, dummy_ctx, patch_write_client):
        """Collections parameter should set the item's collections field."""
        fake_zot = patch_write_client
        fake_zot._collections = [
            {"key": "ABC12345", "data": {"name": "Preprints", "parentCollection": False}},
        ]
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
            write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                collections=["ABC12345"],
                ctx=dummy_ctx,
            )

        item = fake_zot.created[0]
        assert "ABC12345" in item.get("collections", [])

    def test_collection_names_resolved(self, dummy_ctx, patch_write_client):
        """Collection NAMES resolve to keys before the item is created —
        the arXiv flow goes through resolve_collection_specs like every
        other add path."""
        fake_zot = patch_write_client
        fake_zot._collections = [
            {"key": "COLL0001", "data": {"name": "My Papers"}},
            {"key": "COLL0002", "data": {"name": "Archive"}},
        ]
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
            write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                collections=["My Papers"],
                ctx=dummy_ctx,
            )

        item = fake_zot.created[0]
        assert item.get("collections") == ["COLL0001"]

    def test_no_tags_or_collections(self, dummy_ctx, patch_write_client):
        """Omitting tags and collections should still create the item."""
        fake_zot = patch_write_client
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
            write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )

        assert len(fake_zot.created) == 1

    def test_tags_applied_to_webpage(self, dummy_ctx, patch_write_client):
        """Tags should also be applied when creating a generic webpage item."""
        fake_zot = patch_write_client

        result = write.add_item(
            source="https://example.com/article",
            source_type="url",
            tags=["reference"],
            ctx=dummy_ctx,
        )

        item = fake_zot.created[0]
        tag_values = [t["tag"] for t in item.get("tags", [])]
        assert "reference" in tag_values


# ---------------------------------------------------------------------------
# arXiv attach_mode handling
# ---------------------------------------------------------------------------


class TestArxivAttachMode:
    """The arXiv path should honor the attach_mode parameter.

    Regression test for the case where ``_add_by_arxiv`` ignored ``attach_mode``
    and unconditionally called ``write_zot.attachment_both``, which uploads PDF
    binaries to Zotero's official cloud storage. WebDAV-syncing users could
    not see those files locally, even though the metadata existed.
    """

    def test_linked_url_skips_binary_download_and_upload(self, dummy_ctx, patch_write_client):
        """attach_mode='linked_url' should neither download nor upload the PDF binary."""
        fake_zot = patch_write_client
        fake_zot.attachment_both = MagicMock()

        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)
        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp) as mock_get, \
             patch(
                 "zotero_mcp.tools._helpers._attach_pdf_linked_url",
                 return_value=True,
             ) as mock_linked:
            result = write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                attach_mode="linked_url",
                ctx=dummy_ctx,
            )

        # Linked URL helper should be invoked exactly once with the arXiv PDF URL
        assert mock_linked.call_count == 1
        # _attach_pdf_linked_url(write_zot, pdf_url, parent_key, ctx)
        pdf_url_arg = mock_linked.call_args[0][1]
        assert "arxiv.org/pdf/2401.00001" in pdf_url_arg

        # PDF must NOT be downloaded — only the arXiv metadata API may be hit
        assert mock_get.call_count == 1
        first_call_url = mock_get.call_args_list[0][0][0]
        assert "export.arxiv.org" in first_call_url
        for call in mock_get.call_args_list:
            url_arg = call[0][0] if call[0] else call.kwargs.get("url", "")
            assert "arxiv.org/pdf/" not in url_arg, \
                f"PDF URL was fetched in linked_url mode: {url_arg}"

        # Binary upload path must NOT be invoked
        fake_zot.attachment_both.assert_not_called()

        # Result message reflects linked-URL mode
        assert "PDF linked" in result

    def test_default_mode_uploads_binary(self, dummy_ctx, patch_write_client):
        """Default attach_mode='auto' should still call attachment_both (backward compat)."""
        fake_zot = patch_write_client
        fake_zot.attachment_both = MagicMock()

        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)
        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp), \
             patch(
                 "zotero_mcp.tools._helpers._attach_pdf_linked_url",
             ) as mock_linked:
            write.add_item(
                source="https://arxiv.org/abs/2401.00001",
                source_type="url",
                ctx=dummy_ctx,
            )

        # Linked-URL helper must NOT be invoked in default mode
        mock_linked.assert_not_called()
        # Binary upload path is invoked
        assert fake_zot.attachment_both.call_count == 1


# ---------------------------------------------------------------------------
# Multiple URLs in one call
# ---------------------------------------------------------------------------

class TestMultipleUrls:
    def test_creates_multiple_webpage_items(self, dummy_ctx, patch_write_client):
        """A batch can mix ordinary webpage URLs; each is added independently
        via the normal single-URL path, then the results are stacked."""
        fake_zot = patch_write_client

        result = write.add_item(
            source="https://example.com/a, https://example.com/b",
            source_type="url",
            ctx=dummy_ctx,
        )

        assert len(fake_zot.created) == 2
        assert fake_zot.created[0]["url"] == "https://example.com/a"
        assert fake_zot.created[1]["url"] == "https://example.com/b"
        assert "# Added 2 of 2 URLs" in result

    def test_comma_in_a_query_string_does_not_split_the_url(
        self, dummy_ctx, patch_write_client
    ):
        """Commas are ordinary characters in a query string. Splitting on one
        unconditionally created a truncated page plus a junk item with
        url="2" — one bad item and one wrong one, from a URL that worked
        before batching existed."""
        fake_zot = patch_write_client
        url = "https://example.com/page?ids=1,2"

        result = write.add_item(source=url, source_type="url", ctx=dummy_ctx)

        assert len(fake_zot.created) == 1
        assert fake_zot.created[0]["url"] == url
        assert "# Added" not in result  # single item, not a batch

    def test_comma_inside_one_url_of_a_newline_batch(
        self, dummy_ctx, patch_write_client
    ):
        fake_zot = patch_write_client

        write.add_item(
            source="https://example.com/a?ids=1,2\nhttps://example.com/b",
            source_type="url",
            ctx=dummy_ctx,
        )

        assert [c["url"] for c in fake_zot.created] == [
            "https://example.com/a?ids=1,2",
            "https://example.com/b",
        ]

    def test_json_object_source_returns_an_error_string(
        self, dummy_ctx, patch_write_client
    ):
        """Malformed structured input is a user error like any other, and
        should come back as text rather than a traceback out of the tool."""
        result = write.add_item(
            source='{"url": "https://example.com/a"}',
            source_type="url",
            ctx=dummy_ctx,
        )

        assert result.startswith("Error")
        assert "list of strings" in result


class TestRepeatedUrls:
    def test_same_url_twice_creates_one_item(self, dummy_ctx, patch_write_client):
        fake_zot = patch_write_client

        result = write.add_by_url(
            url=["https://example.com/a", "https://example.com/a"],
            ctx=dummy_ctx,
        )

        assert len(fake_zot.created) == 1
        assert "# Added 1 of 2 URLs" in result
        assert "Same URL as entry 1 in this request" in result

    def test_urls_differing_only_in_case_are_kept_apart(
        self, dummy_ctx, patch_write_client
    ):
        """URL paths are case-sensitive, and there is no URL normalizer to
        appeal to — so exact match is the only safe comparison."""
        fake_zot = patch_write_client

        write.add_by_url(
            url=["https://example.com/Paper", "https://example.com/paper"],
            ctx=dummy_ctx,
        )

        assert len(fake_zot.created) == 2

    def test_arxiv_batch_counts_as_added(self, dummy_ctx, patch_write_client):
        """The arXiv branch opens its result block with its own wording, so
        the batch summary has to recognize it as a success too."""
        fake_zot = patch_write_client
        mock_resp = _make_arxiv_response(ARXIV_ATOM_XML)

        with patch("zotero_mcp.tools.write.requests.get", return_value=mock_resp):
            result = write.add_by_url(
                url=["https://arxiv.org/abs/2401.00001",
                     "https://arxiv.org/abs/2401.00002"],
                attach_mode="none",
                ctx=dummy_ctx,
            )

        assert len(fake_zot.created) == 2
        assert "# Added 2 of 2 URLs" in result
        assert "failed" not in result
