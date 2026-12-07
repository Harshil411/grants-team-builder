"""Scopus response parsing (no network: the API needs a key and the VT network)."""
from grantteams.faculty.elsevier import ElsevierUnavailable, ScopusClient, parse_author_metrics, parse_search


def test_parse_author_metrics():
    data = {"author-retrieval-response": [{"h-index": "13", "coauthor-count": "80",
                                           "coredata": {"document-count": "37",
                                                        "cited-by-count": "546"}}]}
    assert parse_author_metrics(data) == {"h_index": 13, "document_count": 37,
                                          "cited_by_count": 546, "coauthor_count": 80}


def test_parse_search_rows_match_csv_schema():
    data = {"search-results": {"entry": [
        {"eid": "2-s2.0-1", "dc:title": "A paper", "prism:coverDate": "2025-05-01",
         "prism:publicationName": "Stat", "citedby-count": "2", "prism:doi": "10.1/x",
         "author": [{"authid": "111", "authname": "Doe J."}], "subtypeDescription": "Article"},
        {"error": "Result set was empty"}]}}
    rows = parse_search(data, "56330169100")
    assert len(rows) == 1
    r = rows[0]
    assert r["Year"] == "2025" and "56330169100" in r["Author(s) ID"] and r["EID"] == "2-s2.0-1"


def test_client_without_key_is_unavailable(tmp_path):
    c = ScopusClient(api_key="", cache_dir=tmp_path)
    c.api_key = None
    assert not c.available
    try:
        c.author_metrics("1")
    except ElsevierUnavailable:
        pass
    else:
        raise AssertionError("expected ElsevierUnavailable")
