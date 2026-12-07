"""NSF award parsing and caching (no network: a fake HTTP session)."""
from grantteams.faculty.funding import NSFAwards, parse_awards, split_name


def _resp(*awards):
    return {"response": {"award": list(awards)}}


def test_split_name_uses_first_given_name():
    assert split_name("Lepage, Kyle Q.") == ("kyle", "lepage")


def test_pi_match_is_rechecked_in_code():
    data = _resp({"id": "1", "title": "Mine", "piFirstName": "Sujith", "piLastName": "Vijayan",
                  "startDate": "09/01/2021", "fundsObligatedAmt": "500000"},
                 {"id": "2", "title": "Namesake", "piFirstName": "Sujata", "piLastName": "Vijayan"})
    got = parse_awards(data, "Vijayan, Sujith", "PI")
    assert [a["id"] for a in got] == ["1"]
    assert got[0]["start"] == "2021-09-01" and got[0]["amount"] == 500000
    assert got[0]["url"].endswith("AWD_ID=1")


def test_co_pi_entries_with_emails():
    data = _resp({"id": "3", "title": "Joint", "piFirstName": "Sophia", "piLastName": "Economou",
                  "coPDPI": ["Kyungwha Park kyungwha@vt.edu", "Edwin Barnes efbarnes@vt.edu"]})
    assert [a["role"] for a in parse_awards(data, "Park, Kyungwha", "Co-PI")] == ["Co-PI"]
    assert parse_awards(data, "Park, Seongmin", "Co-PI") == []     # same surname, other person


class _FakeHTTP:
    def __init__(self, by_param):
        self.by_param, self.calls = by_param, 0

    def get(self, url, params, timeout):
        self.calls += 1
        body = self.by_param.get("pdPIName" if "pdPIName" in params else "coPDPI", _resp())

        class R:
            def raise_for_status(self):
                pass

            def json(self):
                return body
        return R()


def test_awards_merge_roles_and_cache_is_frozen(tmp_path):
    pi = _resp({"id": "10", "title": "A", "piFirstName": "Hongxiao", "piLastName": "Zhu",
                "startDate": "07/01/2018"})
    co = _resp({"id": "10", "title": "A", "piFirstName": "Hongxiao", "piLastName": "Zhu",
                "coPDPI": ["Hongxiao Zhu hzhu@vt.edu"]},
               {"id": "11", "title": "B", "piFirstName": "X", "piLastName": "Y",
                "coPDPI": ["Hongxiao Zhu hzhu@vt.edu"], "startDate": "01/01/2020"})
    http = _FakeHTTP({"pdPIName": pi, "coPDPI": co})
    client = NSFAwards(cache_dir=tmp_path, session=http)
    got = client.awards("Zhu, Hongxiao")
    assert [(a["id"], a["role"]) for a in got] == [("11", "Co-PI"), ("10", "PI")]  # newest first
    n = http.calls
    assert client.awards("Zhu, Hongxiao") == got and http.calls == n   # served from disk cache
