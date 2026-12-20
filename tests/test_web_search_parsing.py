"""web_search 结果块解析回归用例。

python3 -m pytest tests/test_web_search_parsing.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import web_search


class _Resp:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


def _search(html, max_results=5):
    with patch.object(web_search.requests, "get", return_value=_Resp(html)):
        return web_search._search_duckduckgo("q", max_results)


def test_missing_snippet_does_not_shift_next_result():
    html = """
    <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example">Title A</a>
    <div>no snippet</div>
    <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fb.example">Title B</a>
    <a class="result__snippet">Snippet B</a>
    """
    results = _search(html)
    assert [r["title"] for r in results] == ["Title A", "Title B"]
    assert results[0]["snippet"] == ""
    assert results[0]["url"] == "https://a.example"
    assert results[1]["snippet"] == "Snippet B"
    assert results[1]["url"] == "https://b.example"


def test_normal_results_keep_their_own_snippets():
    html = """
    <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example">Title A</a>
    <a class="result__snippet">Snippet A</a>
    <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fb.example">Title B</a>
    <a class="result__snippet">Snippet B</a>
    """
    results = _search(html)
    assert [(r["title"], r["snippet"]) for r in results] == [
        ("Title A", "Snippet A"),
        ("Title B", "Snippet B"),
    ]


def test_href_before_class_and_no_href_fallback():
    html = """
    <a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example" class="result__a">Title A</a>
    <a class="result__snippet">Snippet A</a>
    <a class="result__a">Title B</a>
    <a class="result__snippet">Snippet B</a>
    """
    results = _search(html)
    assert results[0]["url"] == "https://a.example"
    assert results[1]["url"] == ""


def test_max_results_is_respected():
    html = "".join(
        f'<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2F{i}.example">T{i}</a>'
        f'<a class="result__snippet">S{i}</a>'
        for i in range(4)
    )
    assert len(_search(html, 2)) == 2
