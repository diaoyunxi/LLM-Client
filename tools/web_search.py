"""
TOOL_NAME: web_search
TOOL_DESCRIPTION: 联网搜索，通过 DuckDuckGo 获取搜索结果，返回标题、摘要和链接
TOOL_PARAMETERS:
    query:
        type: string
        description: 搜索关键词，如 "Python 最新版本" 或 "how to use asyncio"
        required: true
    max_results:
        type: integer
        description: 返回的最大结果数量
        required: false
        default: 5
"""

import logging
import re
from urllib.parse import quote_plus, unquote

import requests

logger = logging.getLogger("web_search")


# SSRF 防护：禁止访问私有/内部地址 (CWE-918)
_BLOCKED_HOSTS = {
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "[::1]",
    "::1",
    "169.254.169.254",  # AWS/GCP 元数据
    "metadata.google.internal",  # GCP 元数据
    "[fd00::1]",  # ULA
}
_ALLOWED_SCHEMES = {"http", "https"}
_BLOCKED_PREFIXES = (
    "10.",
    "172.16.",
    "172.17.",
    "172.18.",
    "172.19.",
    "172.20.",
    "172.21.",
    "172.22.",
    "172.23.",
    "172.24.",
    "172.25.",
    "172.26.",
    "172.27.",
    "172.28.",
    "172.29.",
    "172.30.",
    "172.31.",
    "192.168.",
    "100.64.",
    "127.",
)


def _is_safe_url(url: str) -> bool:
    """校验 URL 是否指向公网地址，防止 SSRF 攻击 (CWE-918)

    同时校验 scheme 仅允许 http/https，防止 file://、gopher:// 等协议滥用。
    """
    from urllib.parse import urlparse

    try:
        parsed = urlparse(url)
        # Scheme 校验：仅允许 http/https
        if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
            return False
        host = (parsed.hostname or "").lower()
        if host in _BLOCKED_HOSTS:
            return False
        if any(host.startswith(p) for p in _BLOCKED_PREFIXES):
            return False
        return True
    except Exception:
        return False


def _search_duckduckgo(query: str, max_results: int = 5) -> list:
    """
    通过 DuckDuckGo HTML 版本获取搜索结果
    无需 API Key，依赖 requests 库
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }

    results = []
    url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"

    try:
        if not _is_safe_url(url):
            logger.warning("SSRF 防护：拒绝访问内部地址: %s", url)
            return []
        resp = requests.get(url, headers=headers, timeout=15, verify=True)
        resp.raise_for_status()
        html = resp.text

        # 以结果链接为锚点切块：每个 result__a 到下一条 result__a 之间属于同一条
        # 结果，摘要只在该块内查找。原先整页正则用 .*? 把链接与摘要连在一起，
        # 某条结果没有摘要时（DDG 很常见）会把下一条结果的摘要错配给它，并让
        # 那一条结果整个消失，max_results 也随之失真。
        result_re = re.compile(r'(<a\s+[^>]*class="result__a"[^>]*>)(.*?)</a>', re.DOTALL | re.I)
        snippet_re = re.compile(r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>', re.DOTALL)

        def clean(s):
            return re.sub(r"<[^>]+>", "", s).strip()

        matches = list(result_re.finditer(html))
        for i, m in enumerate(matches[:max_results]):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(html)
            block = html[m.start() : end]
            clean_title = clean(m.group(2))
            if not clean_title:
                continue
            sm = snippet_re.search(block)
            clean_snippet = clean(sm.group(1)) if sm else ""
            # DuckDuckGo 的链接是跳转链接，从 href 中提取实际 URL；
            # 无 href 的降级场景保持 url 为空。
            actual_url = ""
            href = re.search(r'href="([^"]*)"', m.group(1))
            if href:
                uddg = re.search(r"uddg=([^&]+)", href.group(1))
                if uddg:
                    actual_url = unquote(uddg.group(1))
            results.append(
                {
                    "title": clean_title,
                    "snippet": clean_snippet,
                    "url": actual_url,
                }
            )

    except requests.RequestException as e:
        logger.warning("DuckDuckGo HTML 搜索失败: %s", e)
        return []

    return results


def _search_ddg_api(query: str, max_results: int = 5) -> list:
    """
    通过 DuckDuckGo Instant Answer API 获取摘要
    作为备用搜索方式
    """
    try:
        url = "https://api.duckduckgo.com/"
        params = {
            "q": query,
            "format": "json",
            "no_html": 1,
            "skip_disambig": 1,
        }
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()

        results = []

        # Abstract（即时回答）
        abstract = data.get("Abstract", "")
        if abstract:
            results.append(
                {
                    "title": data.get("Heading", ""),
                    "snippet": abstract,
                    "url": data.get("AbstractURL", ""),
                    "source": "DuckDuckGo Instant Answer",
                }
            )

        # RelatedTopics
        topics = data.get("RelatedTopics", [])
        for topic in topics[:max_results]:
            if isinstance(topic, dict):
                text = topic.get("Text", "")
                if text:
                    results.append(
                        {
                            "title": text[:80],
                            "snippet": text,
                            "url": topic.get("FirstURL", ""),
                            "source": "DuckDuckGo Related",
                        }
                    )

        return results
    except Exception as e:
        logger.warning("DuckDuckGo API 搜索失败: %s", e)
        return []


def run(query: str, max_results: int = 5):
    """
    执行联网搜索
    优先使用 DuckDuckGo HTML 搜索，失败时降级到 API
    """
    # 主搜索
    results = _search_duckduckgo(query, max_results)

    # 如果主搜索无结果，尝试 API
    if not results:
        results = _search_ddg_api(query, max_results)

    if not results:
        return {
            "query": query,
            "results": [],
            "total": 0,
            "message": "未找到搜索结果，可能是网络问题或搜索限制",
        }

    # 限制返回数量
    results = results[:max_results]

    return {
        "query": query,
        "total": len(results),
        "results": results,
    }
