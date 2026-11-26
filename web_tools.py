# Web search and page fetch utilities for JLab LQCD MCP Proxy
import html
import json
import re
import urllib.parse
import urllib.request
from typing import Any


def duckduckgo_search(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """
    Search DuckDuckGo HTML endpoint without external dependencies or API keys.
    Returns a list of dicts with 'title', 'url', and 'snippet'.
    """
    clean_query = query.strip()
    if not clean_query:
        return []

    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(clean_query)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64; rv:120.0) "
                "Gecko/20100101 Firefox/120.0"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            content = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        return [{"title": "Search Error", "url": "", "snippet": f"Failed to reach search service: {e}"}]

    results: list[dict[str, str]] = []
    # Match title and link
    matches = re.finditer(
        r'<h2[^>]*class="[^"]*result__title[^"]*"[^>]*>\s*<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        content,
        re.DOTALL,
    )
    # Match snippet
    snippets = re.findall(
        r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>',
        content,
        re.DOTALL,
    )

    idx = 0
    for m in matches:
        raw_link = m.group(1).strip()
        raw_title = m.group(2).strip()
        title = re.sub(r"<[^>]+>", "", raw_title)
        title = html.unescape(title).strip()

        # Unquote DuckDuckGo redirect link
        link = raw_link
        if "uddg=" in raw_link:
            match_uddg = re.search(r"uddg=([^&]+)", raw_link)
            if match_uddg:
                link = urllib.parse.unquote(match_uddg.group(1))

        snip_text = ""
        if idx < len(snippets):
            snip_text = re.sub(r"<[^>]+>", "", snippets[idx])
            snip_text = html.unescape(snip_text).strip()

        if title or link:
            results.append({
                "title": title,
                "url": link,
                "snippet": snip_text,
            })
            idx += 1
            if len(results) >= max_results:
                break

    return results


def fetch_web_page(url: str, max_chars: int = 4000) -> str:
    """
    Fetch and clean a web page content, stripping HTML tags, scripts, and styles.
    Returns cleaned markdown/text.
    """
    clean_url = url.strip()
    if not clean_url.startswith(("http://", "https://")):
        return f"Error: Invalid URL scheme for '{clean_url}'. Must begin with http:// or https://"

    req = urllib.request.Request(
        clean_url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw_text = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        return f"Error fetching {clean_url}: {e}"

    # Strip scripts, styles, and unwanted tags
    clean = re.sub(r"<script[^>]*>.*?</script>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)
    clean = re.sub(r"<style[^>]*>.*?</style>", "", clean, flags=re.DOTALL | re.IGNORECASE)
    clean = re.sub(r"<head[^>]*>.*?</head>", "", clean, flags=re.DOTALL | re.IGNORECASE)
    clean = re.sub(r"<nav[^>]*>.*?</nav>", "", clean, flags=re.DOTALL | re.IGNORECASE)
    clean = re.sub(r"<footer[^>]*>.*?</footer>", "", clean, flags=re.DOTALL | re.IGNORECASE)

    # Convert basic structural tags to readable text
    clean = re.sub(r"<br\s*/?>", "\n", clean, flags=re.IGNORECASE)
    clean = re.sub(r"</p>", "\n\n", clean, flags=re.IGNORECASE)
    clean = re.sub(r"</h[1-6]>", "\n\n", clean, flags=re.IGNORECASE)

    # Strip remaining HTML tags
    clean = re.sub(r"<[^>]+>", " ", clean)
    clean = html.unescape(clean)

    # Normalize whitespace
    lines = [line.strip() for line in clean.splitlines()]
    clean_lines = [l for l in lines if l]
    result_text = "\n".join(clean_lines)

    if len(result_text) > max_chars:
        result_text = result_text[:max_chars] + f"\n\n... [Truncated at {max_chars} characters]"

    return result_text.strip() or "Empty page or no text content found."

