# Web search and page fetch utilities for JLab LQCD MCP Proxy
import html
import ipaddress
import json
import os
import re
import socket
import urllib.parse
import urllib.request
from typing import Any

from lqcd_logger import lqcd_logger
from security_logger import log_security_event

_MAX_FETCH_BYTES = 2 * 1024 * 1024  # 2 MiB max response size


def _load_blocked_fetch_networks() -> tuple[
    ipaddress.IPv4Network | ipaddress.IPv6Network, ...
]:
    """Load extra internal CIDRs blocked from web_fetch (defaults to JLab 129.57.0.0/16)."""
    raw = os.getenv("WEB_FETCH_BLOCKED_CIDRS", "129.57.0.0/16")
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for item in raw.split(","):
        tok = item.strip()
        if not tok:
            continue
        try:
            nets.append(ipaddress.ip_network(tok, strict=False))
        except ValueError:
            pass
    return tuple(nets)


def _validate_public_web_url(url: str) -> str:
    """
    Validate that `url` uses http/https and resolves strictly to public, globally routable
    IP addresses (blocking localhost, RFC1918 private networks, cloud metadata 169.254.169.254,
    link-local, multicast, and internal JLab CIDRs).
    """
    clean_url = (url or "").strip()
    parsed = urllib.parse.urlparse(clean_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            f"Invalid URL '{clean_url}': must be an http:// or https:// URL with a hostname."
        )

    host = parsed.hostname.strip("[]")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    try:
        addr_infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise ValueError(f"Could not resolve hostname '{host}': {e}") from e

    resolved_ips = {info[4][0] for info in addr_infos if info[4] and isinstance(info[4][0], str)}
    if not resolved_ips:
        raise ValueError(f"Could not resolve hostname '{host}' to any IP address.")

    extra_blocked = _load_blocked_fetch_networks()
    for raw_ip in resolved_ips:
        cleaned = raw_ip.split("%", 1)[0]
        try:
            addr = ipaddress.ip_address(cleaned)
        except ValueError as e:
            raise ValueError(f"Invalid resolved IP '{raw_ip}' for '{host}'.") from e
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        # Block all non-global addresses (loopback, private, link-local/metadata, reserved, multicast, unspecified)
        if not addr.is_global or any(addr in net for net in extra_blocked):
            detail = f"Blocked SSRF attempt in web_fetch: '{host}' resolves to restricted/internal IP '{addr}'."
            lqcd_logger.warning(f"SECURITY ALERT: {detail}")
            log_security_event(
                "web_fetch_ssrf_blocked",
                detail,
                severity="HIGH",
                action="blocked",
                metadata={"url": clean_url, "host": host, "resolved_ip": str(addr)},
            )
            raise PermissionError(
                f"Blocked SSRF attempt: '{host}' resolves to restricted/internal IP '{addr}'."
            )

    return clean_url


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate every HTTP redirect target against SSRF rules before following."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_public_web_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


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
    Fetch and clean a public web page content, stripping HTML tags, scripts, and styles.
    Blocks localhost, private/link-local/metadata, and internal JLab IPs (including redirects).
    """
    try:
        clean_url = _validate_public_web_url(url)
    except (ValueError, PermissionError) as e:
        return f"Error: {e}"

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

    opener = urllib.request.build_opener(_SafeRedirectHandler())
    try:
        with opener.open(req, timeout=15) as resp:
            raw_text = resp.read(_MAX_FETCH_BYTES).decode("utf-8", errors="replace")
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

