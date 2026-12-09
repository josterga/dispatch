import os
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from itertools import zip_longest
from typing import Optional

import requests
import trafilatura
from dotenv import load_dotenv
from ddgs import DDGS

import db
import fetch_guard

load_dotenv(override=True)

SEARCH_RESULTS_PER_PROVIDER = int(os.getenv("OLLAMA_SEARCH_RESULTS_PER_PROVIDER", "5"))

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for current information about a topic. "
                "Use this when you need up-to-date facts, news, or any "
                "information you are uncertain about."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": (
                "Fetch and read the full content of a specific web page. "
                "Use this after web_search to get detailed information from "
                "a particular URL that appeared in search results."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The full URL of the page to fetch",
                    }
                },
                "required": ["url"],
            },
        },
    },
]

BRAVE_API_KEY = os.getenv("BRAVE_API_KEY", "")
# Local intel inbox: Direct Fetch URLs on this origin with path /new are sent as POST with the read token.
INBOX_URL = os.getenv("INBOX_URL", "http://127.0.0.1:8099").rstrip("/")
INBOX_READ_TOKEN = os.getenv("INBOX_READ_TOKEN", "")

_ollama_failure_until: float = 0.0

def _ollama_search(query: str) -> tuple[Optional[list], Optional[str]]:
    global _ollama_failure_until
    if not os.getenv("OLLAMA_API_KEY"):
        return None, None  # no key: provider off (like Brave)
    try:
        r = requests.post(
            "https://ollama.com/api/web_search",
            json={"query": query, "max_results": SEARCH_RESULTS_PER_PROVIDER},
            headers={"Authorization": f"Bearer {os.getenv('OLLAMA_API_KEY')}", "Content-Type": "application/json"},
            timeout=15,
        )
        r.raise_for_status()
        if not r.text.strip():
            print("[ollama_search] empty body — cooling down for 60s")
            _ollama_failure_until = time.time() + 60
            return None, "empty response"
        data = r.json()
        results = data.get("results", [])
        print(f"[ollama_search] {len(results)} results")
        return results, None
    except requests.exceptions.HTTPError as e:
        msg = "Invalid OLLAMA_API_KEY" if e.response.status_code == 401 else str(e)
        print(f"[ollama_search] ERROR: {msg}")
        _ollama_failure_until = time.time() + 60
        return None, msg
    except requests.exceptions.Timeout:
        print("[ollama_search] ERROR: timed out — cooling down for 60s")
        _ollama_failure_until = time.time() + 60
        return None, "timed out"
    except Exception as e:
        print(f"[ollama_search] ERROR: {e}")
        _ollama_failure_until = time.time() + 60
        return None, str(e)


_BRAVE_FRESHNESS = {"d": "pd", "w": "pw", "m": "pm", "y": "py"}


def _brave_search(query: str, freshness: Optional[str] = None) -> tuple[Optional[list], Optional[str]]:
    brave_key = os.getenv("BRAVE_API_KEY", "")
    if not brave_key:
        return None, None
    try:
        params: dict = {"q": query, "count": SEARCH_RESULTS_PER_PROVIDER}
        if freshness and freshness in _BRAVE_FRESHNESS:
            params["freshness"] = _BRAVE_FRESHNESS[freshness]
        r = requests.get(
            "https://api.search.brave.com/res/v1/web/search",
            params=params,
            headers={"Accept": "application/json", "X-Subscription-Token": brave_key},
            timeout=10,
        )
        r.raise_for_status()
        hits = r.json().get("web", {}).get("results", [])
        results = [{"title": h.get("title", ""), "url": h.get("url", ""), "content": h.get("description", "")} for h in hits]
        print(f"[brave_search] {len(results)} results")
        return results, None
    except Exception as e:
        print(f"[brave_search] ERROR: {e}")
        return None, str(e)


_SEARXNG_TIME_RANGE = {"d": "day", "w": "week", "m": "month", "y": "year"}
SEARXNG_RESULTS = int(os.getenv("SEARXNG_RESULTS", "10"))  # SearXNG has no quota; Brave keeps SEARCH_RESULTS_PER_PROVIDER
SEARXNG_CATEGORIES = ("general", "news", "it", "science")
# With freshness set, a hit whose publishedDate is older than this many days is dropped (window + slack)
_FRESH_MAX_DAYS = {"d": 3, "w": 14, "m": 45, "y": 400}
_TRACK_PARAM = re.compile(r"^(utm_|at_)|^(fbclid|gclid|mc_cid|mc_eid|ocid|cmpid)$", re.I)  # same as the inbox's


def norm_url(url: str) -> str:
    """Merge key for a URL: lowercase host without www., no scheme/fragment/tracking params/trailing "/"
    (the inbox's ukey rules). The URL itself when it has no host."""
    try:
        p = urllib.parse.urlsplit((url or "").strip())
    except ValueError:
        return url or ""
    if not p.netloc:
        return url or ""
    q = urllib.parse.urlencode([(k, v) for k, v in urllib.parse.parse_qsl(p.query, keep_blank_values=True)
                                if not _TRACK_PARAM.match(k)])
    host = p.netloc.lower()
    host = host[4:] if host.startswith("www.") else host
    return host + p.path.rstrip("/") + (f"?{q}" if q else "")


def search_categories(value: Optional[str]) -> list[str]:
    """An agent's search_categories ("general,news") as known SearXNG categories; general when none."""
    cats = [c.strip().lower() for c in (value or "").split(",")]
    return [c for c in dict.fromkeys(cats) if c in SEARXNG_CATEGORIES] or ["general"]


def _published(hit: dict) -> Optional[datetime]:
    v = hit.get("publishedDate")
    if not v:
        return None
    try:
        d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _searxng_search(query: str, freshness: Optional[str] = None, categories: Optional[str] = None,
                    info: Optional[dict] = None) -> tuple[Optional[list], Optional[str]]:
    """SearXNG JSON API. News is a separate request without time_range: SearXNG skips every engine that can't filter
    by time (2026-11-17: news with time_range=week was Bing News only, 9 results vs 76), so news is filtered on
    publishedDate here. info (dict) gets: categories, unresponsive engines, stale drops, engines per result URL."""
    searxng_url = os.getenv("SEARXNG_URL", "").rstrip("/")
    if not searxng_url:
        return None, None
    cats = search_categories(categories)
    web = [c for c in cats if c != "news"]
    groups = ([(",".join(web), True)] if web else []) + ([("news", False)] if "news" in cats else [])

    def one(cat: str, timed: bool) -> dict:
        params: dict = {"q": query, "format": "json", "categories": cat}
        if timed and freshness in _SEARXNG_TIME_RANGE:
            params["time_range"] = _SEARXNG_TIME_RANGE[freshness]
        r = requests.get(f"{searxng_url}/search", params=params, timeout=15)
        r.raise_for_status()
        return r.json()

    try:
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            answers = list(pool.map(lambda g: one(*g), groups))
    except Exception as e:
        print(f"[searxng_search] ERROR: {e}")
        return None, str(e)
    cutoff = datetime.now(timezone.utc) - timedelta(days=_FRESH_MAX_DAYS[freshness]) if freshness in _FRESH_MAX_DAYS else None
    lists, stale, unresponsive = [], 0, set()
    for d in answers:
        unresponsive.update(f"{n}: {why}" for n, why in d.get("unresponsive_engines", []))
        keep = []
        for h in d.get("results", []):
            pub = _published(h)
            if cutoff and pub and pub < cutoff:
                stale += 1
                continue
            keep.append((h, pub))
        lists.append(keep)
    # Interleave the categories (each list in SearXNG's score order: more engines agreeing ranks higher)
    results, seen, engines = [], set(), {}
    for row in zip_longest(*lists):
        for x in row:
            if x is None:
                continue
            h, pub = x
            url = h.get("url") or ""
            if not url or norm_url(url) in seen:
                continue
            seen.add(norm_url(url))
            content = h.get("content") or ""
            results.append({"title": h.get("title", ""), "url": url,
                            "content": f"({pub.date().isoformat()}) {content}" if pub else content})
            engines[url] = h.get("engines") or []
    results = results[:SEARXNG_RESULTS]
    if info is not None:
        info.update(categories=cats, unresponsive=sorted(unresponsive), stale_dropped=stale,
                    engines={r["url"]: engines[r["url"]] for r in results})
    print(f"[searxng_search] {len(results)} results ({','.join(cats)}; {stale} stale dropped"
          + (f"; out: {', '.join(sorted(x.split(':')[0] for x in unresponsive))}" if unresponsive else "") + ")")
    return results, None


def _ddg_search(query: str, freshness: Optional[str] = None) -> tuple[Optional[list], Optional[str]]:
    try:
        kwargs: dict = {"max_results": SEARCH_RESULTS_PER_PROVIDER}
        if freshness in ("d", "w", "m", "y"):
            kwargs["timelimit"] = freshness
        with DDGS() as ddgs:
            hits = list(ddgs.text(query, **kwargs))
        results = [{"title": h.get("title", ""), "url": h.get("href", ""), "content": h.get("body", "")} for h in hits]
        print(f"[ddg_search] {len(results)} results")
        return results, None
    except Exception as e:
        print(f"[ddg_search] ERROR: {e}")
        return None, str(e)


def _timed(fn, *args) -> tuple[Optional[list], Optional[str], int]:
    t0 = time.monotonic()
    results, err = fn(*args)
    return results, err, int((time.monotonic() - t0) * 1000)


def call_web_search(query: str, freshness: Optional[str] = None, categories: Optional[str] = None) -> dict:
    """Search all configured providers in parallel and merge by URL.

    The result's "meta" (per-provider status/timing/count, every merged hit with its rank in each
    provider) is for run metrics only: callers pop it before handing results to a model.
    """
    print(f'[web_search] Searching for: "{query}"' + (f" [freshness={freshness}]" if freshness else "")
          + (f" [categories={categories}]" if categories else ""))
    searxng_info: dict = {}
    t0 = time.monotonic()
    ollama_ready = time.time() >= _ollama_failure_until

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            "searxng": pool.submit(_timed, _searxng_search, query, freshness, categories, searxng_info),
            "brave": pool.submit(_timed, _brave_search, query, freshness),
        }
        if ollama_ready:
            futures["ollama"] = pool.submit(_timed, _ollama_search, query)

    answers = {name: f.result() for name, f in futures.items()}
    answered = any(res for res, _, _ in answers.values())

    # DuckDuckGo scraping is often throttled ("No results found"): only use it when nothing else answered.
    if not answered:
        answers["ddg"] = _timed(_ddg_search, query, freshness)

    order = ("searxng", "ollama", "brave", "ddg")
    meta_providers: dict[str, dict] = {}
    for name in order:
        if name not in answers:
            status = "cooldown" if name == "ollama" else "not_needed" if name == "ddg" else "off"
            meta_providers[name] = {"status": status}
            continue
        res, err, ms = answers[name]
        if err:
            meta_providers[name] = {"status": "error", "ms": ms, "error": err[:300]}
        elif res is None:
            meta_providers[name] = {"status": "off"}
        else:
            meta_providers[name] = {"status": "ok", "ms": ms, "count": len(res)}
            if name == "searxng":
                meta_providers[name].update({k: searxng_info[k] for k in ("categories", "unresponsive", "stale_dropped")
                                             if k in searxng_info})

    seen: dict[str, dict] = {}
    merged = []
    raw = 0
    for name in order:
        res = answers.get(name, (None, None, 0))[0] or []
        for rank, result in enumerate(res, 1):
            url = result.get("url", "")
            if not url:
                continue
            raw += 1
            key = norm_url(url)  # http/https, www., utm_ and trailing "/" variants of one page merge
            if key in seen:
                seen[key]["by"][name] = rank
                continue
            seen[key] = {"url": url, "title": (result.get("title") or "")[:200], "by": {name: rank}}
            merged.append(result)
    for hit in seen.values():
        if hit["url"] in searxng_info.get("engines", {}):
            hit["engines"] = searxng_info["engines"][hit["url"]]
    meta = {
        "providers": meta_providers,
        "hits": [dict(seen[norm_url(r["url"])], rank=i) for i, r in enumerate(merged, 1)],
        "raw": raw,
        "dupes": raw - len(merged),
        "ddg_fallback": "ddg" in answers,
        "ms": int((time.monotonic() - t0) * 1000),
        "freshness": freshness,
    }

    if not merged:
        return {"error": "All search providers failed", "meta": meta}

    counts = ", ".join(f"{n}={len(answers.get(n, (None,))[0] or [])}" for n in order)
    print(f"[web_search] {len(merged)} merged results ({counts})")

    source_errors = {n: p["error"] for n, p in meta_providers.items() if p.get("error")}
    return {"results": merged, **({"source_errors": source_errors} if source_errors else {}), "meta": meta}


THIN_CONTENT_CHARS = 3000  # below this the page is likely a JS shell or boilerplate (flagged in metrics)


def _is_local_url(url: str) -> bool:
    """localhost / private / link-local hosts (e.g. the intel inbox): recorded in fetch metrics."""
    import ipaddress
    from urllib.parse import urlparse
    host = (urlparse(url).hostname or "").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local


def _is_inbox_new(url: str) -> bool:
    from urllib.parse import urlparse
    u = urlparse(url)
    return f"{u.scheme}://{u.netloc}" == INBOX_URL and u.path == "/new"


def call_web_fetch(url: str, trusted: bool = False) -> dict:
    """Fetch a page as text, locally (no cloud reader). The result's "meta" (HTTP status, sizes, timings) is for
    run metrics only: callers pop it before handing the content to a model.
    trusted=True only for operator-configured Direct Fetch URLs; every other URL may reach public addresses only
    (fetch_guard)."""
    print(f"[web_fetch]  Fetching: {url}")
    t0 = time.monotonic()
    local = _is_local_url(url)
    meta: dict = {"local": local}
    result = _fetch(url, local, meta, trusted)
    content = result.get("content") or ""
    meta["chars"] = len(content)
    meta["ms"] = int((time.monotonic() - t0) * 1000)
    result["meta"] = meta
    return result


def _html_text(html: str, url: str, meta: dict) -> str:
    """Main content via trafilatura (drops nav/footer boilerplate); regex tag strip if it finds nothing."""
    try:
        text = trafilatura.extract(html, url=url, favor_recall=True, include_comments=False) or ""
    except Exception as e:
        print(f"[web_fetch]  trafilatura ERROR: {e}")
        text = ""
    if text.strip():
        meta["extract"] = "trafilatura"
        return text.strip()
    meta["extract"] = "regex"
    text = re.sub(r"<(script|style)[^>]*>.*?</(script|style)>", " ", html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _fetch(url: str, local: bool, meta: dict, trusted: bool = False) -> dict:
    meta["via"] = "http"
    try:
        t0 = time.monotonic()
        headers = {"User-Agent": "Mozilla/5.0 (compatible; local-web-search/1.0)"}
        method = "GET"
        if trusted and _is_inbox_new(url):
            method = "POST"
            headers["X-Inbox-Token"] = INBOX_READ_TOKEN
        with (requests.Session() if trusted else fetch_guard.public_session()) as s:
            r = s.request(method, url, headers=headers, timeout=12, allow_redirects=True)
        meta.update(status=r.status_code, bytes=len(r.content), ctype=r.headers.get("content-type", ""),
                    http_ms=int((time.monotonic() - t0) * 1000), redirects=len(r.history) or None)
        if r.url != url:
            meta["final_url"] = r.url
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        if "json" in ctype:
            return {"content": r.text}
        if ctype.startswith("text/plain"):
            # Keep line structure (e.g. the local intel inbox's item blocks).
            text = r.text.strip()
        else:
            text = _html_text(r.text, url, meta)
        print(f"[web_fetch]  content: {len(text)} chars, snippet: {text[:200]!r}")
        if len(text) < THIN_CONTENT_CHARS and not local:
            meta["thin"] = True
        return {"content": text}
    except requests.exceptions.HTTPError as e:
        print(f"[web_fetch] ERROR: {e}")
        meta["err"] = str(e)[:300]
        return {"error": str(e)}
    except requests.exceptions.Timeout:
        print("[web_fetch] ERROR: Request timed out")
        meta["err"] = "timeout"
        return {"error": "Web fetch timed out"}
    except fetch_guard.BlockedAddress as e:
        print(f"[web_fetch] {e}")
        meta["err"] = "blocked"
        return {"error": str(e)}
    except Exception as e:
        print(f"[web_fetch] ERROR: {e}")
        meta["err"] = f"{type(e).__name__}: {e}"[:300]
        return {"error": str(e)}


def dispatch_tool(name: str, args: dict, session_id: int) -> dict:
    t0 = time.monotonic()
    if name == "web_search":
        result = call_web_search(args["query"])
    elif name == "web_fetch":
        result = call_web_fetch(args["url"])
    else:
        print(f"[tool] Unknown tool: {name}")
        result = {"error": f"Unknown tool: {name}"}
    duration_ms = int((time.monotonic() - t0) * 1000)
    meta = result.pop("meta", None)
    db.log_tool_call(session_id, name, args, result, duration_ms)
    if meta is not None:
        import metrics
        if name == "web_search":
            metrics.get(session_id).event("search", None, args["query"], start=t0, ok="results" in result,
                                          error=result.get("error"), round=0, via="agent_tool", **meta)
        else:
            metrics.get(session_id).event("fetch", None, args["url"], start=t0, ok="error" not in result,
                                          error=result.get("error"), source="agent_tool", **meta)
    return result
