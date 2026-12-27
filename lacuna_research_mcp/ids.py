from __future__ import annotations

import re
from urllib.parse import quote, unquote, urlparse

from lacuna_research_mcp.errors import RESOURCE_LOOKUP_HINT


def path_segment(value: str | int) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError("Path segment must not be empty")
    return quote(text, safe="")


def _looks_like_url_or_path(value: str) -> bool:
    parsed = urlparse(value)
    return value.startswith("/") or bool(parsed.netloc) or "://" in value


def is_web_url(value: str) -> bool:
    return urlparse(value.strip()).scheme in {"http", "https"}


def extract_hypothesis_id(value: str) -> str:
    value = value.strip()
    match = re.search(r"/hypothesis/([^/?#]+)", value)
    if match:
        value = match.group(1)
    slug_match = re.search(r"([0-9a-f]{16})$", value)
    if slug_match:
        return slug_match.group(1)
    if _looks_like_url_or_path(value):
        raise ValueError(f"Invalid hypothesis id or URL: {value!r}")
    return value


def extract_paper_id(value: str) -> str:
    value = value.strip()
    version_match = re.search(r"/work/[^?#]+/version/(art_[^/?#]+)(?:/md)?(?:[?#].*)?$", value)
    if version_match:
        return unquote(version_match.group(1))
    match = re.search(r"/paper/([^?#]+)", value)
    if match:
        parts = [part for part in match.group(1).strip("/").split("/") if part]
        for part in reversed(parts):
            if part.startswith("art_"):
                return part
        raise ValueError(f"Invalid paper id or URL: {value!r}")
    if _looks_like_url_or_path(value):
        raise ValueError(f"Invalid paper id or URL: {value!r}")
    return value


_EXTERNAL_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_PREFIXED_EXTERNAL_REF_RE = re.compile(
    r"^(dataset|datasets|model|models|codebase|software|repo|space|spaces|demo|github|huggingface|hf):"
    r"([A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*)$",
    re.IGNORECASE,
)
_LACUNA_RESERVED_PREFIXES = frozenset({"art_", "wrk_", "aut_", "bmk_", "txn_", "rdr_"})


def extract_external_resource_ref(value: str) -> tuple[str, str] | None:
    """Return ``(canonical_ref, search_slug)`` for an external HF/GitHub/Zenodo URL,
    prefixed provider key (``dataset:org/name``), or bare ``owner/repo`` slug.

    Returns ``None`` for Lacuna internal IDs/URLs or unrecognized strings.
    """
    raw = value.strip()
    if not raw or raw.startswith("/"):
        return None

    parsed = urlparse(raw)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        host = parsed.netloc.lower()
        if host.startswith("www."):
            host = host[4:]
        parts = [unquote(p) for p in parsed.path.strip("/").split("/") if p]
        if host in {"huggingface.co", "hf.co"}:
            if len(parts) >= 3 and parts[0].lower() in {"datasets", "spaces"}:
                org, name = parts[1], parts[2]
                prefix = "dataset" if parts[0].lower() == "datasets" else "space"
                return (
                    (f"https://huggingface.co/{parts[0].lower()}/{org}/{name}", f"{org}/{name}")
                    if prefix == "dataset"
                    else (f"https://huggingface.co/spaces/{org}/{name}", f"{org}/{name}")
                )
            if len(parts) >= 2 and parts[0].lower() not in {
                "docs",
                "blog",
                "papers",
                "models",
                "datasets",
                "spaces",
                "api",
            }:
                org, name = parts[0], parts[1]
                return f"https://huggingface.co/{org}/{name}", f"{org}/{name}"
            return None
        if host == "github.com":
            if len(parts) >= 2:
                org, name = parts[0], parts[1].removesuffix(".git")
                if org and name:
                    return f"https://github.com/{org}/{name}", f"{org}/{name}"
            return None
        if host == "zenodo.org" and len(parts) >= 2 and parts[0].lower() in {"record", "records"}:
            rec_id = parts[1]
            if rec_id.isdigit():
                return f"https://zenodo.org/records/{rec_id}", f"zenodo:{rec_id}"
            return None
        return None

    if "://" in raw:
        return None

    prefixed = _PREFIXED_EXTERNAL_REF_RE.fullmatch(raw)
    if prefixed:
        kind_prefix, slug = prefixed.group(1).lower(), prefixed.group(2)
        return f"{kind_prefix}:{slug}", slug

    if _EXTERNAL_SLUG_RE.fullmatch(raw):
        owner = raw.split("/", 1)[0].lower()
        if any(owner.startswith(prefix) for prefix in _LACUNA_RESERVED_PREFIXES):
            return None
        return raw, raw

    return None


def extract_resource_id(value: str) -> str:
    """Return a resource artifact ID from a bare ID or a /resource/<slug>/<id> URL."""
    value = value.strip()
    match = re.search(r"/resource/([^?#]+)", value)
    if match:
        parts = [unquote(part) for part in match.group(1).strip("/").split("/") if part]
        for part in reversed(parts):
            if re.fullmatch(r"art_[A-Za-z0-9_-]+", part):
                return part
    elif re.fullmatch(r"art_[A-Za-z0-9_-]+", value):
        return value
    raise ValueError(
        f"Invalid resource id or URL: {value!r}. Expected a resource ID (art_...), "
        "a Lacuna /resource/<slug>/art_... URL, an owner/repo slug, or a Hugging Face / GitHub URL. "
        f"{RESOURCE_LOOKUP_HINT}"
    )


def extract_benchmark_identifier(value: str) -> str:
    """Return a benchmark ID, slug, or alias from a bare string or /benchmark/<slug> URL."""
    value = value.strip()
    if not value:
        raise ValueError("Benchmark identifier must not be empty")
    match = re.search(r"/benchmark/([^?#]+)", value)
    if match:
        parts = [
            unquote(part)
            for part in match.group(1).strip("/").split("/")
            if part and part not in {"md", "csv"}
        ]
        if parts:
            return parts[0]
        raise ValueError(f"Invalid benchmark id or URL: {value!r}")
    if _looks_like_url_or_path(value):
        raise ValueError(f"Invalid benchmark id or URL: {value!r}")
    return value


def is_benchmark_reference(value: str) -> bool:
    """True for a benchmark ID, a /benchmark/ URL, or a bare benchmark name.

    Every other resource is named by an art_... ID or a URL, so a bare name can
    only be a benchmark. A provider key such as openai/gsm8k is not one.
    """
    value = value.strip()
    if re.search(r"/benchmark/[^?#]", value):
        return True
    return bool(value) and "/" not in value and not re.match(r"(art|wrk|aut)_", value)


def extract_work_page_id(value: str) -> str | None:
    """Return the Work ID or readable name a Work page address carries.

    Accepts a bare Work ID, a main page URL with the ID (/work/<slug>/wrk_...),
    or a readable page URL (/work/<name>), which the API resolves. Version URLs
    and anything else return None.
    """
    value = value.strip()
    if re.fullmatch(r"wrk_[A-Za-z0-9_-]+", value):
        return value
    path = urlparse(value).path
    match = re.fullmatch(r"/work/(?:[^/]+/)?(wrk_[^/]+)(?:/md)?/?", path)
    if match:
        return unquote(match.group(1))
    match = re.fullmatch(r"/work/([^/]+)(?:/md)?/?", path)
    if match and not match.group(1).startswith("wrk_"):
        return unquote(match.group(1))
    return None


_DIRECTION_PAGE_ID = r"(?:txn|rdr)_[0-9a-fA-F]+"


def extract_cluster_id(value: str | int) -> int | str:
    """Return a cluster number, or the page ID a direction URL carries.

    Direction pages live at /direction/<slug>/txn_... (or the stable rdr_...
    ID); older links end in the cluster number. The API accepts all three.
    """
    if isinstance(value, int):
        cluster_id = value
    else:
        text = str(value).strip()
        page_id = re.search(
            rf"/(?:direction|cluster)/(?:[^/?#]+/)?({_DIRECTION_PAGE_ID})(?:[/?#]|$)", text
        ) or re.fullmatch(rf"({_DIRECTION_PAGE_ID})", text)
        if page_id:
            return page_id.group(1).lower()
        match = re.search(r"/(?:direction|cluster)/[^/?#]*?(\d+)(?:[/?#]|$)", text)
        if match:
            cluster_id = int(match.group(1))
        elif _looks_like_url_or_path(text):
            raise ValueError(f"Invalid cluster id or direction URL: {text!r}")
        else:
            try:
                cluster_id = int(text)
            except ValueError as exc:
                raise ValueError(f"Invalid cluster id or direction URL: {text!r}") from exc
    if cluster_id <= 0:
        raise ValueError(f"Invalid cluster id: must be positive, got {cluster_id}")
    return cluster_id


def extract_route_key(value: str, route_name: str) -> str:
    value = value.strip()
    match = re.search(rf"/{re.escape(route_name)}/([^?#]+)", value)
    if match:
        parts = [unquote(part) for part in match.group(1).strip("/").split("/") if part]
        if route_name == "author":
            for part in reversed(parts):
                if part.startswith("aut_"):
                    return part
            non_suffix_parts = [
                part
                for part in parts
                if part not in {"md", "papers.html", "impact.html", "neighbors.html"}
            ]
            if non_suffix_parts:
                return non_suffix_parts[1] if len(non_suffix_parts) > 1 else non_suffix_parts[0]
        elif route_name == "institution" and parts:
            return parts[0]
        elif parts:
            return parts[-1]
        raise ValueError(f"Invalid {route_name} key or URL: {value!r}")
    if _looks_like_url_or_path(value):
        raise ValueError(f"Invalid {route_name} key or URL: {value!r}")
    return value


def extract_venue_key_year(value: str, year: int | None = None) -> tuple[str, int | None]:
    value = value.strip()
    match = re.search(r"/venue/([^/?#]+)(?:/(\d{4}))?", value)
    if match:
        extracted_year = int(match.group(2)) if match.group(2) else None
        return unquote(match.group(1)), year if year is not None else extracted_year

    key_year_match = re.fullmatch(r"([^:]+):(\d{4})", value)
    if key_year_match:
        extracted_year = int(key_year_match.group(2))
        return key_year_match.group(1), year if year is not None else extracted_year

    if _looks_like_url_or_path(value):
        raise ValueError(f"Invalid venue key/year or URL: {value!r}")
    return value, year


_ARXIV_ID = r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?"
_EXTERNAL_PAPER_HOST_RE = re.compile(
    r"(?:www\.)?(?:arxiv\.org|(?:dx\.)?doi\.org|openreview\.net)/", re.IGNORECASE
)
_EXTERNAL_PAPER_PATTERNS = (
    re.compile(rf"(?:arxiv:\s*)?{_ARXIV_ID}", re.IGNORECASE),
    re.compile(r"(?:doi:\s*)?10\.\d{4,9}/\S+", re.IGNORECASE),
    re.compile(
        r"(?:https?://)?(?:www\.)?(?:arxiv\.org/(?:abs|pdf|html)/|(?:dx\.)?doi\.org/10\.|"
        r"openreview\.net/(?:forum|pdf)\?id=)\S+",
        re.IGNORECASE,
    ),
)


def external_paper_identifier(value: str) -> str | None:
    """Return an arXiv ID, a DOI, or an arXiv/DOI/OpenReview URL; None for anything else.

    These name a paper outside Lacuna, so the caller resolves them through
    search rather than treating them as a Lacuna artifact ID or page URL. A URL
    written without its scheme (arxiv.org/abs/...) is returned with https://.
    """
    value = value.strip()
    if not any(pattern.fullmatch(value) for pattern in _EXTERNAL_PAPER_PATTERNS):
        return None
    return f"https://{value}" if _EXTERNAL_PAPER_HOST_RE.match(value) else value
