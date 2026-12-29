"""Regression tests for AssayLink SEO/GEO static routes, site/ GitHub Pages showcase, llms.txt byte sync, and metadata."""

from __future__ import annotations

import json
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from assaylink.server import app as server_app_module
from assaylink.server.app import STATIC_UI_DIR, create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT_LLMS = REPO_ROOT / "llms.txt"
PUBLIC_DIR = REPO_ROOT / "web" / "public"
WEB_INDEX_HTML = REPO_ROOT / "web" / "index.html"
SITE_DIR = REPO_ROOT / "site"
SITE_INDEX_HTML = SITE_DIR / "index.html"
CITATION_CFF = REPO_ROOT / "CITATION.cff"

PAGES_BASE_URL = "https://cihebiyql.github.io/assaylink/"
OG_IMAGE_URL = "https://cihebiyql.github.io/assaylink/og-card.png"


def _png_info(path: Path) -> tuple[int, int, set[str]]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a valid PNG"
    pos = 8
    chunks: set[str] = set()
    width = height = 0
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8].decode("ascii", errors="replace")
        if ctype == "IHDR":
            width, height = struct.unpack(">II", data[pos + 8 : pos + 16])
        chunks.add(ctype)
        pos += 12 + length
    return width, height, chunks


def test_seo_static_routes_built_200_and_no_token_leak() -> None:
    sentinel = "seo-static-sentinel-token-98765"
    app = create_app(session_token=sentinel)
    client = TestClient(app)

    expected = [
        ("/robots.txt", "text/plain"),
        ("/sitemap.xml", "application/xml"),
        ("/llms.txt", "text/plain"),
    ]
    for path, expected_ct in expected:
        resp = client.get(path)
        assert resp.status_code == 200, f"Expected HTTP 200 for {path}, got {resp.status_code}"
        assert expected_ct in resp.headers.get("content-type", ""), (
            f"Unexpected Content-Type for {path}: {resp.headers.get('content-type')}"
        )
        assert sentinel not in resp.text, f"Session token leaked into {path}"
        assert "assaylink-token" not in resp.text, f"assaylink-token meta marker leaked into {path}"
        assert resp.headers.get("x-content-type-options") == "nosniff"

    # Root HTML still injects session token for authenticated local UI API calls
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert sentinel in root_resp.text


def test_seo_static_routes_unbuilt_safe_fallback_no_path_or_token_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = "unbuilt-secret-token-54321"
    empty_dir = tmp_path / "empty_static_ui_dir_secret_marker"
    empty_dir.mkdir()
    monkeypatch.setattr(server_app_module, "STATIC_UI_DIR", empty_dir)

    app = create_app(session_token=sentinel)
    client = TestClient(app)

    for path in ("/robots.txt", "/sitemap.xml", "/llms.txt"):
        resp = client.get(path)
        assert resp.status_code == 404, f"Expected 404 for unbuilt {path}, got {resp.status_code}"
        assert "text/plain" in resp.headers.get("content-type", "")
        assert sentinel not in resp.text
        assert "assaylink-token" not in resp.text
        assert str(empty_dir) not in resp.text
        assert empty_dir.name not in resp.text


def test_llms_txt_byte_identical_across_all_four_locations() -> None:
    root_bytes = ROOT_LLMS.read_bytes()
    site_bytes = (SITE_DIR / "llms.txt").read_bytes()
    public_bytes = (PUBLIC_DIR / "llms.txt").read_bytes()
    built_bytes = (STATIC_UI_DIR / "llms.txt").read_bytes()

    assert len(root_bytes) > 0
    assert root_bytes == site_bytes, "Root llms.txt and site/llms.txt must be byte-identical"
    assert root_bytes == public_bytes, "Root llms.txt and web/public/llms.txt must be byte-identical"
    assert root_bytes == built_bytes, "Root llms.txt and src/assaylink/static_ui/llms.txt must be byte-identical"


def test_html_seo_and_json_ld_valid_across_site_and_web() -> None:
    for html_path in (SITE_INDEX_HTML, WEB_INDEX_HTML, STATIC_UI_DIR / "index.html"):
        raw = html_path.read_text(encoding="utf-8")
        assert "<title>" in raw
        assert 'name="description"' in raw
        assert 'name="robots"' in raw
        assert f'rel="canonical" href="{PAGES_BASE_URL}"' in raw
        assert 'property="og:title"' in raw
        assert 'property="og:description"' in raw
        assert f'property="og:url" content="{PAGES_BASE_URL}"' in raw
        assert f'property="og:image" content="{OG_IMAGE_URL}"' in raw
        assert 'property="og:image:width" content="1280"' in raw
        assert 'property="og:image:height" content="640"' in raw
        assert 'name="twitter:card" content="summary_large_image"' in raw
        assert f'name="twitter:image" content="{OG_IMAGE_URL}"' in raw

        m = re.search(
            r'<script\s+type="application/ld\+json"\s*>(.*?)</script>',
            raw,
            flags=re.DOTALL | re.IGNORECASE,
        )
        assert m is not None, f"Missing application/ld+json block in {html_path}"
        data = json.loads(m.group(1))
        assert data.get("@context") == "https://schema.org"
        graph = data.get("@graph")
        assert isinstance(graph, list) and len(graph) >= 3
        by_type = {item.get("@type"): item for item in graph if isinstance(item, dict)}
        assert "WebSite" in by_type
        assert "SoftwareApplication" in by_type
        assert "SoftwareSourceCode" in by_type
        assert by_type["WebSite"].get("url") == PAGES_BASE_URL
        assert by_type["SoftwareApplication"].get("url") == PAGES_BASE_URL
        assert by_type["SoftwareApplication"].get("image") == OG_IMAGE_URL
        assert by_type["SoftwareSourceCode"].get("codeRepository") == "https://github.com/cihebiyql/assaylink"

        # Guard against fabricated ratings
        serialized = json.dumps(data)
        assert "aggregateRating" not in serialized
        assert "reviewCount" not in serialized


def test_site_four_suite_links_bibtex_and_no_cdn() -> None:
    raw = SITE_INDEX_HTML.read_text(encoding="utf-8")

    # 4-suite ecosystem cross-links (GitHub Pages + GitHub repos)
    for suite in ("figmol", "seqclone", "figdock", "assaylink"):
        assert f"https://cihebiyql.github.io/{suite}/" in raw, f"Missing Pages link for {suite}"
        assert f"https://github.com/cihebiyql/{suite}" in raw, f"Missing GitHub link for {suite}"

    # Zero external CDN stylesheets or scripts and zero decorative border-left rules
    assert not re.search(r'<script[^>]+src=["\']https?://', raw, re.IGNORECASE)
    assert not re.search(r'<link[^>]+rel=["\']stylesheet["\'][^>]+href=["\']https?://', raw, re.IGNORECASE)
    assert "border-left:" not in raw
    assert "pip install assaylink" not in raw

    # BibTeX title & author aligned verbatim with CITATION.cff
    cff = CITATION_CFF.read_text(encoding="utf-8")
    m_title = re.search(r'^title:\s*"([^"]+)"', cff, re.MULTILINE)
    m_ver = re.search(r'^version:\s*"([^"]+)"', cff, re.MULTILINE)
    m_family = re.search(r'family-names:\s*"([^"]+)"', cff)
    m_given = re.search(r'given-names:\s*"([^"]+)"', cff)
    assert m_title and m_ver and m_family and m_given

    m_bib = re.search(r'<pre id="bibtex-block">(.*?)</pre>', raw, re.DOTALL)
    assert m_bib is not None
    bib_text = m_bib.group(1).replace("&amp;", "&")
    expected_title_bib = m_title.group(1).replace("&", r"\&")
    expected_author_bib = f"{m_family.group(1)}, {m_given.group(1)}"
    assert f"author = {{{expected_author_bib}}}" in bib_text
    assert f"title = {{{expected_title_bib}}}" in bib_text
    assert f"version = {{{m_ver.group(1)}}}" in bib_text


def test_site_og_card_and_assets_metadata_hygiene() -> None:
    assert (SITE_DIR / ".nojekyll").is_file()

    og_path = SITE_DIR / "og-card.png"
    assert og_path.is_file()
    w, h, chunks = _png_info(og_path)
    assert (w, h) == (1280, 640), f"Expected 1280x640 OG card, got {w}x{h}"
    assert chunks == {"IHDR", "IDAT", "IEND"}, f"Unexpected PNG metadata chunks in og-card.png: {chunks}"
    assert og_path.stat().st_size < 1_000_000

    expected_shots = [
        "01-spr-mtl-kinetics.png",
        "02-nanodsf-dual-tm-tagg.png",
        "03-elisa-4pl-hook-fdr.png",
        "04-sec-emg-shoulder.png",
        "05-dry-wet-bridge-figmol.png",
    ]
    for name in expected_shots:
        shot_path = SITE_DIR / "assets" / name
        assert shot_path.is_file(), f"Missing showcase asset: {shot_path}"
        sw, sh, schunks = _png_info(shot_path)
        assert sw >= 1440 and sh >= 900
        assert schunks == {"IHDR", "IDAT", "IEND"}, f"Unexpected PNG chunks in {name}: {schunks}"


def test_robots_and_sitemap_xml_valid() -> None:
    expected_locs = [
        "https://cihebiyql.github.io/assaylink/",
        "https://cihebiyql.github.io/assaylink/llms.txt",
    ]

    for robots_path, require_disallow_api in (
        (STATIC_UI_DIR / "robots.txt", True),
        (SITE_DIR / "robots.txt", False),
    ):
        robots_text = robots_path.read_text(encoding="utf-8")
        assert "User-agent: *" in robots_text
        assert "Sitemap: https://cihebiyql.github.io/assaylink/sitemap.xml" in robots_text
        if require_disallow_api:
            assert "Disallow: /api/" in robots_text

    for sitemap_path in (STATIC_UI_DIR / "sitemap.xml", SITE_DIR / "sitemap.xml"):
        sitemap_text = sitemap_path.read_text(encoding="utf-8")
        root = ET.fromstring(sitemap_text)
        assert root.tag.endswith("urlset")
        locs = [el.text for el in root.iter() if el.tag.endswith("loc") and el.text]
        assert locs == expected_locs
