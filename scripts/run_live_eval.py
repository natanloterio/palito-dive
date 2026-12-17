#!/usr/bin/env python3
"""End-to-end emulated-live voice & 4K browser evaluation runner for palito-dive.

Provides:
- LocalWikiServer: deterministic local Wikipedia portal (/newtab, /wiki-home,
  /wiki/Rust_(programming_language)) on 127.0.0.1:0.
- CdpClient: minimal Python stdlib RFC 6455 WebSocket client for Chrome DevTools
  Protocol (4K screenshot capture to /dev/shm RGBA8, input dispatch, DOM probes).
- HeadlessChromeSession: isolated 3840x2160 headless Chrome lifecycle manager.
- EvalBridgeTcpServer: newline-delimited JSON TCP server implementing
  BridgeOsAdapter's wire protocol (hello, capture, inject, flush).
- CLI runner orchestrating PipeWire virtual audio, GCP Chirp3-HD fixtures,
  palito-dive Phase A + Phase B barge-in, and scorecard.json generation.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import io
import json
import math
import os
import queue
import re
import shutil
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

VIEWPORT_WIDTH = 3840
VIEWPORT_HEIGHT = 2160
VIEWPORT_SCALE = 1.0
CHROME_BAR_HEIGHT = 88
REPEATED_CLICK_RADIUS_PX = 24.0
# palito-dive emits negative dy (e.g. -120.0) to scroll down; Chrome CDP mouseWheel
# expects positive deltaY to scroll down. Scale by 3x (~360px per -120.0 scroll step)
# so #Syntax (>= 3600px) still requires >= 4 scroll actions on a 4K viewport.
SCROLL_WHEEL_SCALE = 3.0

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


@dataclass
class _FallbackDomEvaluationState:
    """Fallback matching eval_lib.DomEvaluationState when eval_lib is not imported."""

    phase_a_visited_wiki_home: bool = False
    phase_a_submitted_search: bool = False
    phase_a_reached_rust_article: bool = False
    phase_b_opened_new_tab: bool = False
    repeated_pixel_clicks: int = 0


def _make_dom_state(
    *,
    phase_a_visited_wiki_home: bool,
    phase_a_submitted_search: bool,
    phase_a_reached_rust_article: bool,
    phase_b_opened_new_tab: bool,
    repeated_pixel_clicks: int,
) -> Any:
    try:
        from eval_lib import DomEvaluationState  # type: ignore

        cls = DomEvaluationState
    except ImportError:
        cls = _FallbackDomEvaluationState
    return cls(
        phase_a_visited_wiki_home=phase_a_visited_wiki_home,
        phase_a_submitted_search=phase_a_submitted_search,
        phase_a_reached_rust_article=phase_a_reached_rust_article,
        phase_b_opened_new_tab=phase_b_opened_new_tab,
        repeated_pixel_clicks=repeated_pixel_clicks,
    )


# ---------------------------------------------------------------------------
# Local Wikipedia Portal HTTP Server
# ---------------------------------------------------------------------------

_NEWTAB_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>New Tab</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 88px 0 0 0;
      min-height: 2160px;
      background: #ffffff;
      color: #202124;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      display: flex;
      flex-direction: column;
      align-items: center;
    }
    .ntp-container {
      margin-top: 320px;
      text-align: center;
      max-width: 1400px;
    }
    .ntp-logo {
      font-size: 96px;
      font-weight: 600;
      letter-spacing: -2px;
      color: #202124;
      margin-bottom: 36px;
    }
    .ntp-subtitle {
      font-size: 28px;
      color: #5f6368;
    }
  </style>
</head>
<body>
  <div class="ntp-container">
    <div class="ntp-logo">New Tab</div>
    <div class="ntp-subtitle">Enter a web address in the top address bar to begin browsing.</div>
  </div>
</body>
</html>
"""

_WIKI_HOME_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Wikipedia</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 88px 0 0 0;
      min-height: 2160px;
      background: #ffffff;
      color: #202122;
      font-family: "Linux Libertine", Georgia, Times, serif;
      display: flex;
      flex-direction: column;
      align-items: center;
    }
    .wiki-hero {
      margin-top: 220px;
      text-align: center;
      width: 1600px;
    }
    .wiki-wordmark {
      font-size: 88px;
      font-weight: 700;
      letter-spacing: 6px;
      margin: 0 0 16px 0;
    }
    .wiki-tagline {
      font-size: 32px;
      color: #54595d;
      margin: 0 0 72px 0;
    }
    .search-form {
      display: flex;
      justify-content: center;
      align-items: center;
      gap: 0;
      width: 1360px;
      margin: 0 auto;
    }
    #searchInput {
      width: 1120px;
      height: 76px;
      padding: 0 28px;
      font-size: 30px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      border: 3px solid #3366cc;
      border-right: none;
      border-radius: 6px 0 0 6px;
      outline: none;
      color: #202122;
      background: #ffffff;
    }
    #searchInput:focus {
      box-shadow: 0 0 0 4px rgba(51, 102, 204, 0.25);
    }
    #searchButton {
      width: 240px;
      height: 76px;
      font-size: 30px;
      font-weight: 600;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #3366cc;
      color: #ffffff;
      border: 3px solid #3366cc;
      border-radius: 0 6px 6px 0;
      cursor: pointer;
    }
    .wiki-langs {
      margin-top: 84px;
      display: flex;
      justify-content: center;
      gap: 64px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 26px;
      color: #3366cc;
    }
  </style>
</head>
<body>
  <main class="wiki-hero">
    <h1 class="wiki-wordmark">WIKIPEDIA</h1>
    <p class="wiki-tagline">The Free Encyclopedia</p>
    <form id="wikiSearchForm" class="search-form" action="/wiki/Search" method="get">
      <input
        id="searchInput"
        name="q"
        type="search"
        placeholder="Search Wikipedia"
        autocomplete="off"
      />
      <button id="searchButton" type="submit">Search</button>
    </form>
    <div class="wiki-langs">
      <span>English — 6,900,000+ articles</span>
      <span>Português — 1,100,000+ artigos</span>
      <span>Español — 1,900,000+ artículos</span>
    </div>
  </main>
  <script>
    (function() {
      const form = document.getElementById("wikiSearchForm");
      const input = document.getElementById("searchInput");
      if (!form || !input) return;
      function submitQuery(ev) {
        if (ev) ev.preventDefault();
        const q = (input.value || "").trim();
        try {
          const st = JSON.parse(sessionStorage.getItem("__palitoEvalState") || "{}");
          st.visitedWikiHome = true;
          st.submittedSearch = true;
          sessionStorage.setItem("__palitoEvalState", JSON.stringify(st));
          if (window.__palitoEvalState) {
            window.__palitoEvalState.visitedWikiHome = true;
            window.__palitoEvalState.submittedSearch = true;
          }
        } catch (_) {}
        if (q.toLowerCase().includes("rust")) {
          window.location.href = "/wiki/Rust_(programming_language)?q=" + encodeURIComponent(q);
        } else {
          window.location.href = "/wiki/Search?q=" + encodeURIComponent(q);
        }
      }
      form.addEventListener("submit", submitQuery);
      input.addEventListener("keydown", function(ev) {
        if (ev.key === "Enter") {
          submitQuery(ev);
        }
      });
    })();
  </script>
</body>
</html>
"""

_RUST_ARTICLE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Rust (programming language) - Wikipedia</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 88px 0 0 0;
      min-height: 6200px;
      background: #ffffff;
      color: #202122;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.7;
    }
    .wiki-layout {
      display: flex;
      max-width: 3200px;
      margin: 48px auto 120px auto;
      padding: 0 96px;
      gap: 96px;
    }
    .wiki-toc {
      width: 440px;
      flex-shrink: 0;
      border-right: 2px solid #eaecf0;
      padding-right: 48px;
      font-size: 26px;
    }
    .wiki-toc h3 {
      font-size: 28px;
      margin-top: 0;
      color: #54595d;
    }
    .wiki-toc ul {
      list-style: none;
      padding: 0;
    }
    .wiki-toc li {
      margin: 18px 0;
    }
    .wiki-toc a {
      color: #3366cc;
      text-decoration: none;
    }
    .wiki-content {
      flex: 1;
      font-size: 28px;
    }
    .wiki-content h1 {
      font-family: "Linux Libertine", Georgia, serif;
      font-size: 64px;
      border-bottom: 2px solid #a2a9b1;
      padding-bottom: 16px;
      margin-top: 0;
    }
    .wiki-content h2 {
      font-family: "Linux Libertine", Georgia, serif;
      font-size: 48px;
      border-bottom: 2px solid #eaecf0;
      padding-bottom: 12px;
      margin-top: 72px;
    }
    .section-block {
      min-height: 820px;
      padding-bottom: 48px;
    }
    pre {
      background: #f8f9fa;
      border: 2px solid #eaecf0;
      border-radius: 6px;
      padding: 28px;
      font-size: 24px;
      overflow-x: auto;
    }
  </style>
</head>
<body>
  <div class="wiki-layout">
    <aside class="wiki-toc">
      <h3>Contents</h3>
      <ul>
        <li><a href="#Overview">1 Overview</a></li>
        <li><a href="#History">2 History</a></li>
        <li><a href="#Design">3 Design</a></li>
        <li><a href="#Memory_safety">4 Memory safety</a></li>
        <li><a href="#Syntax">5 Syntax</a></li>
        <li><a href="#Ecosystem">6 Ecosystem</a></li>
      </ul>
    </aside>
    <article class="wiki-content">
      <h1>Rust (programming language)</h1>

      <section id="Overview" class="section-block">
        <h2>Overview</h2>
        <p>
          <strong>Rust</strong> is a general-purpose systems programming language emphasizing performance,
          type safety, and concurrency. It enforces memory safety—meaning that all references point to valid
          memory—without requiring a garbage collector or reference counting present in other memory-safe languages.
        </p>
        <p>
          To simultaneously enforce memory safety and prevent data races, its borrow checker tracks the object
          lifetime of all references in a program during compilation. Rust was influenced by ideas from functional
          programming, including immutability, higher-order functions, and algebraic data types.
        </p>
        <p>
          Software developer Graydon Hoare created Rust as a personal project while working at Mozilla Research in
          2006. Mozilla officially sponsored the project in 2009, and the first stable release, Rust 1.0, arrived in
          May 2015.
        </p>
      </section>

      <section id="History" class="section-block">
        <h2>History</h2>
        <p>
          Early versions of Rust included an actor-based concurrency model, typestates, and an optional garbage
          collector. Between 2011 and 2015, the compiler transitioned from an OCaml bootstrap implementation to a
          self-hosted compiler built on LLVM, while the language streamlined around ownership, borrowing, and
          zero-cost abstractions.
        </p>
        <p>
          In 2021, the Rust Foundation was established as an independent non-profit steward of the language,
          compiler toolchain, crates.io package registry, and trademark infrastructure.
        </p>
      </section>

      <section id="Design" class="section-block">
        <h2>Design</h2>
        <p>
          Rust is designed to provide predictable low-level control over memory layout, hardware registers, and
          SIMD instructions while catching aliasing bugs and use-after-free errors at compile time. Traits provide
          static polymorphism via monomorphization as well as opt-in dynamic dispatch through trait objects.
        </p>
        <p>
          The standard library is split into <code>core</code> (no heap allocation or OS dependencies),
          <code>alloc</code> (heap collections), and <code>std</code> (full operating system abstractions).
        </p>
      </section>

      <section id="Memory_safety" class="section-block">
        <h2>Memory safety</h2>
        <p>
          Every value in Rust has a single owner at a time. When the owner goes out of scope, the value is
          deterministically dropped. References may be shared immutably (<code>&amp;T</code>) or borrowed exclusively
          as mutable (<code>&amp;mut T</code>), preventing iterator invalidation and data races across threads.
        </p>
        <p>
          Unsafe operations such as raw pointer dereferencing or FFI calls are explicitly isolated inside
          <code>unsafe</code> blocks so invariants can be audited locally.
        </p>
      </section>

      <section class="section-block">
        <h2 id="Syntax">Syntax</h2>
        <p>
          Rust syntax resembles C and C++ with curly-brace blocks and semicolon-terminated statements, while
          making most constructs expressions that evaluate to values. Pattern matching via <code>match</code> is
          exhaustive and pairs naturally with algebraic <code>enum</code> types.
        </p>
        <pre><code>fn main() {
    let message = "Hello, world!";
    println!("{message}");
}</code></pre>
      </section>

      <section id="Ecosystem" class="section-block">
        <h2>Ecosystem</h2>
        <p>
          Cargo serves as Rust's unified build tool and package manager, resolving deterministic dependency graphs
          from <code>Cargo.toml</code> and <code>Cargo.lock</code>.
        </p>
      </section>
    </article>
  </div>
</body>
</html>
"""


class LocalWikiServer:
    """Threaded local HTTP server hosting deterministic /newtab and Wikipedia pages."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self._host = host
        self._lock = threading.Lock()
        self.visited_wiki_home: bool = False
        self.submitted_search: bool = False
        self.reached_rust_article: bool = False
        self.opened_new_tab: bool = False
        self.tab_count: int = 1
        self._server = _WikiHttpServer((host, port), self)
        self.port: int = int(self._server.server_address[1])
        self.base_url: str = f"http://{host}:{self.port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="palito-eval-wiki-http",
            daemon=True,
        )
        self._started = False

    def start(self) -> None:
        if not self._started:
            self._thread.start()
            self._started = True

    def stop(self) -> None:
        if self._started:
            self._server.shutdown()
            self._thread.join(timeout=3.0)
            self._started = False
        self._server.server_close()

    def record_route(self, path: str, query: dict[str, list[str]]) -> None:
        with self._lock:
            if path in ("/", "/newtab"):
                tab_vals = query.get("tab", [])
                if tab_vals:
                    try:
                        tab_num = int(tab_vals[0])
                    except ValueError:
                        tab_num = 1
                    if tab_num >= 2:
                        self.opened_new_tab = True
                        self.tab_count = max(self.tab_count, tab_num)
            elif path == "/wiki-home":
                self.visited_wiki_home = True
            elif path == "/wiki/Search":
                self.submitted_search = True
            elif path == "/wiki/Rust_(programming_language)":
                self.reached_rust_article = True
                if "q" in query:
                    self.submitted_search = True

    def snapshot_flags(self) -> dict[str, Any]:
        with self._lock:
            return {
                "visited_wiki_home": self.visited_wiki_home,
                "submitted_search": self.submitted_search,
                "reached_rust_article": self.reached_rust_article,
                "opened_new_tab": self.opened_new_tab,
                "tab_count": self.tab_count,
            }

    def __enter__(self) -> "LocalWikiServer":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


class _WikiRequestHandler(http.server.BaseHTTPRequestHandler):
    server: "_WikiHttpServer"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)
        wiki: LocalWikiServer = self.server.wiki_owner
        wiki.record_route(path, query)

        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return

        if path in ("/", "/newtab"):
            self._send_html(_NEWTAB_HTML)
            return

        if path == "/wiki-home":
            self._send_html(_WIKI_HOME_HTML)
            return

        if path == "/wiki/Search":
            q = (query.get("q", [""])[0] or "").strip()
            if "rust" in q.lower():
                target = "/wiki/Rust_(programming_language)?q=" + urllib.parse.quote(q)
                self.send_response(302)
                self.send_header("Location", target)
                self.end_headers()
                return
            self._send_html(_WIKI_HOME_HTML)
            return

        if path == "/wiki/Rust_(programming_language)":
            self._send_html(_RUST_ARTICLE_HTML)
            return

        self.send_response(404)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"Not Found")

    def _send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


class _WikiHttpServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], wiki_owner: LocalWikiServer) -> None:
        self.wiki_owner = wiki_owner
        super().__init__(server_address, _WikiRequestHandler)


# ---------------------------------------------------------------------------
# Injected 88 px 4K Browser Chrome Bar Script
# ---------------------------------------------------------------------------

def build_browser_bar_script(local_base_url: str, online: bool = False) -> str:
    """Return JS injected via Page.addScriptToEvaluateOnNewDocument for the 88 px top bar."""
    cfg_json = json.dumps(
        {
            "localBaseUrl": local_base_url.rstrip("/"),
            "online": bool(online),
        }
    )
    return f"""
(function() {{
  if (window.__palitoBarInstalled) return;
  window.__palitoBarInstalled = true;
  const CFG = {cfg_json};

  function loadState() {{
    try {{
      const parsed = JSON.parse(sessionStorage.getItem("__palitoEvalState") || "{{}}");
      return Object.assign({{
        visitedWikiHome: false,
        submittedSearch: false,
        reachedRustArticle: false,
        openedNewTab: false,
        tabCount: 1,
        lastUrl: "",
        lastTitle: ""
      }}, parsed);
    }} catch (_) {{
      return {{
        visitedWikiHome: false,
        submittedSearch: false,
        reachedRustArticle: false,
        openedNewTab: false,
        tabCount: 1,
        lastUrl: "",
        lastTitle: ""
      }};
    }}
  }}

  function saveState(st) {{
    window.__palitoEvalState = st;
    try {{
      sessionStorage.setItem("__palitoEvalState", JSON.stringify(st));
    }} catch (_) {{}}
  }}

  const st = loadState();
  const href = window.location.href || "";
  const pathname = window.location.pathname || "";
  const search = window.location.search || "";
  if (pathname === "/wiki-home" || /wikipedia\\.org\\/?$/i.test(href)) {{
    st.visitedWikiHome = true;
  }}
  if (/Rust_\\(programming_language\\)/i.test(href)) {{
    st.reachedRustArticle = true;
    if (search.includes("q=")) st.submittedSearch = true;
  }}
  if (pathname === "/newtab" && /[?&]tab=([2-9]|\\d{{2,}})/.test(search)) {{
    st.openedNewTab = true;
    const m = search.match(/[?&]tab=(\\d+)/);
    if (m) st.tabCount = Math.max(st.tabCount || 1, parseInt(m[1], 10));
  }}
  st.lastUrl = href;
  st.lastTitle = document.title || "";
  saveState(st);

  function displayUrlForLocation() {{
    if (pathname === "/newtab" || pathname === "/") return "";
    if (pathname === "/wiki-home") return "https://en.wikipedia.org/";
    if (pathname.startsWith("/wiki/")) return "https://en.wikipedia.org" + pathname;
    return href;
  }}

  window.__palitoOpenNewTab = function() {{
    const cur = loadState();
    cur.tabCount = (cur.tabCount || 1) + 1;
    cur.openedNewTab = true;
    saveState(cur);
    window.location.href = CFG.localBaseUrl + "/newtab?tab=" + cur.tabCount;
  }};

  window.__palitoFocusOmnibox = function() {{
    const box = document.getElementById("palito-eval-omnibox");
    if (box) {{
      box.focus();
      box.select();
    }}
  }};

  function navigateFromOmnibox(raw) {{
    const val = (raw || "").trim();
    if (!val) return;
    const lower = val.toLowerCase();
    if (lower.includes("wikipedia")) {{
      if (CFG.online) {{
        window.location.href = "https://en.wikipedia.org";
      }} else {{
        window.location.href = CFG.localBaseUrl + "/wiki-home";
      }}
      return;
    }}
    if (/^https?:\\/\\//i.test(val)) {{
      window.location.href = val;
      return;
    }}
    if (val.startsWith("/")) {{
      window.location.href = CFG.localBaseUrl + val;
      return;
    }}
    window.location.href = "https://" + val;
  }}

  function mountBar() {{
    if (document.getElementById("palito-eval-chrome-bar")) return;
    if (!document.body) return;

    const bar = document.createElement("div");
    bar.id = "palito-eval-chrome-bar";
    bar.style.cssText = [
      "position: fixed",
      "top: 0",
      "left: 0",
      "width: 3840px",
      "height: 88px",
      "z-index: 2147483647",
      "background: #dee1e6",
      "font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
      "user-select: none",
      "box-shadow: 0 2px 6px rgba(0,0,0,0.18)"
    ].join(";");

    const tabStrip = document.createElement("div");
    tabStrip.style.cssText = [
      "position: relative",
      "width: 3840px",
      "height: 42px",
      "background: #dee1e6",
      "display: flex",
      "align-items: center"
    ].join(";");

    const activeTab = document.createElement("div");
    activeTab.id = "palito-eval-active-tab";
    activeTab.textContent = document.title || "New Tab";
    activeTab.style.cssText = [
      "position: absolute",
      "left: 12px",
      "top: 6px",
      "width: 316px",
      "height: 36px",
      "line-height: 36px",
      "padding: 0 18px",
      "background: #ffffff",
      "color: #202124",
      "font-size: 16px",
      "font-weight: 500",
      "border-radius: 10px 10px 0 0",
      "overflow: hidden",
      "text-overflow: ellipsis",
      "white-space: nowrap"
    ].join(";");

    const newTabBtn = document.createElement("button");
    newTabBtn.id = "palito-eval-newtab";
    newTabBtn.type = "button";
    newTabBtn.title = "New Tab (Ctrl+T)";
    newTabBtn.textContent = "+";
    newTabBtn.style.cssText = [
      "position: absolute",
      "left: 340px",
      "top: 6px",
      "width: 40px",
      "height: 32px",
      "border: none",
      "border-radius: 50%",
      "background: #cbd0d6",
      "color: #202124",
      "font-size: 24px",
      "font-weight: 600",
      "line-height: 32px",
      "cursor: pointer",
      "padding: 0"
    ].join(";");
    newTabBtn.addEventListener("click", function(ev) {{
      ev.preventDefault();
      ev.stopPropagation();
      window.__palitoOpenNewTab();
    }});

    tabStrip.appendChild(activeTab);
    tabStrip.appendChild(newTabBtn);

    const navBar = document.createElement("div");
    navBar.style.cssText = [
      "position: relative",
      "width: 3840px",
      "height: 46px",
      "background: #ffffff",
      "border-bottom: 1px solid #dadce0"
    ].join(";");

    const navIcons = document.createElement("div");
    navIcons.style.cssText = [
      "position: absolute",
      "left: 16px",
      "top: 6px",
      "width: 148px",
      "height: 34px",
      "display: flex",
      "align-items: center",
      "gap: 14px",
      "font-size: 22px",
      "color: #5f6368"
    ].join(";");
    navIcons.innerHTML = "<span>&#8592;</span><span>&#8594;</span><span>&#8635;</span>";

    const omnibox = document.createElement("input");
    omnibox.id = "palito-eval-omnibox";
    omnibox.type = "text";
    omnibox.placeholder = "Search or enter web address";
    omnibox.value = displayUrlForLocation();
    omnibox.autocomplete = "off";
    omnibox.spellcheck = false;
    omnibox.style.cssText = [
      "position: absolute",
      "left: 180px",
      "top: 4px",
      "width: 3020px",
      "height: 38px",
      "padding: 0 20px",
      "border-radius: 19px",
      "border: 2px solid #dadce0",
      "background: #f1f3f4",
      "color: #202124",
      "font-size: 20px",
      "outline: none",
      "box-sizing: border-box"
    ].join(";");
    omnibox.addEventListener("focus", function() {{
      omnibox.style.background = "#ffffff";
      omnibox.style.borderColor = "#1a73e8";
      omnibox.select();
    }});
    omnibox.addEventListener("blur", function() {{
      omnibox.style.background = "#f1f3f4";
      omnibox.style.borderColor = "#dadce0";
    }});
    omnibox.addEventListener("keydown", function(ev) {{
      if (ev.key === "Enter") {{
        ev.preventDefault();
        ev.stopPropagation();
        navigateFromOmnibox(omnibox.value);
      }}
    }});

    navBar.appendChild(navIcons);
    navBar.appendChild(omnibox);
    bar.appendChild(tabStrip);
    bar.appendChild(navBar);
    document.body.appendChild(bar);

    if (document.body.style.paddingTop === "") {{
      document.body.style.paddingTop = "88px";
    }}
  }}

  if (document.readyState === "loading") {{
    document.addEventListener("DOMContentLoaded", mountBar, {{ once: true }});
  }} else {{
    mountBar();
  }}

  window.addEventListener("keydown", function(ev) {{
    if (ev.ctrlKey && !ev.altKey && !ev.metaKey) {{
      const k = (ev.key || "").toLowerCase();
      if (k === "t") {{
        ev.preventDefault();
        window.__palitoOpenNewTab();
      }} else if (k === "l") {{
        ev.preventDefault();
        window.__palitoFocusOmnibox();
      }}
    }}
  }});
}})();
"""


# ---------------------------------------------------------------------------
# Minimal Stdlib RFC 6455 WebSocket + CDP Client
# ---------------------------------------------------------------------------

class _StdlibWebSocket:
    """Minimal RFC 6455 WebSocket client over Python stdlib socket."""

    def __init__(self, ws_url: str, timeout: float = 15.0) -> None:
        parsed = urllib.parse.urlsplit(ws_url)
        if parsed.scheme != "ws":
            raise ValueError(f"Only ws:// URLs are supported, got {ws_url!r}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._buf = bytearray()

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")

        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._sock.sendall(req.encode("ascii"))

        while b"\r\n\r\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake closed before response headers")
            self._buf.extend(chunk)

        sep = self._buf.index(b"\r\n\r\n")
        header_bytes = bytes(self._buf[:sep])
        del self._buf[: sep + 4]

        header_text = header_bytes.decode("iso-8859-1")
        lines = header_text.split("\r\n")
        if not lines or "101" not in lines[0]:
            raise ConnectionError(f"WebSocket upgrade rejected: {lines[0] if lines else header_text!r}")

        accept_ok = False
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                if k.strip().lower() == "sec-websocket-accept" and v.strip() == expected_accept:
                    accept_ok = True
                    break
        if not accept_ok:
            raise ConnectionError("WebSocket handshake missing valid Sec-WebSocket-Accept")

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(max(65536, n - len(self._buf)))
            if not chunk:
                raise EOFError("WebSocket closed while reading frame")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        header = bytearray()
        header.append(0x80 | (opcode & 0x0F))
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))

        mask = os.urandom(4)
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def recv_text(self, timeout: float | None = None) -> str:
        if timeout is not None:
            self._sock.settimeout(timeout)
        fragments: list[bytes] = []
        while True:
            b0, b1 = self._read_exact(2)
            fin = bool(b0 & 0x80)
            opcode = b0 & 0x0F
            masked = bool(b1 & 0x80)
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else b""
            payload = self._read_exact(length) if length else b""
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))

            if opcode == 0x9:  # ping
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x8:  # close
                raise EOFError("WebSocket received close frame")
            if opcode in (0x0, 0x1, 0x2):
                fragments.append(payload)
                if fin:
                    return b"".join(fragments).decode("utf-8")

    def close(self) -> None:
        try:
            self._send_frame(0x8, b"")
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass


_CDP_KEY_MAP: dict[str, tuple[str, str, int, str]] = {
    "enter": ("Enter", "Enter", 13, "\r"),
    "return": ("Enter", "Enter", 13, "\r"),
    "tab": ("Tab", "Tab", 9, "\t"),
    "escape": ("Escape", "Escape", 27, ""),
    "esc": ("Escape", "Escape", 27, ""),
    "backspace": ("Backspace", "Backspace", 8, ""),
    "delete": ("Delete", "Delete", 46, ""),
    "space": (" ", "Space", 32, " "),
    "arrowup": ("ArrowUp", "ArrowUp", 38, ""),
    "up": ("ArrowUp", "ArrowUp", 38, ""),
    "arrowdown": ("ArrowDown", "ArrowDown", 40, ""),
    "down": ("ArrowDown", "ArrowDown", 40, ""),
    "arrowleft": ("ArrowLeft", "ArrowLeft", 37, ""),
    "left": ("ArrowLeft", "ArrowLeft", 37, ""),
    "arrowright": ("ArrowRight", "ArrowRight", 39, ""),
    "right": ("ArrowRight", "ArrowRight", 39, ""),
    "home": ("Home", "Home", 36, ""),
    "end": ("End", "End", 35, ""),
    "pageup": ("PageUp", "PageUp", 33, ""),
    "pagedown": ("PageDown", "PageDown", 34, ""),
}

_CDP_BUTTON_MAP: dict[str, tuple[str, int]] = {
    "left": ("left", 1),
    "right": ("right", 2),
    "middle": ("middle", 4),
}


class CdpClient:
    """Thread-safe Chrome DevTools Protocol client over stdlib WebSocket."""

    def __init__(self, ws_url: str, timeout: float = 15.0) -> None:
        self.ws_url = ws_url
        self._ws = _StdlibWebSocket(ws_url, timeout=timeout)
        self._lock = threading.Lock()
        self._next_id = 0

    def send_command(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        with self._lock:
            self._next_id += 1
            msg_id = self._next_id
            req = {"id": msg_id, "method": method, "params": params or {}}
            self._ws.send_text(json.dumps(req))
            deadline = time.monotonic() + timeout
            while True:
                remaining = max(0.1, deadline - time.monotonic())
                raw = self._ws.recv_text(timeout=remaining)
                msg = json.loads(raw)
                if msg.get("id") != msg_id:
                    continue
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                return msg.get("result", {})

    def eval_js(self, expression: str, timeout: float = 10.0) -> Any:
        res = self.send_command(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": False,
            },
            timeout=timeout,
        )
        if "exceptionDetails" in res:
            return None
        return res.get("result", {}).get("value")

    def configure_4k_viewport(
        self,
        width: int = VIEWPORT_WIDTH,
        height: int = VIEWPORT_HEIGHT,
        scale: float = VIEWPORT_SCALE,
    ) -> None:
        self.send_command("Page.enable")
        self.send_command("Runtime.enable")
        self.send_command(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": width,
                "height": height,
                "deviceScaleFactor": scale,
                "mobile": False,
            },
        )

    def install_browser_bar(self, local_base_url: str, online: bool = False) -> None:
        script = build_browser_bar_script(local_base_url=local_base_url, online=online)
        self.send_command("Page.addScriptToEvaluateOnNewDocument", {"source": script})
        self.eval_js(script)

    def capture_rgba_to_shm(
        self,
        shm_path: Path,
        width: int = VIEWPORT_WIDTH,
        height: int = VIEWPORT_HEIGHT,
    ) -> tuple[int, int]:
        res = self.send_command(
            "Page.captureScreenshot",
            {"format": "png", "fromSurface": True},
            timeout=20.0,
        )
        png_bytes = base64.b64decode(res["data"])
        with Image.open(io.BytesIO(png_bytes)) as img:
            rgba_img = img.convert("RGBA")
            if rgba_img.size != (width, height):
                rgba_img = rgba_img.resize((width, height), Image.Resampling.BILINEAR)
            raw = np.asarray(rgba_img, dtype=np.uint8).tobytes()

        expected = width * height * 4
        if len(raw) != expected:
            raise RuntimeError(f"Unexpected RGBA buffer size: {len(raw)} != {expected}")

        tmp_path = shm_path.with_suffix(shm_path.suffix + ".tmp")
        tmp_path.write_bytes(raw)
        os.replace(tmp_path, shm_path)
        return width, height

    def mouse_move(self, x: float, y: float) -> None:
        self.send_command(
            "Input.dispatchMouseEvent",
            {"type": "mouseMoved", "x": float(x), "y": float(y)},
        )

    def mouse_down(self, x: float, y: float, button: str = "left", click_count: int = 1) -> None:
        btn, buttons = _CDP_BUTTON_MAP.get(str(button).lower(), ("left", 1))
        self.send_command(
            "Input.dispatchMouseEvent",
            {
                "type": "mousePressed",
                "x": float(x),
                "y": float(y),
                "button": btn,
                "buttons": buttons,
                "clickCount": click_count,
            },
        )

    def mouse_up(self, x: float, y: float, button: str = "left", click_count: int = 1) -> None:
        btn, _ = _CDP_BUTTON_MAP.get(str(button).lower(), ("left", 1))
        self.send_command(
            "Input.dispatchMouseEvent",
            {
                "type": "mouseReleased",
                "x": float(x),
                "y": float(y),
                "button": btn,
                "buttons": 0,
                "clickCount": click_count,
            },
        )

    def mouse_click(self, x: float, y: float, button: str = "left") -> None:
        self.mouse_move(x, y)
        self.mouse_down(x, y, button=button, click_count=1)
        self.mouse_up(x, y, button=button, click_count=1)

    def mouse_double_click(self, x: float, y: float, button: str = "left") -> None:
        self.mouse_move(x, y)
        self.mouse_down(x, y, button=button, click_count=1)
        self.mouse_up(x, y, button=button, click_count=1)
        self.mouse_down(x, y, button=button, click_count=2)
        self.mouse_up(x, y, button=button, click_count=2)

    def mouse_scroll(self, x: float, y: float, dx: float, dy: float) -> None:
        """Dispatch a CDP mouseWheel event, converting palito-dive scroll sign to CDP deltaY.

        `src/agent.rs` emits negative `dy` (e.g., `-120.0`) to scroll down and positive
        `dy` to scroll up, whereas Chrome CDP `mouseWheel` expects positive `deltaY` to
        scroll down. Negating and scaling by `SCROLL_WHEEL_SCALE` (3.0) scrolls ~360 px
        per `-120.0` step on a 4K viewport.
        """
        self.send_command(
            "Input.dispatchMouseEvent",
            {
                "type": "mouseWheel",
                "x": float(x),
                "y": float(y),
                "deltaX": float(dx),
                "deltaY": -float(dy) * SCROLL_WHEEL_SCALE,
            },
        )

    def type_text(self, text: str) -> None:
        if not text:
            return
        self.send_command("Input.insertText", {"text": text})

    def key_press(self, key: str, modifiers: int = 0) -> None:
        norm = key.strip()
        lower = norm.lower()
        if lower in _CDP_KEY_MAP:
            cdp_key, code, vk, text = _CDP_KEY_MAP[lower]
        elif len(norm) == 1:
            cdp_key = norm
            code = f"Key{norm.upper()}" if norm.isalpha() else ""
            vk = ord(norm.upper())
            text = norm if modifiers == 0 else ""
        else:
            cdp_key = norm
            code = norm
            vk = 0
            text = ""

        down_params: dict[str, Any] = {
            "type": "rawKeyDown",
            "key": cdp_key,
            "code": code,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
            "modifiers": modifiers,
        }
        if text:
            down_params["text"] = text
            down_params["unmodifiedText"] = text
        self.send_command("Input.dispatchKeyEvent", down_params)

        if text and modifiers == 0:
            self.send_command(
                "Input.dispatchKeyEvent",
                {
                    "type": "char",
                    "text": text,
                    "unmodifiedText": text,
                    "key": cdp_key,
                    "code": code,
                    "windowsVirtualKeyCode": vk,
                    "nativeVirtualKeyCode": vk,
                },
            )

        self.send_command(
            "Input.dispatchKeyEvent",
            {
                "type": "keyUp",
                "key": cdp_key,
                "code": code,
                "windowsVirtualKeyCode": vk,
                "nativeVirtualKeyCode": vk,
                "modifiers": modifiers,
            },
        )

    def key_combo(self, keys: list[str]) -> None:
        lower_keys = [k.strip().lower() for k in keys if k and k.strip()]
        mod_set = set()
        non_mods: list[str] = []
        for k in lower_keys:
            if k in ("ctrl", "control"):
                mod_set.add("ctrl")
            elif k == "shift":
                mod_set.add("shift")
            elif k == "alt":
                mod_set.add("alt")
            elif k in ("meta", "super", "cmd", "command"):
                mod_set.add("meta")
            else:
                non_mods.append(k)

        if mod_set == {"ctrl"} and non_mods == ["t"]:
            self.eval_js("window.__palitoOpenNewTab && window.__palitoOpenNewTab()")
            return
        if mod_set == {"ctrl"} and non_mods == ["l"]:
            self.eval_js("window.__palitoFocusOmnibox && window.__palitoFocusOmnibox()")
            return
        if mod_set == {"ctrl"} and non_mods == ["a"]:
            self.eval_js(
                "(() => { const el = document.activeElement;"
                " if (el && typeof el.select === 'function') { el.select(); }"
                " else { document.execCommand && document.execCommand('selectAll'); } })()"
            )
            return

        modifiers = 0
        if "alt" in mod_set:
            modifiers |= 1
        if "ctrl" in mod_set:
            modifiers |= 2
        if "meta" in mod_set:
            modifiers |= 4
        if "shift" in mod_set:
            modifiers |= 8

        for key in non_mods:
            self.key_press(key, modifiers=modifiers)

    def read_page_snapshot(self) -> dict[str, Any]:
        val = self.eval_js(
            "(() => ({"
            " url: window.location.href || '',"
            " title: document.title || '',"
            " activeId: (document.activeElement && document.activeElement.id) || '',"
            " activeTag: (document.activeElement && document.activeElement.tagName) || '',"
            " scrollY: window.scrollY || 0,"
            " evalState: window.__palitoEvalState || null"
            "}))()"
        )
        if isinstance(val, dict):
            return val
        return {
            "url": "",
            "title": "",
            "activeId": "",
            "activeTag": "",
            "scrollY": 0,
            "evalState": None,
        }

    def close(self) -> None:
        self._ws.close()


# ---------------------------------------------------------------------------
# Headless 4K Chrome & Wayland Read-Only Chrome Sessions
# ---------------------------------------------------------------------------

def _find_chrome_binary() -> str:
    for candidate in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        found = shutil.which(candidate)
        if found:
            return found
    raise FileNotFoundError("Could not find google-chrome or chromium binary in PATH")


def _discover_page_ws_url(port: int, timeout: float = 15.0) -> str:
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/json/list"
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                targets = json.loads(resp.read().decode("utf-8"))
            for target in targets:
                if target.get("type") == "page" and target.get("webSocketDebuggerUrl"):
                    return str(target["webSocketDebuggerUrl"])
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(0.1)
    raise TimeoutError(f"Timed out waiting for Chrome page target on port {port}: {last_err}")


def _terminate_process_group(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    pass
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


class HeadlessChromeSession:
    """Manages an isolated 3840x2160 headless Chrome instance and its CdpClient."""

    def __init__(
        self,
        initial_url: str,
        local_base_url: str,
        online: bool = False,
        width: int = VIEWPORT_WIDTH,
        height: int = VIEWPORT_HEIGHT,
        chrome_bin: str | None = None,
    ) -> None:
        self.initial_url = initial_url
        self.local_base_url = local_base_url
        self.online = online
        self.width = width
        self.height = height
        self.chrome_bin = chrome_bin or _find_chrome_binary()
        self._user_data_dir: Path | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._cdp: CdpClient | None = None
        self.debugging_port: int | None = None

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def cdp(self) -> CdpClient:
        if self._cdp is None:
            raise RuntimeError("HeadlessChromeSession is not started")
        return self._cdp

    def start(self) -> None:
        self._user_data_dir = Path(tempfile.mkdtemp(prefix="palito_eval_chrome_"))
        cmd = [
            self.chrome_bin,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--hide-scrollbars",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-sync",
            f"--window-size={self.width},{self.height}",
            "--force-device-scale-factor=1",
            "--remote-debugging-port=0",
            f"--user-data-dir={self._user_data_dir}",
            self.initial_url,
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

        port_queue: queue.Queue[int] = queue.Queue(maxsize=1)
        stderr_lines: list[str] = []

        def _drain_stderr() -> None:
            assert self._proc is not None and self._proc.stderr is not None
            pattern = re.compile(r"DevTools listening on ws://127\.0\.0\.1:(\d+)/")
            for line in self._proc.stderr:
                stderr_lines.append(line.rstrip())
                m = pattern.search(line)
                if m and port_queue.empty():
                    port_queue.put(int(m.group(1)))

        t = threading.Thread(target=_drain_stderr, name="chrome-stderr-drain", daemon=True)
        t.start()

        try:
            self.debugging_port = port_queue.get(timeout=15.0)
            ws_url = _discover_page_ws_url(self.debugging_port, timeout=15.0)
            self._cdp = CdpClient(ws_url, timeout=15.0)
            self._cdp.configure_4k_viewport(self.width, self.height, VIEWPORT_SCALE)
            self._cdp.install_browser_bar(
                local_base_url=self.local_base_url,
                online=self.online,
            )
            # Ensure initial page has rendered with the injected bar
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                has_bar = self._cdp.eval_js(
                    "Boolean(document.getElementById('palito-eval-omnibox'))"
                )
                if has_bar:
                    break
                time.sleep(0.05)
        except BaseException as exc:
            self.close()
            if isinstance(exc, Exception):
                raise RuntimeError(
                    "Failed to initialize headless Chrome CDP session. "
                    f"Stderr tail: {stderr_lines[-10:]}"
                ) from exc
            raise

    def close(self) -> None:
        if self._cdp is not None:
            try:
                self._cdp.close()
            except Exception:  # noqa: BLE001
                pass
            self._cdp = None
        _terminate_process_group(self._proc)
        self._proc = None
        if self._user_data_dir is not None:
            shutil.rmtree(self._user_data_dir, ignore_errors=True)
            self._user_data_dir = None

    def __enter__(self) -> "HeadlessChromeSession":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class WaylandChromeObserver:
    """Opt-in read-only CDP observer for visible Wayland Chrome (--allow-live-desktop)."""

    def __init__(self, initial_url: str, chrome_bin: str | None = None) -> None:
        self.initial_url = initial_url
        self.chrome_bin = chrome_bin or _find_chrome_binary()
        self._user_data_dir: Path | None = None
        self._proc: subprocess.Popen[str] | None = None
        self.debugging_port: int | None = None

    def start(self, startup_timeout: float = 15.0) -> None:
        self._user_data_dir = Path(tempfile.mkdtemp(prefix="palito_eval_wayland_chrome_"))
        cmd = [
            self.chrome_bin,
            "--new-window",
            "--no-first-run",
            "--no-default-browser-check",
            "--remote-debugging-port=0",
            f"--user-data-dir={self._user_data_dir}",
            self.initial_url,
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            port_queue: queue.Queue[int] = queue.Queue(maxsize=1)

            def _drain() -> None:
                assert self._proc is not None and self._proc.stderr is not None
                pattern = re.compile(r"DevTools listening on ws://127\.0\.0\.1:(\d+)/")
                for line in self._proc.stderr:
                    m = pattern.search(line)
                    if m and port_queue.empty():
                        port_queue.put(int(m.group(1)))

            threading.Thread(target=_drain, name="wayland-chrome-stderr", daemon=True).start()
            self.debugging_port = port_queue.get(timeout=startup_timeout)
        except BaseException:
            self.close()
            raise

    def read_dom_state(self, wiki_server: LocalWikiServer | None = None) -> Any:
        wiki_flags = wiki_server.snapshot_flags() if wiki_server else {}
        visited_wiki = bool(wiki_flags.get("visited_wiki_home", False))
        submitted_search = bool(wiki_flags.get("submitted_search", False))
        reached_rust = bool(wiki_flags.get("reached_rust_article", False))
        opened_new_tab = bool(wiki_flags.get("opened_new_tab", False))

        if self.debugging_port is not None:
            try:
                url = f"http://127.0.0.1:{self.debugging_port}/json/list"
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                page_targets = [t for t in targets if t.get("type") == "page"]
                if len(page_targets) >= 2:
                    opened_new_tab = True
                for t in page_targets:
                    t_url = str(t.get("url", ""))
                    if "wikipedia" in t_url.lower() or "/wiki-home" in t_url:
                        visited_wiki = True
                    if "rust_(programming_language)" in t_url.lower():
                        reached_rust = True
                        submitted_search = True
            except Exception:  # noqa: BLE001
                pass

        return _make_dom_state(
            phase_a_visited_wiki_home=visited_wiki,
            phase_a_submitted_search=submitted_search,
            phase_a_reached_rust_article=reached_rust,
            phase_b_opened_new_tab=opened_new_tab,
            repeated_pixel_clicks=0,
        )

    def close(self) -> None:
        _terminate_process_group(self._proc)
        self._proc = None
        if self._user_data_dir is not None:
            shutil.rmtree(self._user_data_dir, ignore_errors=True)
            self._user_data_dir = None

    def __enter__(self) -> "WaylandChromeObserver":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# BridgeOsAdapter TCP JSON Server
# ---------------------------------------------------------------------------

class EvalBridgeTcpServer:
    """Threaded TCP newline-delimited JSON server matching src/os/bridge.rs."""

    def __init__(
        self,
        cdp: CdpClient,
        wiki_server: LocalWikiServer | None = None,
        local_base_url: str = "",
        host: str = "127.0.0.1",
        port: int = 0,
        width: int = VIEWPORT_WIDTH,
        height: int = VIEWPORT_HEIGHT,
        scale: float = VIEWPORT_SCALE,
    ) -> None:
        self.cdp = cdp
        self.wiki_server = wiki_server
        self.local_base_url = local_base_url
        self.width = width
        self.height = height
        self.scale = scale
        self.shm_path = Path(f"/dev/shm/palito_eval_{os.getpid()}_{id(self)}.rgba")

        self._state_lock = threading.Lock()
        self._sequence = 0
        self._last_click: tuple[float, float, str, str] | None = None
        self.repeated_pixel_clicks = 0
        self._latched_visited_wiki = False
        self._latched_submitted_search = False
        self._latched_reached_rust = False
        self._latched_opened_new_tab = False

        self._server = _BridgeTcpServer((host, port), self)
        self.port: int = int(self._server.server_address[1])
        self.address: str = f"{host}:{self.port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="palito-eval-bridge-tcp",
            daemon=True,
        )
        self._started = False

    def start(self) -> None:
        if not self._started:
            self._thread.start()
            self._started = True

    def stop(self) -> None:
        if self._started:
            self._server.shutdown()
            self._thread.join(timeout=3.0)
            self._started = False
        self._server.server_close()
        self._cleanup_shm()

    def _cleanup_shm(self) -> None:
        for p in (self.shm_path, self.shm_path.with_suffix(self.shm_path.suffix + ".tmp")):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    def _refresh_dom_latches(self) -> dict[str, Any]:
        snap = self.cdp.read_page_snapshot()
        url = str(snap.get("url", ""))
        title = str(snap.get("title", ""))
        eval_state = snap.get("evalState") or {}
        if not isinstance(eval_state, dict):
            eval_state = {}

        with self._state_lock:
            if (
                "/wiki-home" in url
                or "wikipedia.org" in url.lower()
                or bool(eval_state.get("visitedWikiHome"))
            ):
                self._latched_visited_wiki = True
            if bool(eval_state.get("submittedSearch")) or "/wiki/Search" in url:
                self._latched_submitted_search = True
            if (
                "rust_(programming_language)" in url.lower()
                or "rust (programming language)" in title.lower()
                or bool(eval_state.get("reachedRustArticle"))
            ):
                self._latched_reached_rust = True
                self._latched_submitted_search = True
            if (
                bool(eval_state.get("openedNewTab"))
                or int(eval_state.get("tabCount") or 1) >= 2
                or ("/newtab" in url and "tab=" in url)
            ):
                self._latched_opened_new_tab = True
        return snap

    def get_dom_state(self) -> Any:
        try:
            self._refresh_dom_latches()
        except Exception:  # noqa: BLE001
            pass

        wiki_flags = self.wiki_server.snapshot_flags() if self.wiki_server else {}
        with self._state_lock:
            return _make_dom_state(
                phase_a_visited_wiki_home=self._latched_visited_wiki
                or bool(wiki_flags.get("visited_wiki_home")),
                phase_a_submitted_search=self._latched_submitted_search
                or bool(wiki_flags.get("submitted_search")),
                phase_a_reached_rust_article=self._latched_reached_rust
                or bool(wiki_flags.get("reached_rust_article")),
                phase_b_opened_new_tab=self._latched_opened_new_tab
                or bool(wiki_flags.get("opened_new_tab")),
                repeated_pixel_clicks=self.repeated_pixel_clicks,
            )

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req.get("op")
        if op == "hello":
            return {
                "ok": True,
                "width": self.width,
                "height": self.height,
                "scale": self.scale,
            }

        if op == "capture":
            with self._state_lock:
                self._sequence += 1
                seq = self._sequence
            w, h = self.cdp.capture_rgba_to_shm(self.shm_path, self.width, self.height)
            self._refresh_dom_latches()
            return {
                "ok": True,
                "width": w,
                "height": h,
                "scale": self.scale,
                "sequence": seq,
                "rgba_path": str(self.shm_path),
            }

        if op == "inject":
            action = req.get("action")
            if not isinstance(action, dict):
                return {"ok": False, "error": "missing or invalid 'action' object"}
            self._dispatch_action(action)
            return {"ok": True}

        if op == "flush":
            return {"ok": True}

        return {"ok": False, "error": f"unsupported bridge op: {op!r}"}

    def _dispatch_action(self, action: dict[str, Any]) -> None:
        kind = action.get("kind")
        if kind == "move":
            self.cdp.mouse_move(float(action["x"]), float(action["y"]))
        elif kind == "click":
            x = float(action["x"])
            y = float(action["y"])
            button = str(action.get("button", "left"))
            before = self._refresh_dom_latches()
            before_url = str(before.get("url", ""))
            before_active = f"{before.get('activeTag', '')}#{before.get('activeId', '')}"

            self.cdp.mouse_click(x, y, button=button)
            time.sleep(0.05)

            after = self._refresh_dom_latches()
            after_url = str(after.get("url", ""))
            after_active = f"{after.get('activeTag', '')}#{after.get('activeId', '')}"

            with self._state_lock:
                if self._last_click is not None:
                    px, py, prev_url, prev_active = self._last_click
                    dist = math.hypot(x - px, y - py)
                    if (
                        dist < REPEATED_CLICK_RADIUS_PX
                        and after_url == prev_url
                        and before_url == prev_url
                        and after_active == prev_active
                    ):
                        self.repeated_pixel_clicks += 1
                self._last_click = (x, y, after_url, after_active)
        elif kind == "double_click":
            self.cdp.mouse_double_click(
                float(action["x"]),
                float(action["y"]),
                button=str(action.get("button", "left")),
            )
            self._refresh_dom_latches()
        elif kind == "mouse_down":
            self.cdp.mouse_down(
                float(action["x"]),
                float(action["y"]),
                button=str(action.get("button", "left")),
            )
        elif kind == "mouse_up":
            self.cdp.mouse_up(
                float(action["x"]),
                float(action["y"]),
                button=str(action.get("button", "left")),
            )
        elif kind == "scroll":
            self.cdp.mouse_scroll(
                float(action.get("x", self.width / 2)),
                float(action.get("y", self.height / 2)),
                float(action.get("dx", 0.0)),
                float(action.get("dy", 0.0)),
            )
        elif kind == "type_text":
            self.cdp.type_text(str(action.get("text", "")))
        elif kind == "key_press":
            self.cdp.key_press(str(action.get("key", "")))
            time.sleep(0.05)
            self._refresh_dom_latches()
        elif kind == "key_combo":
            keys = action.get("keys", [])
            if not isinstance(keys, list):
                raise ValueError("key_combo 'keys' must be a list")
            lower_keys = [str(k).strip().lower() for k in keys]
            if ("ctrl" in lower_keys or "control" in lower_keys) and "t" in lower_keys:
                with self._state_lock:
                    self._latched_opened_new_tab = True
            self.cdp.key_combo([str(k) for k in keys])
            time.sleep(0.05)
            self._refresh_dom_latches()
        elif kind == "wait":
            millis = max(0, min(int(action.get("millis", 0)), 10000))
            time.sleep(millis / 1000.0)
        else:
            raise ValueError(f"unsupported action kind: {kind!r}")

    def __enter__(self) -> "EvalBridgeTcpServer":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


class _BridgeTcpRequestHandler(socketserver.StreamRequestHandler):
    server: "_BridgeTcpServer"

    def handle(self) -> None:
        bridge = self.server.bridge_owner
        while True:
            raw_line = self.rfile.readline()
            if not raw_line:
                break
            try:
                req = json.loads(raw_line.decode("utf-8"))
                if not isinstance(req, dict):
                    resp: dict[str, Any] = {"ok": False, "error": "request must be a JSON object"}
                else:
                    resp = bridge.handle_request(req)
            except Exception as exc:  # noqa: BLE001
                resp = {"ok": False, "error": str(exc)}
            payload = (json.dumps(resp) + "\n").encode("utf-8")
            self.wfile.write(payload)
            self.wfile.flush()


class _BridgeTcpServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        bridge_owner: EvalBridgeTcpServer,
    ) -> None:
        self.bridge_owner = bridge_owner
        super().__init__(server_address, _BridgeTcpRequestHandler)


# ---------------------------------------------------------------------------
# End-to-End Voice + 4K Evaluation Orchestrator
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run emulated-live voice & 4K browser evaluation for palito-dive."
    )
    parser.add_argument(
        "--backend",
        choices=("headless-cdp", "wayland"),
        default="headless-cdp",
        help="Execution backend (default: headless-cdp).",
    )
    parser.add_argument(
        "--allow-live-desktop",
        action="store_true",
        help="Required explicit opt-in to permit --backend wayland on the live desktop.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/tmp/opencode/live-voice-cuda-palito.toml"),
        help="Path to palito.toml model manifest.",
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("./target/release/palito-dive"),
        help="Path to compiled palito-dive binary.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/opencode/scorecard.json"),
        help="Output path for scorecard.json.",
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=Path("tests/fixtures/voice_eval"),
        help="Directory containing cached Chirp3-HD voice .wav fixtures.",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="Navigate to live https://en.wikipedia.org instead of local Wikipedia portal.",
    )
    parser.add_argument(
        "--no-echo-loopback",
        action="store_true",
        help="Disable simulated speaker-to-mic PipeWire echo loopback.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=16,
        help="Maximum steps per instruction passed to palito-dive (default: 16).",
    )
    parser.add_argument(
        "--phase-timeout",
        type=float,
        default=120.0,
        help="Per-phase timeout in seconds (default: 120).",
    )
    return parser.parse_args(argv)


def _drain_line_queue(line_queue: "queue.Queue[str]") -> None:
    """Discard any buffered log lines so subsequent waits only match fresh output."""
    while True:
        try:
            line_queue.get_nowait()
        except queue.Empty:
            return


def _wait_for_log_substring(
    line_queue: "queue.Queue[str]",
    substring: str,
    timeout: float,
    proc: subprocess.Popen[str],
) -> str | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None and line_queue.empty():
            return None
        remaining = min(0.25, max(0.05, deadline - time.monotonic()))
        try:
            line = line_queue.get(timeout=remaining)
        except queue.Empty:
            continue
        if substring in line:
            return line
    return None


def _wait_for_phase_b2_finish(
    line_queue: "queue.Queue[str]",
    b1_started: str | None,
    timeout: float,
    proc: subprocess.Popen[str],
) -> str | None:
    """Wait for Phase B2's `palito-dive finished:` line.

    When Phase B1 started (`b1_started is not None`), Phase B1 may emit either
    `Cancelled` or `Completed` before Phase B2 starts and completes. Requiring
    Phase B2's `starting instruction:` line before accepting `palito-dive finished:`
    guarantees we wait for Phase B2 even when Phase B1 completed normally.
    """
    b2_started = b1_started is None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None and line_queue.empty():
            return None
        remaining = min(0.25, max(0.05, deadline - time.monotonic()))
        try:
            line = line_queue.get(timeout=remaining)
        except queue.Empty:
            continue
        if "starting instruction:" in line:
            b2_started = True
        elif "palito-dive finished:" in line and b2_started:
            return line
    return None


def _shutdown_palito_dive(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    try:
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
    except OSError:
        pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    if args.backend == "wayland" and not args.allow_live_desktop:
        print(
            "ERROR: --backend wayland touches the live desktop and requires "
            "explicit --allow-live-desktop authorization.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    from eval_lib import (  # noqa: PLC0415
        PipeWireVirtualAudio,
        compute_scorecard,
        format_scorecard_table,
        parse_dive_logs,
    )
    from gen_gcp_test_audio import ensure_fixtures  # noqa: PLC0415

    ensure_fixtures(args.fixtures_dir)
    wav_phase_a = args.fixtures_dir / "phase_a_wikipedia_rust.wav"
    wav_phase_b1 = args.fixtures_dir / "phase_b1_scroll.wav"
    wav_phase_b2 = args.fixtures_dir / "phase_b2_new_tab.wav"

    collected_lines: list[str] = []
    playback_windows: list[tuple[float, float]] = []
    line_queue: "queue.Queue[str]" = queue.Queue()
    proc: subprocess.Popen[str] | None = None

    echo_loopback = not args.no_echo_loopback

    with LocalWikiServer() as wiki:
        initial_url = f"{wiki.base_url}/newtab"
        with PipeWireVirtualAudio(echo_loopback=echo_loopback) as audio:
            chrome_session: HeadlessChromeSession | None = None
            bridge_server: EvalBridgeTcpServer | None = None
            wayland_observer: WaylandChromeObserver | None = None

            try:
                cmd = [
                    str(args.binary),
                    "--voice",
                    "--debug",
                    "--max-steps",
                    str(args.max_steps),
                    "--manifest",
                    str(args.manifest),
                ]
                if args.backend == "headless-cdp":
                    chrome_session = HeadlessChromeSession(
                        initial_url=initial_url,
                        local_base_url=wiki.base_url,
                        online=args.online,
                    )
                    chrome_session.start()
                    bridge_server = EvalBridgeTcpServer(
                        cdp=chrome_session.cdp,
                        wiki_server=wiki,
                        local_base_url=wiki.base_url,
                    )
                    bridge_server.start()
                    cmd.extend(["--eval-bridge", bridge_server.address, "--no-gui"])
                else:
                    wayland_observer = WaylandChromeObserver(initial_url=initial_url)
                    wayland_observer.start()

                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=audio.child_env(),
                )

                def _reader() -> None:
                    assert proc is not None and proc.stdout is not None
                    for raw_line in proc.stdout:
                        line = raw_line.rstrip("\n")
                        collected_lines.append(line)
                        line_queue.put(line)
                        print(line, flush=True)

                reader_thread = threading.Thread(
                    target=_reader,
                    name="palito-dive-log-reader",
                    daemon=True,
                )
                reader_thread.start()

                # 1. Wait for mic noise floor calibration, then verify PipeWire isolation fail-closed
                calibrated = _wait_for_log_substring(
                    line_queue,
                    "mic noise floor calibrated:",
                    timeout=min(args.phase_timeout, 60.0),
                    proc=proc,
                )
                if calibrated is None:
                    raise RuntimeError("Timed out waiting for 'mic noise floor calibrated:'")
                audio.verify_or_isolate_pid(proc.pid)

                # 2. Phase A: Wikipedia -> search Rust programming language
                _drain_line_queue(line_queue)
                playback_windows.append(audio.play_wav(wav_phase_a))
                _wait_for_log_substring(
                    line_queue,
                    "palito-dive finished:",
                    timeout=args.phase_timeout,
                    proc=proc,
                )
                # Allow TTS confirmation + echo-guard observation window
                _wait_for_log_substring(
                    line_queue,
                    "TTS spoke",
                    timeout=10.0,
                    proc=proc,
                )
                time.sleep(1.8)

                # 3. Phase B1: Scroll down to the syntax section -> preempt mid-step with Phase B2
                _drain_line_queue(line_queue)
                playback_windows.append(audio.play_wav(wav_phase_b1))
                b1_started = _wait_for_log_substring(
                    line_queue,
                    "starting instruction:",
                    timeout=30.0,
                    proc=proc,
                )
                playback_windows.append(audio.play_wav(wav_phase_b2))

                # Wait for Phase B2 completion (even if B1 finished with Completed or Cancelled)
                _wait_for_phase_b2_finish(
                    line_queue,
                    b1_started=b1_started,
                    timeout=args.phase_timeout,
                    proc=proc,
                )

                _wait_for_log_substring(
                    line_queue,
                    "TTS spoke",
                    timeout=10.0,
                    proc=proc,
                )
                time.sleep(1.6)

                if bridge_server is not None:
                    dom_state = bridge_server.get_dom_state()
                elif wayland_observer is not None:
                    dom_state = wayland_observer.read_dom_state(wiki_server=wiki)
                else:
                    dom_state = _make_dom_state(
                        phase_a_visited_wiki_home=False,
                        phase_a_submitted_search=False,
                        phase_a_reached_rust_article=False,
                        phase_b_opened_new_tab=False,
                        repeated_pixel_clicks=0,
                    )

                _shutdown_palito_dive(proc)
                proc = None
                reader_thread.join(timeout=3.0)
            finally:
                _shutdown_palito_dive(proc)
                if bridge_server is not None:
                    bridge_server.stop()
                if chrome_session is not None:
                    chrome_session.close()
                if wayland_observer is not None:
                    wayland_observer.close()

    log_summary = parse_dive_logs(collected_lines)
    scorecard = compute_scorecard(log_summary, dom_state, playback_windows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
    print(format_scorecard_table(scorecard))
    print(f"Scorecard written to: {args.out}")
    return scorecard


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.backend == "wayland" and not args.allow_live_desktop:
        print(
            "ERROR: --backend wayland requires explicit --allow-live-desktop.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    def _handle_signal(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"Received signal {signum}")

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_signal)
    try:
        scorecard = run_evaluation(args)
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)

    return 0 if scorecard.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
