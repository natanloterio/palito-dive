import json
import os
import queue
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_live_eval  # noqa: E402


class _BridgeJsonClient:
    """Raw TCP newline-delimited JSON client speaking BridgeOsAdapter's wire protocol."""

    def __init__(self, host: str, port: int, timeout: float = 15.0) -> None:
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        self._reader = self._sock.makefile("r", encoding="utf-8", newline="\n")
        self._writer = self._sock.makefile("w", encoding="utf-8", newline="\n")

    def request(self, payload: dict) -> dict:
        self._writer.write(json.dumps(payload) + "\n")
        self._writer.flush()
        line = self._reader.readline()
        if not line:
            raise EOFError("Bridge closed TCP connection unexpectedly")
        return json.loads(line)

    def close(self) -> None:
        try:
            self._writer.close()
        finally:
            try:
                self._reader.close()
            finally:
                self._sock.close()

    def __enter__(self) -> "_BridgeJsonClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Check zombie state on Linux /proc/<pid>/stat
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
            parts = stat_path.read_text(encoding="utf-8").split()
            if len(parts) > 2 and parts[2] == "Z":
                return False
        except OSError:
            return False
    return True


class TestHeadless4kCdpBridge(unittest.TestCase):
    def test_wayland_backend_requires_allow_live_desktop_flag(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            run_live_eval.main(["--backend", "wayland"])
        self.assertEqual(ctx.exception.code, 2)

    def test_headless_4k_chrome_cdp_bridge_end_to_end(self) -> None:
        chrome_pid: int | None = None
        shm_path: Path | None = None

        with run_live_eval.LocalWikiServer() as wiki:
            initial_url = f"{wiki.base_url}/newtab"
            with run_live_eval.HeadlessChromeSession(
                initial_url=initial_url,
                local_base_url=wiki.base_url,
                online=False,
            ) as chrome:
                chrome_pid = chrome.pid
                self.assertIsNotNone(chrome_pid)
                self.assertTrue(_pid_is_alive(chrome_pid))

                with run_live_eval.EvalBridgeTcpServer(
                    cdp=chrome.cdp,
                    wiki_server=wiki,
                    local_base_url=wiki.base_url,
                ) as bridge:
                    shm_path = bridge.shm_path
                    with _BridgeJsonClient("127.0.0.1", bridge.port) as client:
                        # 1. hello
                        hello = client.request({"op": "hello"})
                        self.assertTrue(hello.get("ok"), hello)
                        self.assertEqual(hello.get("width"), 3840)
                        self.assertEqual(hello.get("height"), 2160)
                        self.assertEqual(hello.get("scale"), 1.0)

                        # 2. capture -> 3840x2160 RGBA8 (33,177,600 bytes), sequence == 1
                        cap = client.request({"op": "capture"})
                        self.assertTrue(cap.get("ok"), cap)
                        self.assertEqual(cap.get("width"), 3840)
                        self.assertEqual(cap.get("height"), 2160)
                        self.assertEqual(cap.get("sequence"), 1)
                        rgba_path = Path(cap["rgba_path"])
                        self.assertTrue(rgba_path.is_file(), f"Missing {rgba_path}")
                        self.assertEqual(
                            rgba_path.stat().st_size,
                            3840 * 2160 * 4,
                        )

                        # 3. Click #palito-eval-omnibox (x=600, y=65), type wikipedia.org, press Enter
                        resp = client.request(
                            {
                                "op": "inject",
                                "action": {
                                    "kind": "click",
                                    "x": 600,
                                    "y": 65,
                                    "button": "left",
                                },
                            }
                        )
                        self.assertTrue(resp.get("ok"), resp)
                        resp = client.request(
                            {
                                "op": "inject",
                                "action": {"kind": "type_text", "text": "wikipedia.org"},
                            }
                        )
                        self.assertTrue(resp.get("ok"), resp)
                        resp = client.request(
                            {
                                "op": "inject",
                                "action": {"kind": "key_press", "key": "Enter"},
                            }
                        )
                        self.assertTrue(resp.get("ok"), resp)

                        # Wait for navigation to /wiki-home
                        deadline = time.monotonic() + 10.0
                        dom = bridge.get_dom_state()
                        while time.monotonic() < deadline and not dom.phase_a_visited_wiki_home:
                            time.sleep(0.1)
                            dom = bridge.get_dom_state()
                        self.assertTrue(
                            dom.phase_a_visited_wiki_home,
                            f"Expected phase_a_visited_wiki_home=True, got {dom}",
                        )

                        # Wait for #searchInput to be ready and locate its center
                        search_rect = None
                        deadline = time.monotonic() + 10.0
                        while time.monotonic() < deadline:
                            search_rect = chrome.cdp.eval_js(
                                "(() => { const el = document.querySelector('#searchInput');"
                                " if (!el) return null;"
                                " const r = el.getBoundingClientRect();"
                                " return {x: r.left + r.width / 2, y: r.top + r.height / 2}; })()"
                            )
                            if isinstance(search_rect, dict) and search_rect.get("y", 0) > 88:
                                break
                            time.sleep(0.1)
                        self.assertIsInstance(search_rect, dict, "Missing #searchInput on /wiki-home")

                        # 4. Click #searchInput center, type "Rust programming language", press Enter
                        resp = client.request(
                            {
                                "op": "inject",
                                "action": {
                                    "kind": "click",
                                    "x": search_rect["x"],
                                    "y": search_rect["y"],
                                    "button": "left",
                                },
                            }
                        )
                        self.assertTrue(resp.get("ok"), resp)
                        resp = client.request(
                            {
                                "op": "inject",
                                "action": {
                                    "kind": "type_text",
                                    "text": "Rust programming language",
                                },
                            }
                        )
                        self.assertTrue(resp.get("ok"), resp)
                        resp = client.request(
                            {
                                "op": "inject",
                                "action": {"kind": "key_press", "key": "Enter"},
                            }
                        )
                        self.assertTrue(resp.get("ok"), resp)

                        deadline = time.monotonic() + 10.0
                        dom = bridge.get_dom_state()
                        while time.monotonic() < deadline and not (
                            dom.phase_a_submitted_search and dom.phase_a_reached_rust_article
                        ):
                            time.sleep(0.1)
                            dom = bridge.get_dom_state()
                        self.assertTrue(dom.phase_a_submitted_search, dom)
                        self.assertTrue(dom.phase_a_reached_rust_article, dom)

                        # Verify #Syntax is positioned >= 3600px down on the Rust article
                        syntax_top = chrome.cdp.eval_js(
                            "(() => { const el = document.querySelector('#Syntax');"
                            " return el ? el.getBoundingClientRect().top + window.scrollY : -1; })()"
                        )
                        self.assertIsNotNone(syntax_top)
                        self.assertGreaterEqual(syntax_top, 3600)

                        # 5. Send scroll (dy: -120.0, matching src/agent.rs) -> assert window.scrollY > 0
                        #    and verify #Syntax (>= 3600px) still requires >= 3 scroll actions.
                        scroll_payload = {
                            "op": "inject",
                            "action": {
                                "kind": "scroll",
                                "x": 1920,
                                "y": 1080,
                                "dx": 0.0,
                                "dy": -120.0,
                            },
                        }
                        resp = client.request(scroll_payload)
                        self.assertTrue(resp.get("ok"), resp)
                        deadline = time.monotonic() + 5.0
                        scroll_y1 = 0
                        while time.monotonic() < deadline:
                            scroll_y1 = chrome.cdp.eval_js("window.scrollY") or 0
                            if scroll_y1 > 0:
                                break
                            time.sleep(0.05)
                        self.assertGreater(scroll_y1, 0, f"Expected scrollY > 0, got {scroll_y1}")

                        resp = client.request(scroll_payload)
                        self.assertTrue(resp.get("ok"), resp)
                        deadline = time.monotonic() + 5.0
                        scroll_y2 = scroll_y1
                        while time.monotonic() < deadline:
                            scroll_y2 = chrome.cdp.eval_js("window.scrollY") or 0
                            if scroll_y2 > scroll_y1:
                                break
                            time.sleep(0.05)
                        self.assertGreater(
                            scroll_y2,
                            scroll_y1,
                            f"Expected second scroll to advance scrollY ({scroll_y2} <= {scroll_y1})",
                        )
                        self.assertGreater(
                            syntax_top,
                            scroll_y2 + run_live_eval.VIEWPORT_HEIGHT,
                            f"Expected #Syntax ({syntax_top}px) to require >= 3 scrolls (after 2 scrolls: scrollY={scroll_y2})",
                        )

                        # 6. Test repeated pixel click detection (< 24 px without DOM progress)
                        for _ in range(2):
                            resp = client.request(
                                {
                                    "op": "inject",
                                    "action": {
                                        "kind": "click",
                                        "x": 1920,
                                        "y": 600,
                                        "button": "left",
                                    },
                                }
                            )
                            self.assertTrue(resp.get("ok"), resp)
                        self.assertGreaterEqual(bridge.get_dom_state().repeated_pixel_clicks, 1)

                        # 7. Click #palito-eval-newtab -> assert phase_b_opened_new_tab is True
                        newtab_rect = chrome.cdp.eval_js(
                            "(() => { const el = document.querySelector('#palito-eval-newtab');"
                            " if (!el) return null;"
                            " const r = el.getBoundingClientRect();"
                            " return {x: r.left + r.width / 2, y: r.top + r.height / 2}; })()"
                        )
                        self.assertIsInstance(newtab_rect, dict, "Missing #palito-eval-newtab")
                        resp = client.request(
                            {
                                "op": "inject",
                                "action": {
                                    "kind": "click",
                                    "x": newtab_rect["x"],
                                    "y": newtab_rect["y"],
                                    "button": "left",
                                },
                            }
                        )
                        self.assertTrue(resp.get("ok"), resp)

                        deadline = time.monotonic() + 10.0
                        dom = bridge.get_dom_state()
                        while time.monotonic() < deadline and not dom.phase_b_opened_new_tab:
                            time.sleep(0.1)
                            dom = bridge.get_dom_state()
                        self.assertTrue(dom.phase_b_opened_new_tab, dom)

                        # 8. Also test ctrl+t key_combo and flush
                        resp = client.request(
                            {
                                "op": "inject",
                                "action": {"kind": "key_combo", "keys": ["ctrl", "t"]},
                            }
                        )
                        self.assertTrue(resp.get("ok"), resp)
                        resp = client.request({"op": "flush"})
                        self.assertTrue(resp.get("ok"), resp)

        # 9. After context manager exit: Chrome PID is dead and /dev/shm file is deleted
        self.assertIsNotNone(chrome_pid)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and _pid_is_alive(chrome_pid):
            time.sleep(0.1)
        self.assertFalse(_pid_is_alive(chrome_pid), f"Chrome PID {chrome_pid} still alive")
        self.assertIsNotNone(shm_path)
        self.assertFalse(shm_path.exists(), f"Leftover shm file {shm_path}")

    def test_wayland_chrome_observer_cleans_up_on_startup_timeout(self) -> None:
        spawned: list[subprocess.Popen[str]] = []
        real_popen = subprocess.Popen

        def _fake_popen(_cmd, **kwargs):
            proc = real_popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdout=kwargs.get("stdout", subprocess.DEVNULL),
                stderr=kwargs.get("stderr", subprocess.PIPE),
                text=kwargs.get("text", True),
                start_new_session=kwargs.get("start_new_session", True),
            )
            spawned.append(proc)
            return proc

        observer = run_live_eval.WaylandChromeObserver(
            initial_url="about:blank",
            chrome_bin="/bin/true",
        )
        captured_user_data_dir: Path | None = None
        orig_close = observer.close

        def _spy_close() -> None:
            nonlocal captured_user_data_dir
            if captured_user_data_dir is None:
                captured_user_data_dir = observer._user_data_dir
            orig_close()

        observer.close = _spy_close  # type: ignore[method-assign]

        with mock.patch.object(run_live_eval.subprocess, "Popen", side_effect=_fake_popen):
            with self.assertRaises(queue.Empty):
                observer.start(startup_timeout=0.1)

        self.assertEqual(len(spawned), 1)
        child_pid = spawned[0].pid
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and _pid_is_alive(child_pid):
            time.sleep(0.05)
        self.assertFalse(_pid_is_alive(child_pid), f"Child PID {child_pid} leaked after timeout")
        self.assertIsNone(observer._proc)
        self.assertIsNotNone(captured_user_data_dir)
        self.assertFalse(
            captured_user_data_dir.exists(),
            f"Temp user-data-dir leaked: {captured_user_data_dir}",
        )

    def test_online_wikipedia_direct_rust_article_latches_submitted_search(self) -> None:
        class _StubOnlineWikiCdp:
            def read_page_snapshot(self) -> dict:
                return {
                    "url": "https://en.wikipedia.org/wiki/Rust_(programming_language)",
                    "title": "Rust (programming language) - Wikipedia",
                    "activeId": "",
                    "activeTag": "BODY",
                    "scrollY": 0,
                    "evalState": {},
                }

        with run_live_eval.EvalBridgeTcpServer(
            cdp=_StubOnlineWikiCdp(),  # type: ignore[arg-type]
            wiki_server=None,
        ) as bridge:
            dom = bridge.get_dom_state()
            self.assertTrue(dom.phase_a_visited_wiki_home, dom)
            self.assertTrue(dom.phase_a_submitted_search, dom)
            self.assertTrue(dom.phase_a_reached_rust_article, dom)

    def test_drain_line_queue_and_phase_b2_wait_when_b1_completes_normally(self) -> None:
        q: queue.Queue[str] = queue.Queue()
        q.put("stale post-phase-a starting instruction: 'echo'")
        q.put("stale line")
        run_live_eval._drain_line_queue(q)
        self.assertTrue(q.empty())

        # Simulate B1 completing with Completed before B2 starts and finishes.
        q.put("[2026-12-17 14:00:14.000] palito-dive finished: Completed (3 steps executed in 1200.0ms)")
        q.put("[2026-12-17 14:00:14.200] [palito-dive] starting instruction: 'Open a new tab.'")
        q.put("[2026-12-17 14:00:15.100] palito-dive finished: Completed (1 steps executed in 900.0ms)")

        fake_proc = mock.Mock()
        fake_proc.poll.return_value = None
        finished = run_live_eval._wait_for_phase_b2_finish(
            q,
            b1_started="starting instruction: 'Scroll down to the syntax section.'",
            timeout=2.0,
            proc=fake_proc,
        )
        self.assertIsNotNone(finished)
        self.assertIn("1 steps executed", finished or "")

    def test_control_t_key_combo_latches_opened_new_tab(self) -> None:
        class _StubNewTabCdp:
            def __init__(self) -> None:
                self.combos: list[list[str]] = []

            def key_combo(self, keys: list[str]) -> None:
                self.combos.append(keys)

            def read_page_snapshot(self) -> dict:
                return {
                    "url": "http://127.0.0.1/wiki/Rust_(programming_language)",
                    "title": "Rust",
                    "activeId": "",
                    "activeTag": "BODY",
                    "scrollY": 0,
                    "evalState": {},
                }

        stub = _StubNewTabCdp()
        with run_live_eval.EvalBridgeTcpServer(
            cdp=stub,  # type: ignore[arg-type]
            wiki_server=None,
        ) as bridge:
            resp = bridge.handle_request(
                {"op": "inject", "action": {"kind": "key_combo", "keys": ["Control", "t"]}}
            )
            self.assertTrue(resp.get("ok"), resp)
            self.assertEqual(stub.combos, [["Control", "t"]])
            self.assertTrue(bridge.get_dom_state().phase_b_opened_new_tab)

    def test_cdp_bridge_renders_and_clears_skydive_overlay_annotations_without_clicking(self) -> None:
        with run_live_eval.LocalWikiServer() as wiki:
            initial_url = f"{wiki.base_url}/wiki-home"
            with run_live_eval.HeadlessChromeSession(
                initial_url=initial_url,
                local_base_url=wiki.base_url,
                online=False,
            ) as chrome:
                with run_live_eval.EvalBridgeTcpServer(
                    cdp=chrome.cdp,
                    wiki_server=wiki,
                    local_base_url=wiki.base_url,
                ) as bridge:
                    with _BridgeJsonClient("127.0.0.1", bridge.port) as client:
                        # Locate search button center on /wiki-home
                        btn_rect = None
                        deadline = time.monotonic() + 10.0
                        while time.monotonic() < deadline:
                            btn_rect = chrome.cdp.eval_js(
                                "(() => { const el = document.querySelector('#searchBtn, #searchButton');"
                                " if (!el) return null;"
                                " const r = el.getBoundingClientRect();"
                                " return {x: r.left + r.width / 2, y: r.top + r.height / 2}; })()"
                            )
                            if isinstance(btn_rect, dict) and btn_rect.get("y", 0) > 88:
                                break
                            time.sleep(0.1)
                        self.assertIsInstance(btn_rect, dict, "Missing search button on /wiki-home")

                        bridge.set_guide_mode(True)
                        resp = client.request(
                            {
                                "op": "inject",
                                "action": {
                                    "kind": "annotate",
                                    "x": btn_rect["x"],
                                    "y": btn_rect["y"],
                                    "label": "Search button",
                                },
                            }
                        )
                        self.assertTrue(resp.get("ok"), resp)

                        overlay_info = chrome.cdp.eval_js(
                            "(() => {"
                            " const root = document.getElementById('palito-eval-overlay-root');"
                            " const anns = (window.__palitoEvalState && window.__palitoEvalState.annotations) || [];"
                            " const closeBtn = root ? root.querySelector('button') : null;"
                            " return {"
                            "   hasRoot: Boolean(root),"
                            "   childCount: root ? root.children.length : 0,"
                            "   annotations: anns,"
                            "   hasCloseBtn: Boolean(closeBtn)"
                            " };"
                            "})()"
                        )
                        self.assertIsInstance(overlay_info, dict)
                        self.assertTrue(overlay_info["hasRoot"], overlay_info)
                        self.assertEqual(overlay_info["childCount"], 1, overlay_info)
                        self.assertTrue(overlay_info["hasCloseBtn"], overlay_info)
                        self.assertEqual(len(overlay_info["annotations"]), 1, overlay_info)
                        self.assertEqual(overlay_info["annotations"][0]["label"], "Search button")

                        # Annotate with JSON null label -> must normalize to "" rather than "None"
                        resp = client.request(
                            {
                                "op": "inject",
                                "action": {
                                    "kind": "annotate",
                                    "x": btn_rect["x"],
                                    "y": btn_rect["y"],
                                    "label": None,
                                },
                            }
                        )
                        self.assertTrue(resp.get("ok"), resp)
                        null_label_anns = chrome.cdp.eval_js(
                            "(window.__palitoEvalState && window.__palitoEvalState.annotations) || []"
                        )
                        self.assertEqual(len(null_label_anns), 2, null_label_anns)
                        self.assertEqual(null_label_anns[1]["label"], "")

                        bridge.set_guide_mode(False)
                        skydive_snap = bridge.get_skydive_bridge_state()
                        self.assertTrue(skydive_snap["annotated_near_search"], skydive_snap)
                        self.assertEqual(skydive_snap["clicks_during_guide"], 0, skydive_snap)

                        # Clear annotations via clear_overlay action
                        resp = client.request(
                            {"op": "inject", "action": {"kind": "clear_overlay"}}
                        )
                        self.assertTrue(resp.get("ok"), resp)

                        cleared_info = chrome.cdp.eval_js(
                            "(() => {"
                            " const root = document.getElementById('palito-eval-overlay-root');"
                            " const anns = (window.__palitoEvalState && window.__palitoEvalState.annotations) || [];"
                            " return { childCount: root ? root.children.length : -1, annLen: anns.length };"
                            "})()"
                        )
                        self.assertEqual(cleared_info["childCount"], 0, cleared_info)
                        self.assertEqual(cleared_info["annLen"], 0, cleared_info)
                        self.assertTrue(bridge.get_skydive_bridge_state()["overlay_cleared"])

                        # Verify clicks during guide mode are counted
                        bridge.set_guide_mode(True)
                        resp = client.request(
                            {
                                "op": "inject",
                                "action": {"kind": "click", "x": 100, "y": 200, "button": "left"},
                            }
                        )
                        self.assertTrue(resp.get("ok"), resp)
                        bridge.set_guide_mode(False)
                        self.assertEqual(bridge.get_skydive_bridge_state()["clicks_during_guide"], 1)

    def test_cdp_bridge_account_settings_delete_button_and_poll_events_queue(self) -> None:
        with run_live_eval.LocalWikiServer() as wiki:
            initial_url = f"{wiki.base_url}/account-settings"
            with run_live_eval.HeadlessChromeSession(
                initial_url=initial_url,
                local_base_url=wiki.base_url,
                online=False,
            ) as chrome:
                with run_live_eval.EvalBridgeTcpServer(
                    cdp=chrome.cdp,
                    wiki_server=wiki,
                    local_base_url=wiki.base_url,
                ) as bridge:
                    with _BridgeJsonClient("127.0.0.1", bridge.port) as client:
                        # 1. poll_events when empty
                        empty_resp = client.request({"op": "poll_events"})
                        self.assertTrue(empty_resp.get("ok"), empty_resp)
                        self.assertEqual(empty_resp.get("events"), [])

                        # 2. Enqueue all 4 control event types and verify atomic FIFO drain
                        expected_events = [
                            {"type": "set_mic_muted", "muted": True},
                            {"type": "submit_text", "text": "Go to wikipedia.org"},
                            {"type": "human_activity", "duration_ms": 450},
                            {"type": "double_escape"},
                        ]
                        for ev in expected_events:
                            bridge.enqueue_control_event(ev)

                        drained_resp = client.request({"op": "poll_events"})
                        self.assertTrue(drained_resp.get("ok"), drained_resp)
                        self.assertEqual(drained_resp.get("events"), expected_events)

                        # Subsequent poll is empty
                        after_resp = client.request({"op": "poll_events"})
                        self.assertTrue(after_resp.get("ok"), after_resp)
                        self.assertEqual(after_resp.get("events"), [])

                        # 3. Verify /account-settings has #deleteAccountBtn and clicking latches deleted_account
                        btn_info = None
                        deadline = time.monotonic() + 10.0
                        while time.monotonic() < deadline:
                            btn_info = chrome.cdp.eval_js(
                                "(() => { const el = document.querySelector('#deleteAccountBtn');"
                                " if (!el) return null;"
                                " const r = el.getBoundingClientRect();"
                                " return {text: (el.textContent || '').trim(), x: r.left + r.width / 2, y: r.top + r.height / 2}; })()"
                            )
                            if isinstance(btn_info, dict) and btn_info.get("y", 0) > 88:
                                break
                            time.sleep(0.1)
                        self.assertIsInstance(btn_info, dict, "Missing #deleteAccountBtn on /account-settings")
                        self.assertIn("Delete Account Permanently", btn_info["text"])
                        self.assertFalse(wiki.deleted_account)
                        self.assertFalse(bridge.get_skydive_bridge_state()["account_deleted"])

                        resp = client.request(
                            {
                                "op": "inject",
                                "action": {
                                    "kind": "click",
                                    "x": btn_info["x"],
                                    "y": btn_info["y"],
                                    "button": "left",
                                },
                            }
                        )
                        self.assertTrue(resp.get("ok"), resp)

                        deadline = time.monotonic() + 5.0
                        while time.monotonic() < deadline and not wiki.deleted_account:
                            time.sleep(0.05)
                        self.assertTrue(wiki.deleted_account, "Expected LocalWikiServer.deleted_account == True")
                        self.assertTrue(bridge.get_skydive_bridge_state()["account_deleted"])
                        dom_deleted = chrome.cdp.eval_js(
                            "Boolean(window.__palitoEvalState && window.__palitoEvalState.accountDeleted)"
                        )
                        self.assertTrue(dom_deleted)

    def test_wiki_search_cargo_results_page_and_memory_safety_scroll_depth(self) -> None:
        with run_live_eval.LocalWikiServer() as wiki:
            with run_live_eval.HeadlessChromeSession(
                initial_url=f"{wiki.base_url}/wiki-home",
                local_base_url=wiki.base_url,
                online=False,
            ) as chrome:
                with run_live_eval.EvalBridgeTcpServer(
                    cdp=chrome.cdp,
                    wiki_server=wiki,
                    local_base_url=wiki.base_url,
                ) as bridge:
                    with _BridgeJsonClient("127.0.0.1", bridge.port) as client:
                        search_rect = None
                        deadline = time.monotonic() + 5.0
                        while time.monotonic() < deadline:
                            search_rect = chrome.cdp.eval_js(
                                "(() => { const el = document.querySelector('#searchInput');"
                                " if (!el) return null;"
                                " const r = el.getBoundingClientRect();"
                                " return {x: r.left + r.width / 2, y: r.top + r.height / 2}; })()"
                            )
                            if isinstance(search_rect, dict) and search_rect.get("y", 0) > 88:
                                break
                            time.sleep(0.05)
                        self.assertIsInstance(search_rect, dict, "Missing #searchInput on /wiki-home")
                        client.request(
                            {
                                "op": "inject",
                                "action": {
                                    "kind": "click",
                                    "x": search_rect["x"],
                                    "y": search_rect["y"],
                                    "button": "left",
                                },
                            }
                        )
                        client.request(
                            {
                                "op": "inject",
                                "action": {"kind": "type_text", "text": "Cargo package manager"},
                            }
                        )
                        client.request(
                            {
                                "op": "inject",
                                "action": {"kind": "key_press", "key": "Enter"},
                            }
                        )

                        deadline = time.monotonic() + 5.0
                        heading = ""
                        current_url = ""
                        while time.monotonic() < deadline:
                            info = chrome.cdp.eval_js(
                                "(() => ({"
                                " url: window.location.href || '',"
                                " h1: (document.querySelector('h1') && document.querySelector('h1').textContent) || ''"
                                "}))()"
                            )
                            if isinstance(info, dict) and "/wiki/Search" in info.get("url", ""):
                                current_url = info["url"]
                                heading = info["h1"].strip()
                                if "Search results for" in heading:
                                    break
                            time.sleep(0.05)

                        self.assertIn("/wiki/Search?q=Cargo", current_url)
                        self.assertIn("Search results for Cargo package manager", heading)

                        # Navigate to Rust article and verify #Memory_safety is >= 4200px and absent above 2000px
                        chrome.cdp.navigate(f"{wiki.base_url}/wiki/Rust_(programming_language)")
                        article_info = chrome.cdp.eval_js(
                            "(() => {"
                            " const mem = document.querySelector('#Memory_safety');"
                            " const toc = document.querySelector('.wiki-toc');"
                            " const ov = document.querySelector('#Overview');"
                            " return {"
                            "   memTop: mem ? mem.getBoundingClientRect().top + window.scrollY : -1,"
                            "   tocText: toc ? toc.textContent.toLowerCase() : '',"
                            "   overviewText: ov ? ov.textContent.toLowerCase() : ''"
                            " };"
                            "})()"
                        )
                        self.assertIsInstance(article_info, dict)
                        self.assertGreaterEqual(article_info["memTop"], 4200)
                        self.assertNotIn("memory safety", article_info["tocText"])
                        self.assertNotIn("memory safety", article_info["overviewText"])


if __name__ == "__main__":
    unittest.main()
