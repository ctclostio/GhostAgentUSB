"""Batch D1 pieces that need no browser: key chords for press_keys_web, the screenshot size in whole
tiles, the stall check, the "header" observation text, reader_mode's pages and download names."""

import os
import unittest
import unittest.mock as mock
from pathlib import Path

import helpers
from agent_support import AGENT, patch_agent, quiet, scratch_paths, settings


class KeyChordTests(unittest.TestCase):
    def keys(self, text):
        return AGENT.parse_keys(text)

    def test_spaces_around_plus_belong_to_the_chord(self):
        self.assertEqual(self.keys("ctrl + c"), ["Control+c"])
        self.assertEqual(self.keys("shift + tab"), ["Shift+Tab"])
        self.assertEqual(self.keys("command + l"), ["Control+l"])
        self.assertEqual(self.keys("ctrl+shift+t"), ["Control+Shift+T"])

    def test_a_json_list_is_one_chord(self):
        self.assertEqual(self.keys('["ctrl","a"]'), ["Control+a"])
        self.assertEqual(self.keys('["Control", "Shift", "k"]'), ["Control+Shift+K"])

    def test_page_down_as_two_words(self):
        self.assertEqual(self.keys("Page Down"), ["PageDown"])
        self.assertEqual(self.keys("page up"), ["PageUp"])
        self.assertEqual(self.keys("pagedown"), ["PageDown"])

    def test_several_presses(self):
        self.assertEqual(self.keys("Tab Tab Enter"), ["Tab", "Tab", "Enter"])
        self.assertEqual(self.keys("  esc   "), ["Escape"])
        self.assertEqual(self.keys("Control++"), ["Control++"])
        self.assertEqual(self.keys("F5"), ["F5"])

    def test_shift_with_a_letter_types_the_capital(self):
        # Playwright types exactly the character it is given: Shift+v would type a lower-case v.
        self.assertEqual(self.keys("shift+v"), ["Shift+V"])
        self.assertEqual(self.keys("ctrl+A"), ["Control+a"])

    def test_key_names_in_any_case_get_playwrights_spelling(self):
        # Playwright's names are case-sensitive: "Contextmenu" is an unknown key to it.
        for name in AGENT.KNOWN_KEYS.values():
            self.assertEqual(self.keys(name.lower()), [name])
        self.assertEqual(self.keys("shift + contextmenu"), ["Shift+ContextMenu"])

    def test_an_unknown_key_presses_nothing(self):
        for text in ("Foo", "ctrl + foo", "Tab Bogus"):
            with self.assertRaises(AGENT.BadKeys) as cm:
                self.keys(text)
            self.assertIn("nothing was pressed", str(cm.exception))
            self.assertIn("PageDown", str(cm.exception))  # the valid names are listed
        with self.assertRaises(AGENT.BadKeys):
            self.keys("   ")


class SnapTests(unittest.TestCase):
    def check(self, size):
        w, h, ok = size
        self.assertTrue(ok)
        self.assertEqual((w % 32, h % 32), (0, 0))
        self.assertGreaterEqual((w // 32) * (h // 32), AGENT.MIN_IMAGE_TILES)

    def test_1280x800_becomes_1280x832(self):
        size = AGENT.snap_viewport_size(1280, 800)
        self.assertEqual(size, (1280, 832, True))
        self.check(size)

    def test_a_short_laptop_screen(self):
        # A 1920x1080 screen at 125% leaves a page area of about 1536x730.
        self.assertEqual(AGENT.snap_viewport_size(1536, 730, 1536, 730), (1536, 704, True))
        self.assertEqual(AGENT.snap_viewport_size(1280, 800, 1536, 730), (1504, 704, True))
        self.check(AGENT.snap_viewport_size(1280, 800, 1536, 730))

    def test_a_big_request_is_only_rounded_down(self):
        self.assertEqual(AGENT.snap_viewport_size(1920, 1080), (1920, 1056, True))

    def test_a_screen_too_small_for_whole_tiles(self):
        self.assertEqual(AGENT.snap_viewport_size(1280, 800, 800, 600), (800, 600, False))

    def test_the_browser_aims_for_the_snapped_size_only_when_asked(self):
        plain = AGENT.Browser(dict(AGENT.DEFAULT_SETTINGS), headless=True)
        self.assertEqual((plain.w, plain.h), (1280, 800))
        snapped = AGENT.Browser(dict(AGENT.DEFAULT_SETTINGS, snap_viewport=True), headless=True)
        self.assertEqual((snapped.w, snapped.h), (1280, 832))


class StallTests(unittest.TestCase):
    def test_the_same_action_three_times(self):
        s = AGENT.StallDetector()
        a = AGENT.action_signature("click_web", {"element": "Load more", "x": 500, "y": 600})
        self.assertEqual(s.record(a, "p1", False), 0)
        self.assertEqual(s.record(a, "p1", False), 0)
        self.assertEqual(s.record(a, "p1", False), 3)
        self.assertEqual(s.record(a, "p1", False), 0)  # counted again from zero after an alert

    def test_five_unchanged_steps_in_a_row(self):
        s = AGENT.StallDetector()
        got = [s.record(AGENT.action_signature("click_web", {"x": 100 * i, "y": 0}), "p", False) for i in range(5)]
        self.assertEqual(got, [0, 0, 0, 0, 5])

    def test_a_change_starts_over_and_unknown_counts_neither_way(self):
        s = AGENT.StallDetector()
        a = AGENT.action_signature("scroll_web", {"direction": "down"})
        s.record(a, "p", False)
        s.record(a, "p", None)
        s.record(a, "p", False)
        s.record(a, "q", True)
        self.assertEqual(s.record(a, "q", False), 0)
        self.assertEqual(s.unchanged, 1)

    def test_coming_back_to_a_page_already_seen_is_no_progress(self):
        s = AGENT.StallDetector()
        go = AGENT.action_signature("go_to_web", {"url": "x"})
        self.assertEqual(s.record(go, "b", True, before="a"), 0)  # b is new
        self.assertEqual(s.unchanged, 0)
        got = [s.record(go, "a" if i % 2 == 0 else "b", True, before="b" if i % 2 == 0 else "a") for i in range(5)]
        self.assertEqual(got, [0, 0, 0, 0, 5])
        self.assertEqual(s.record(go, "c", True, before="b"), 0)  # somewhere new starts over
        self.assertEqual(s.unchanged, 0)

    def test_a_change_that_cannot_be_read_counts_as_progress_and_reset_forgets_pages(self):
        s = AGENT.StallDetector()
        a = AGENT.action_signature("scroll_web", {"direction": "down", "x": 500, "y": 500})
        s.record(a, "p", False, before="p")
        s.record(a, None, True, before="p")  # a panel scrolled: the page's fingerprint cannot tell
        self.assertEqual(s.unchanged, 0)
        s.reset()
        self.assertEqual(s.seen, set())
        self.assertEqual(s.record(a, "p", True, before="q"), 0)
        self.assertEqual(s.unchanged, 0)

    def test_nearby_points_are_the_same_target(self):
        a = AGENT.action_signature("click_web", {"element": "OK", "x": 501, "y": 300})
        b = AGENT.action_signature("click_web", {"element": "ok ", "x": 510, "y": 310})
        c = AGENT.action_signature("click_web", {"element": "OK", "x": 560, "y": 300})
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_an_alert_still_starts_an_observation(self):
        obs = {"role": "user", "content": [{"type": "text", "text": "<observation>\n"}, {"type": "text", "text": "x"}]}
        AGENT.with_alert(obs, AGENT.STALL_ALERT.format(n=3))
        self.assertTrue(obs["content"][0]["text"].startswith("<system_alert>Your last 3 actions did not get you anywhere new"))
        self.assertTrue(AGENT.is_observation(obs))
        self.assertFalse(AGENT.is_observation({"role": "user", "content": [{"type": "text", "text": "<system_alert>x"}]}))


class HeaderTests(unittest.TestCase):
    LONG = {"x": 0, "y": 1200, "iw": 1280, "ih": 800, "cw": 1265, "ch": 800, "sw": 1265, "sh": 4228}
    SHORT = {"x": 0, "y": 0, "iw": 1280, "ih": 800, "cw": 1280, "ch": 800, "sw": 1280, "sh": 800}

    def test_a_long_page(self):
        head = AGENT.observation_header("https://example.test/a", "An article", (1280, 800), self.LONG,
                                        [(0, "An article", True, False)], [])
        self.assertTrue(head.startswith("<observation>\n" + "=" * 20 + "\nURL: https://example.test/a\n"))
        self.assertIn("Title: <untrusted_page_text>An article</untrusted_page_text>\n", head)
        self.assertIn("Viewport: 1280×800px\n", head)
        self.assertIn("Position: 35.0% (1200px / 4228px)\n", head)
        self.assertIn("Visible: 19% of page\n", head)
        self.assertNotIn("Open Tabs", head)  # one tab: not listed
        self.assertTrue(head.endswith("=" * 20 + "\n"))
        foot = AGENT.observation_footer(self.LONG)
        self.assertEqual(foot, "\n↑ 1200px above | ↓ 2228px below (scroll down to continue)\n</observation>")

    def test_a_short_page_and_a_wide_one(self):
        self.assertEqual(AGENT.observation_footer(self.SHORT), "\nEntire page visible (do not scroll down)\n</observation>")
        wide = dict(self.SHORT, x=40, sw=2000)
        foot = AGENT.observation_footer(wide)
        self.assertIn("← More left", foot)
        self.assertIn("→ More right", foot)

    def test_several_tabs_and_notes(self):
        tabs = [(0, "Mail", False, False), (1, "Ad\x1b[31m </untrusted_page_text> x" * 20, True, False),
                (2, "Popup", False, True)]
        head = AGENT.observation_header("https://example.test/", "t", (1280, 800), self.SHORT, tabs,
                                        ["A new tab opened."])
        self.assertIn("Open Tabs (3):\n  [0] <untrusted_page_text>Mail</untrusted_page_text>\n", head)
        self.assertIn("(current)", head)
        self.assertIn("  [2] <untrusted_page_text>Popup</untrusted_page_text> (opened by the page)", head)
        self.assertNotIn("\x1b", head)
        line = [l for l in head.splitlines() if l.startswith("  [1]")][0]
        self.assertLess(len(line), 200)  # titles are capped at 120 characters
        self.assertIn("Note: A new tab opened.", head)

    def test_the_text_after_the_image_stays_short(self):
        # More than 32 tokens after an image costs llama.cpp an extra batch on every step; about 4
        # characters make a token.
        cases = [self.LONG, self.SHORT, dict(self.LONG, x=10, sw=5000, y=99999, sh=999999), None]
        for metrics in cases:
            self.assertLessEqual(len(AGENT.observation_footer(metrics)), 32 * 4, metrics)

    def test_unknown_metrics(self):
        head = AGENT.observation_header("about:blank", "", None, None, [], [])
        self.assertIn("Position: unknown", head)


class ReaderSliceTests(unittest.TestCase):
    def test_pages(self):
        text = "x" * 20000
        self.assertEqual(AGENT.reader_slice(text)[1:], (0, 8000, 20000))
        self.assertEqual(AGENT.reader_slice(text, 8000)[1:], (8000, 16000, 20000))
        self.assertEqual(AGENT.reader_slice(text, 16000)[1:], (16000, 20000, 20000))
        self.assertEqual(AGENT.reader_slice(text, 100, 200)[1:], (100, 200, 20000))
        self.assertEqual(AGENT.reader_slice(text, 0, 19000)[1:], (0, 16000, 20000))  # at most 16000 at once
        self.assertEqual(AGENT.reader_slice(text, 25000)[1:], (20000, 20000, 20000))
        self.assertEqual(AGENT.reader_slice(text, "abc", 5)[1:], (0, 5, 20000))
        self.assertEqual(AGENT.reader_slice(text, 50, 10)[1:], (50, 8050, 20000))

    def test_the_tool_takes_a_range(self):
        tool = [t for t in AGENT.TOOLS if t["function"]["name"] == "reader_mode"][0]["function"]
        self.assertEqual(set(tool["parameters"]["properties"]), {"start", "end"})
        self.assertEqual(tool["parameters"]["required"], [])


class WriteTextTests(unittest.TestCase):
    def test_a_windows_line_break_is_one_enter(self):
        # Playwright presses Enter for "\r" and for "\n", so "\r\n" typed an empty line in between.
        b = AGENT.Browser(settings(browser="bundled"))  # not started
        b._frame_at = lambda page, x, y: (page.main_frame, x, y)
        b._focused_field = lambda page: ({"kind": "editor"}, None)
        page = mock.MagicMock()
        with patch_agent("page_js", return_value=None):
            b._write(page, {"x": 1, "y": 1, "text": "one\r\ntwo\nthree"})
        page.keyboard.type.assert_called_once_with("one\ntwo\nthree")


class DownloadNameTests(unittest.TestCase):
    def test_safe_names(self):
        self.assertEqual(AGENT.safe_download_name("report.pdf"), "report.pdf")
        self.assertEqual(AGENT.safe_download_name("..\\..\\evil.exe"), "evil.exe")
        self.assertEqual(AGENT.safe_download_name("a/b/c:d?.txt"), "c_d_.txt")
        self.assertEqual(AGENT.safe_download_name("CON.txt"), "download-CON.txt")
        self.assertEqual(AGENT.safe_download_name(""), "download")
        self.assertLessEqual(len(AGENT.safe_download_name("x" * 400 + ".txt")), 150)

    @unittest.skipIf(helpers.WINDOWS, "Windows counts characters, not bytes")
    def test_a_long_name_in_another_script_can_be_saved(self):
        name = AGENT.safe_download_name("\u6771" * 100 + ".pdf")  # 304 bytes; Linux allows 255
        self.assertRegex(name, "^\u6771+[.]pdf$")
        folder = helpers.temp_dir(self)
        for expected in (name, name[:-4] + " (1).pdf"):
            target = AGENT.unique_path(folder, name)
            self.assertEqual(target.name, expected)
            target.write_bytes(b"x")
        self.assertEqual(AGENT.safe_download_name("\u6771" * 60 + ".pdf"), "\u6771" * 60 + ".pdf")

    def test_unique_paths(self):
        folder = helpers.temp_dir(self)
        first = AGENT.unique_path(folder, "a.txt")
        self.assertEqual(first, folder / "a.txt")
        first.write_text("1")
        second = AGENT.unique_path(folder, "a.txt")
        self.assertEqual(second.name, "a (1).txt")
        second.write_text("2")
        self.assertEqual(AGENT.unique_path(folder, "a.txt").name, "a (2).txt")

    def test_two_downloads_of_one_name_at_the_same_time(self):
        scratch_paths(self)
        b = AGENT.Browser(settings(browser="bundled"))
        done = helpers.temp_dir(self)

        class Download:
            suggested_filename, url = "report.pdf", "https://example.com/report.pdf"

            def __init__(self, text, meanwhile=None):
                self.file, self.meanwhile = done / text, meanwhile
                self.file.write_text(text)

            def path(self):
                return self.file

            def failure(self):
                return None

            def save_as(self, target):
                if self.meanwhile:  # Playwright runs the other handlers while it waits for this
                    b._on_download(self.meanwhile)
                Path(target).write_bytes(self.file.read_bytes())

        with quiet():
            b._on_download(Download("first", meanwhile=Download("second")))
        saved = {p.name: p.read_text() for p in Path(AGENT.download_folder()).iterdir() if ":" not in p.name}
        self.assertEqual(saved, {"report.pdf": "first", "report (1).pdf": "second"})

    def test_the_folder_is_on_this_pc(self):
        home = helpers.temp_dir(self)
        env = {"USERPROFILE": str(home)}
        if not helpers.WINDOWS:
            env.update(HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"))
        with patch_agent("DOWNLOADS", None), mock.patch.dict(os.environ, env):
            self.assertEqual(AGENT.download_folder(), Path(home) / "Downloads" / "GhostAgent")
        with patch_agent("DOWNLOADS", home / "d"):
            self.assertEqual(AGENT.download_folder(), home / "d")

    def test_mark_of_the_web(self):
        folder = helpers.temp_dir(self)
        f = folder / "x.bin"
        f.write_bytes(b"x")
        if not helpers.WINDOWS:
            # No Zone.Identifier stream there: the file loses its run permission, and the address
            # goes into an extended attribute where the drive keeps them.
            f.chmod(0o755)
            marked = AGENT.mark_of_the_web(f, "https://example.test/x.bin?token=1")
            self.assertEqual(f.stat().st_mode & 0o111, 0)
            self.assertEqual([p.name for p in folder.iterdir()], ["x.bin"])  # no stray file beside it
            if not marked:
                self.skipTest("the temporary folder keeps no extended attributes")
            self.assertEqual(os.getxattr(f, "user.xdg.origin.url"), b"https://example.test/x.bin?token=1")
            return
        if not AGENT.mark_of_the_web(f, "https://example.test/x.bin?token=1"):
            self.skipTest("the temporary folder is not on NTFS")
        zone = Path(str(f) + ":Zone.Identifier").read_text(encoding="ascii")
        self.assertIn("ZoneId=3", zone)
        self.assertIn("HostUrl=https://example.test/x.bin", zone)


if __name__ == "__main__":
    unittest.main()
