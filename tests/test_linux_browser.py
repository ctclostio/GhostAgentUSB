"""The browser on Linux: no start as root without the sandbox unless the user allowed it, a plain
message without a display, which installed browser takes over, Playwright's driver in a session of
its own, the user's Chrome or Edge (where it is installed, its profile folder, its version, its
policy files, whether it runs), the clipboard programs, and what a download is marked with.

Nothing here starts a real browser or touches the real clipboard: Playwright, the browsers and the
clipboard programs are stand-ins. Everything is skipped on Windows."""

import asyncio
import contextlib
import json
import os
import socket
import stat
import subprocess
import sys
import unittest
import unittest.mock as mock
from pathlib import Path

import helpers
from agent_support import AGENT, patch_agent, patch_agents, quiet, reset_stop, scratch_paths, settings

LINUX = sys.platform.startswith("linux")


class Page:
    def __init__(self):
        self.url = "about:blank"

    def on(self, *args):
        pass

    def goto(self, url, **kwargs):
        self.url = url

    def is_closed(self):
        return False


class Context:
    def __init__(self):
        self.pages = [Page()]

    def on(self, *args):
        pass

    def close(self):
        pass


class Playwright:
    """Records every launch; each entry of `failures` is the error for one launch (None = it works)."""

    def __init__(self, *failures):
        self.failures = list(failures)
        self.calls = []
        self.chromium = self

    def launch_persistent_context(self, **kwargs):
        self.calls.append(kwargs)
        failure = self.failures.pop(0) if self.failures else None
        if failure:
            raise Exception(failure)
        return Context()

    def stop(self):
        pass


def as_user(uid):
    return mock.patch.object(os, "geteuid", lambda: uid)


def display(**values):
    """The environment with only these of DISPLAY and WAYLAND_DISPLAY set."""
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    env.update(values)
    return mock.patch.dict(os.environ, env, clear=True)


def program(path, script="exit 0"):
    """A small shell program standing in for a browser or a clipboard tool."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + script + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def only_path(folder):
    """PATH with just this folder (plus where sh's own tools are, for the stand-in scripts)."""
    return mock.patch.dict(os.environ, {"PATH": f"{folder}{os.pathsep}/usr/bin{os.pathsep}/bin"})


@unittest.skipUnless(LINUX, "Linux only")
class LaunchTests(unittest.TestCase):
    def setUp(self):
        scratch_paths(self)
        self.temp = helpers.temp_dir(self)
        # No installed Edge or Chrome unless a test says so, whatever this computer has.
        self.installed([])

    def installed(self, channels):
        browsers = []
        for channel, name, suffix in (("msedge", "Microsoft Edge", "-edge"), ("chrome", "Google Chrome", "-chrome")):
            file = self.temp / channel
            if channel in channels:
                file.write_bytes(b"")
            browsers.append((channel, name, suffix, str(file)))
        patcher = patch_agent("LINUX_INSTALLED_BROWSERS", tuple(browsers))
        patcher.start()
        self.addCleanup(patcher.stop)

    def browser(self, *failures, headless=False, **over):
        b = AGENT.Browser(settings(**{"browser": "bundled", **over}), headless=headless)
        self.addCleanup(b.close)
        b.pw = Playwright(*failures)
        return b

    def launch(self, *failures, uid=1000, screen=None, **over):
        b = self.browser(*failures, **over)
        with as_user(uid), display(**({"DISPLAY": ":0"} if screen is None else screen)), quiet() as out:
            b._launch_own("https://example.com/")
        return b, b.pw.calls, out.getvalue()

    def test_root_is_refused_in_plain_words(self):
        for mode in ("bundled", "edge", "chrome-agent"):
            b = self.browser(browser=mode)
            with as_user(0), display(DISPLAY=":0"), quiet(), self.assertRaises(SystemExit) as cm:
                b._launch(dict(user_data_dir="x", headless=False))
            text = str(cm.exception)
            self.assertIn("root user", text)
            self.assertIn("Start GhostAgent as a normal user", text)
            self.assertIn("allow_unsandboxed_browser", text)
            self.assertNotIn("Traceback", text)
            self.assertEqual(b.pw.calls, [], mode)  # nothing was started, with or without the sandbox

    def test_root_is_refused_for_the_headless_browser_too(self):
        b = self.browser(headless=True)
        with as_user(0), display(), quiet(), self.assertRaises(SystemExit) as cm:
            b._launch_own("about:blank")
        self.assertEqual(str(cm.exception), AGENT.LINUX_ROOT_REFUSAL)
        self.assertEqual(b.pw.calls, [])

    def test_root_is_not_sent_on_to_another_browser(self):
        self.installed(["msedge", "chrome"])
        with self.assertRaises(SystemExit) as cm:
            self.launch(uid=0)
        self.assertEqual(str(cm.exception), AGENT.LINUX_ROOT_REFUSAL)

    def test_root_without_the_sandbox_only_when_allowed_and_said(self):
        b, calls, out = self.launch("Running as root without --no-sandbox is not supported", uid=0,
                                    allow_unsandboxed_browser=True)
        self.assertEqual([kw["chromium_sandbox"] for kw in calls], [True, False])  # the sandbox is tried first
        self.assertIn("starts without it", out)
        self.assertIn("could then reach this PC", out)
        self.assertEqual(b.page.url, "https://example.com/")

    def test_a_normal_user_starts_sandboxed(self):
        b, calls, out = self.launch()
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0]["chromium_sandbox"], True)
        self.assertNotIn("channel", calls[0])
        self.assertEqual(calls[0]["user_data_dir"], str(AGENT.PROFILE))
        self.assertEqual(out, "")

    def test_a_profile_moved_off_a_drive_without_links_is_said_when_it_is_used(self):
        moved = "The browser profile is kept on this PC instead."
        with patch_agent("_PROFILE_NOTICE", moved):
            b = self.browser(headless=True)
            with as_user(1000), display(), quiet() as out:
                b._launch_own("about:blank")
            self.assertEqual(out.getvalue(), "")  # the headless browser has a profile of its own
            b, calls, out = self.launch()
            self.assertIn(moved, out)
            b, calls, out = self.launch()
            self.assertEqual(out, "")  # said once
        with patch_agent("_PROFILE_NOTICE", moved):
            b, calls, out = self.launch(profile_on_stick=False)  # on this PC by choice: nothing to say
            self.assertEqual(out, "")

    def test_crash_reports_go_with_the_cache_and_not_into_this_accounts_settings(self):
        # The drive's browser would otherwise make ~/.config/google-chrome-for-testing on every PC.
        b, calls, out = self.launch()
        env = calls[0]["env"]
        self.assertEqual(env["BREAKPAD_DUMP_LOCATION"], str(Path(b._cache_dir) / "crash-reports"))
        self.assertTrue(AGENT.is_browser_cache_name(Path(b._cache_dir).name))  # removed when the browser closes
        self.assertEqual({k: v for k, v in env.items() if k != "BREAKPAD_DUMP_LOCATION"},
                         {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")} | {"DISPLAY": ":0"})
        b = self.browser(headless=True)
        with as_user(1000), display(), quiet():
            b._launch_own("about:blank")
        self.assertEqual(b.pw.calls[0]["env"]["BREAKPAD_DUMP_LOCATION"], str(b._temp_profile / "crash-reports"))
        # An installed Edge or Chrome keeps its reports where it always does.
        self.installed(["msedge", "chrome"])
        b, calls, out = self.launch("No usable sandbox!", "edge is broken")
        self.assertEqual(["env" in kw for kw in calls], [True, False, False])

    def test_the_real_browser_keeps_its_crash_reports_in_the_throwaway_profile(self):
        helpers.require_sandbox()
        scratch_paths(self)
        b = AGENT.Browser(settings(browser="bundled"), headless=True)
        self.addCleanup(b.close)
        with quiet():
            b.start(start_url="about:blank")
        folder = b._temp_profile / "crash-reports"
        self.assertTrue(helpers.wait_until(lambda: (folder / "settings.dat").is_file(), 10))  # Chromium's own file
        b.close()
        self.assertFalse(folder.exists())

    def test_only_the_two_buttons_the_click_tool_has(self):
        # The middle button pastes the desktop's primary selection on Linux. (With the real browser:
        # test_security_privacy.test_the_middle_button_which_pastes_on_linux_is_refused.)
        b = self.browser()
        b.w, b.h = 1280, 800

        class Page:
            def __getattr__(self, name):
                raise AssertionError(f"the page was touched ({name})")

        for button in ("middle", "back", "MIDDLE", 1):
            with self.assertRaises(AGENT.ToolRefused) as refused:
                b._act(Page(), "click_web", {"x": 500, "y": 500, "button": button})
            self.assertEqual(str(refused.exception), AGENT.BUTTON_REFUSAL)

    def test_cookies_are_not_encrypted_with_the_key_every_pc_has(self):
        # Playwright's --password-store=basic: with it, sign-ins in a profile on a lost drive work on
        # any Linux PC. Dropped for every browser with a window, so the key sits in the desktop's
        # keyring; kept for the headless test browser, which must stay out of the user's keyring.
        self.assertEqual(AGENT.LINUX_FIXED_KEY_SWITCH, "--password-store=basic")
        self.installed(["msedge", "chrome"])
        b, calls, out = self.launch("No usable sandbox!", "edge is broken")
        self.assertEqual([kw.get("channel") for kw in calls], [None, "msedge", "chrome"])
        for kw in calls:
            self.assertEqual(kw["ignore_default_args"], AGENT.UNSAFE_DEFAULT_SWITCHES + ["--password-store=basic"])
        self.assertEqual(AGENT.UNSAFE_DEFAULT_SWITCHES.count("--password-store=basic"), 0)  # the list itself is not grown
        b = self.browser(browser="chrome-agent")
        with as_user(1000), display(DISPLAY=":0"), quiet():
            b._launch(b.chrome_agent_options())
        self.assertEqual(b.pw.calls[0]["ignore_default_args"][-2:], ["--disable-extensions", "--password-store=basic"])
        b = self.browser(headless=True)
        with as_user(1000), display(), quiet():
            b._launch_own("about:blank")
        self.assertEqual(b.pw.calls[0]["ignore_default_args"], AGENT.HEADLESS_UNSAFE_DEFAULT_SWITCHES)
        # The switch is one Playwright really passes: if it renames it, dropping it would do nothing.
        import playwright
        bundle = Path(playwright.__file__).parent / "driver" / "package" / "lib" / "coreBundle.js"
        self.assertIn('"--password-store=basic"', bundle.read_text(encoding="utf-8", errors="replace"))

    def lock(self, target, profile=None):
        profile = Path(profile or AGENT.PROFILE)
        profile.mkdir(parents=True, exist_ok=True)
        os.symlink(target, profile / "SingletonLock")
        os.symlink("cookie", profile / "SingletonCookie")
        os.symlink("/tmp/nowhere/SingletonSocket", profile / "SingletonSocket")
        return profile

    def test_a_lock_left_in_the_profile_on_another_computer_is_removed(self):
        # The drive was pulled out (or the power went) while the browser ran on another PC. Chromium
        # would take the profile as in use there and not start; nothing can be running from this disk.
        profile = self.lock("some-other-pc-4242")
        with patch_agent("linux_shared_drive", lambda path: False):
            b, calls, out = self.launch()
        self.assertEqual(len(calls), 1)
        self.assertEqual([n for n in AGENT.LINUX_PROFILE_LOCK_FILES if os.path.lexists(profile / n)], [])
        self.assertIn("was not closed on the computer this profile was last used on (some-other-pc)", out)
        self.assertNotIn("sandbox", out)

    def test_a_lock_of_this_computer_is_left_to_the_browser(self):
        import socket
        for target in (f"{socket.gethostname()}-4242", "no-number-here", "-77"):
            profile = self.lock(target)
            with patch_agent("linux_shared_drive", side_effect=AssertionError("not asked")):
                b, calls, out = self.launch()
            self.assertEqual(os.readlink(profile / "SingletonLock"), target)  # Chromium checks that process itself
            self.assertEqual((len(calls), out), (1, ""))
            for name in AGENT.LINUX_PROFILE_LOCK_FILES:
                os.unlink(profile / name)

    def test_a_lock_of_another_computer_on_a_network_drive_stays(self):
        # There the other computer may really be running a browser with this profile right now.
        for shared in (True, None):
            profile = self.lock("some-other-pc-4242")
            with patch_agent("linux_shared_drive", lambda path: shared), self.assertRaises(SystemExit) as cm:
                self.launch()
            text = str(cm.exception)
            self.assertIn("in use on another computer (some-other-pc)", text)
            self.assertIn("delete the file SingletonLock", text)
            self.assertNotIn("sandbox", text)
            self.assertEqual(os.readlink(profile / "SingletonLock"), "some-other-pc-4242")
            for name in AGENT.LINUX_PROFILE_LOCK_FILES:
                os.unlink(profile / name)

    def test_the_profiles_for_installed_browsers_are_unlocked_too(self):
        self.installed(["msedge"])
        profile = self.lock("some-other-pc-9", str(AGENT.PROFILE) + "-edge")
        with patch_agent("linux_shared_drive", lambda path: False):
            b, calls, out = self.launch("No usable sandbox!")
        self.assertEqual([kw.get("channel") for kw in calls], [None, "msedge"])
        self.assertFalse(os.path.lexists(profile / "SingletonLock"))

    def test_the_real_browser_starts_with_a_profile_another_computer_left_locked(self):
        helpers.require_sandbox()
        scratch_paths(self)
        b = AGENT.Browser(settings(browser="bundled"), headless=True)
        self.addCleanup(b.close)
        with quiet():
            b.start(start_url="about:blank")  # (only for its Playwright)
        profile = self.lock("some-other-pc-4242", helpers.temp_dir(self) / "left-locked")
        opts = dict(user_data_dir=str(profile), channel="chromium", headless=True,
                    ignore_default_args=AGENT.HEADLESS_UNSAFE_DEFAULT_SWITCHES, args=["--no-first-run"])
        # Left as it is, Chromium does not start with it ...
        with patch_agent("linux_clear_foreign_profile_lock", lambda profile: None), self.assertRaises(Exception):
            b._launch(dict(opts))
        self.assertEqual(os.readlink(profile / "SingletonLock"), "some-other-pc-4242")
        # ... and with the lock cleared it does.
        with quiet() as out, patch_agent("linux_shared_drive", lambda path: False):
            ctx = b._launch(dict(opts))
        try:
            self.assertIn("lock it left is removed", out.getvalue())
            self.assertNotEqual(os.readlink(profile / "SingletonLock"), "some-other-pc-4242")
        finally:
            ctx.close()

    def test_no_display(self):
        with self.assertRaises(SystemExit) as cm:
            self.launch(screen={})
        self.assertTrue(str(cm.exception).startswith("No display"))
        self.assertIn("WAYLAND_DISPLAY", str(cm.exception))
        b, calls, out = self.launch(screen={"WAYLAND_DISPLAY": "wayland-0"})
        self.assertEqual(len(calls), 1)
        # The headless browser of the tests needs no display.
        b = self.browser(headless=True)
        with as_user(1000), display(), quiet():
            b._launch_own("about:blank")
        self.assertEqual(len(b.pw.calls), 1)
        self.assertIs(b.pw.calls[0]["headless"], True)

    def test_nothing_else_is_tried_when_nothing_else_is_installed(self):
        with self.assertRaises(SystemExit) as cm:
            self.launch("No usable sandbox!\nmore")
        text = str(cm.exception)
        self.assertIn("The browser on this drive did not start (No usable sandbox!).", text)
        self.assertIn("user namespaces", text)
        self.assertIn("allow_unsandboxed_browser = true", text)
        self.assertNotIn("USB", text)
        self.assertNotIn("Edge", text)

    def test_installed_edge_then_chrome_take_over(self):
        self.installed(["msedge", "chrome"])
        b, calls, out = self.launch("No usable sandbox!")
        self.assertEqual([kw.get("channel") for kw in calls], [None, "msedge"])
        self.assertIs(calls[1]["chromium_sandbox"], True)
        self.assertEqual(calls[1]["user_data_dir"], str(AGENT.PROFILE) + "-edge")
        self.assertIn("trying Microsoft Edge instead", out)
        self.assertIn("user namespaces", out)
        b, calls, out = self.launch("No usable sandbox!", "edge is broken")
        self.assertEqual([kw.get("channel") for kw in calls], [None, "msedge", "chrome"])
        self.assertEqual(calls[2]["user_data_dir"], str(AGENT.PROFILE) + "-chrome")
        self.assertIn("Microsoft Edge did not start either (edge is broken); trying Google Chrome instead.", out)
        with self.assertRaises(SystemExit) as cm:
            self.launch("No usable sandbox!", "edge is broken", "chrome is broken")
        self.assertEqual(str(cm.exception), "Google Chrome did not start either (chrome is broken).")

    def test_only_chrome_installed(self):
        self.installed(["chrome"])
        b, calls, out = self.launch("No usable sandbox!")
        self.assertEqual([kw.get("channel") for kw in calls], [None, "chrome"])
        self.assertIn("trying Google Chrome instead", out)

    def test_browser_edge(self):
        b, calls, out = self.launch(browser="edge")
        self.assertEqual([kw.get("channel") for kw in calls], [None])  # not installed: the drive's browser
        self.assertEqual(b.mode, "bundled")
        self.assertIn("Microsoft Edge is not installed on this computer", out)
        self.installed(["msedge", "chrome"])
        b, calls, out = self.launch(browser="edge")
        self.assertEqual([kw.get("channel") for kw in calls], ["msedge"])
        with self.assertRaises(SystemExit) as cm:
            self.launch("edge is broken", browser="edge")
        self.assertEqual(str(cm.exception), "Microsoft Edge did not start (edge is broken).")

    def test_a_profile_in_use_is_not_retried(self):
        self.installed(["msedge"])
        with self.assertRaises(SystemExit) as cm:
            self.launch("user data directory is already in use")
        self.assertIn("The browser profile is in use", str(cm.exception))


@unittest.skipUnless(LINUX, "Linux only")
class DriverTests(unittest.TestCase):
    def test_the_driver_gets_a_session_of_its_own(self):
        seen = []

        async def spawn(*args, **kwargs):
            seen.append(kwargs)
            return "process"

        with mock.patch.object(asyncio, "create_subprocess_exec", spawn):
            AGENT._detach_playwright_driver_from_console()
            patched = asyncio.create_subprocess_exec
            self.assertIsNot(patched, spawn)
            AGENT._detach_playwright_driver_from_console()  # a second browser start changes nothing more
            self.assertIs(asyncio.create_subprocess_exec, patched)
            self.assertEqual(asyncio.run(asyncio.create_subprocess_exec("node", "cli.js", stdin=None)), "process")
        self.assertEqual(seen, [{"stdin": None, "start_new_session": True}])

    def test_a_real_child_is_out_of_the_terminals_process_group(self):
        # In a fresh Python: in this one an earlier test may have started Playwright's driver, and
        # asyncio stays changed from then on.
        code = (
            "import asyncio, os, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from ghostagent import browser\n"
            "async def run():\n"
            "    child = await asyncio.create_subprocess_exec(\n"
            "        sys.executable, '-I', '-c',\n"
            "        'import os; print(os.getsid(0) == os.getpid(), os.getpgrp() == os.getpid(), os.getpgrp())',\n"
            "        stdout=asyncio.subprocess.PIPE)\n"
            "    out, _ = await child.communicate()\n"
            "    return out.decode().split()\n"
            "before = asyncio.run(run())\n"
            "browser._detach_playwright_driver_from_console()\n"
            "after = asyncio.run(run())\n"
            "print(before[0], before[1], int(before[2]) == os.getpgrp(), after[0], after[1], int(after[2]) == os.getpgrp())\n")
        r = helpers.run_python(["-I", "-B", "-c", code, str(helpers.AGENT_DIR)])
        self.assertEqual(r.returncode, 0, r.stderr)
        # Before: the child is in this process's group, where the terminal's Ctrl+C lands. After: in its own.
        self.assertEqual(r.stdout.split(), ["False", "False", "True", "True", "True", "False"])

    def test_the_driver_is_pointed_at_the_browsers_folder_of_this_system(self):
        with mock.patch.dict(os.environ, {"PLAYWRIGHT_BROWSERS_PATH": "/elsewhere", "NODE_OPTIONS": "--require x"}):
            AGENT._scrub_playwright_environment()
            self.assertEqual(os.environ["PLAYWRIGHT_BROWSERS_PATH"], str(AGENT.BROWSERS))
            self.assertNotIn("NODE_OPTIONS", os.environ)


class RawKeys:
    """LinuxKeys' stand-in: keys can only be read inside raw(), as on a real terminal."""

    def __init__(self, keys):
        self.keys = list(keys)
        self.depth = 0
        self.entered = 0
        self.read_outside = False

    @contextlib.contextmanager
    def raw(self):
        self.depth += 1
        self.entered += 1
        try:
            yield self
        finally:
            self.depth -= 1

    def kbhit(self):
        self.read_outside |= self.depth == 0
        return self.depth > 0 and self.entered > 1 and bool(self.keys)  # typed after the first look

    def getwch(self):
        self.read_outside |= self.depth == 0
        return self.keys.pop(0)


def user_browser(folder, cls=None, **more):
    return (cls or AGENT.UserBrowser)("Chrome", "Google Chrome", ("Google", "Chrome"), "chrome.exe",
                                      "SOFTWARE\\Policies\\None", folder, str(folder),
                                      "chrome://inspect/#remote-debugging", **more)


@unittest.skipUnless(LINUX, "Linux only")
class WaitingTests(unittest.TestCase):
    def setUp(self):
        scratch_paths(self)
        reset_stop(self)
        self.folder = helpers.temp_dir(self)

    def waiting(self, keyboard, running=True):
        b = AGENT.Browser(settings(browser="chrome"))
        b.pw = Playwright()
        b.target = user_browser(self.folder)
        b._exe = Path("/opt/google/chrome/google-chrome")
        starts = []
        for p in (mock.patch.object(b.target, "running", return_value=running),
                  mock.patch.object(b.target, "endpoint", lambda: None),
                  mock.patch.object(b.target, "start", lambda exe: starts.append(exe)),
                  patch_agent("_keyboard", return_value=keyboard),
                  patch_agent("lend_clipboard", return_value=None),
                  mock.patch.object(AGENT.time, "sleep", lambda s: None)):
            p.start()
            self.addCleanup(p.stop)
        return b, starts

    def test_b_is_read_in_raw_mode_and_the_terminal_is_given_back(self):
        keys = RawKeys("\xe0Hxb")  # an arrow key and another key first: both dropped
        b, starts = self.waiting(keys)
        with quiet() as out, self.assertRaises(AGENT.UseBundled):
            b._wait_for_user_browser()
        self.assertIn("press B to use the browser on this drive", out.getvalue())
        self.assertFalse(keys.read_outside)
        self.assertEqual(keys.depth, 0)
        self.assertEqual(keys.keys, [])

    def test_root_cannot_have_chrome_started(self):
        b, starts = self.waiting(None, running=False)
        with as_user(0), quiet() as out, self.assertRaises(AGENT.UseBundled):
            b._wait_for_user_browser()
        self.assertEqual(starts, [])
        self.assertIn("Google Chrome does not start for the root user", out.getvalue())
        # ... and from there the drive's browser is refused in plain words, not started without its sandbox.
        launched = []
        b, starts = self.waiting(None, running=False)
        with as_user(0), mock.patch.object(b, "_launch_own", lambda url=None: launched.append(url)), quiet():
            b._attach_or_bundled("about:blank")
        self.assertEqual((b.mode, launched), ("bundled", ["about:blank"]))


@unittest.skipUnless(LINUX, "Linux only")
class UserBrowserTests(unittest.TestCase):
    def setUp(self):
        self.folder = helpers.temp_dir(self)
        self.bin = self.folder / "bin"
        self.bin.mkdir()

    def chrome(self, override=False, **more):
        """Chrome as the agent's table has it, with its profile folder in the scratch folder."""
        real = AGENT.USER_BROWSERS["chrome"]
        more.setdefault("programs", real.programs)
        more.setdefault("policy_folders", ())
        target = user_browser(self.folder / "google-chrome", **more)
        if not override:
            target.override = None
        return target

    def test_the_profile_folders(self):
        code = ("import json, sys; sys.path.insert(0, sys.argv[1]); from ghostagent import userbrowser as u; "
                "print(json.dumps([str(u.CHROME_USER_DATA), str(u.EDGE_USER_DATA), str(u.browser_config_home())]))")

        def folders(**env):
            base = {k: v for k, v in os.environ.items()
                    if k not in ("GHOST_CHROME_USER_DATA", "GHOST_EDGE_USER_DATA", "XDG_CONFIG_HOME", "CHROME_USER_DATA_DIR")}
            run = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(helpers.AGENT_DIR)], env={**base, **env},
                                 capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stderr)
            return json.loads(run.stdout)

        home = str(self.folder)
        self.assertEqual(folders(HOME=home), [home + "/.config/google-chrome", home + "/.config/microsoft-edge",
                                              home + "/.config"])
        self.assertEqual(folders(HOME=home, XDG_CONFIG_HOME="/cfg"),
                         ["/cfg/google-chrome", "/cfg/microsoft-edge", "/cfg"])
        self.assertEqual(folders(HOME=home, XDG_CONFIG_HOME="relative")[2], home + "/.config")
        self.assertEqual(folders(HOME=home, CHROME_USER_DATA_DIR="/data/chrome")[:2],
                         ["/data/chrome", home + "/.config/microsoft-edge"])
        self.assertEqual(folders(HOME=home, CHROME_USER_DATA_DIR="/data/chrome", GHOST_CHROME_USER_DATA="/t/c",
                                 GHOST_EDGE_USER_DATA="/t/e")[:2], ["/t/c", "/t/e"])

    def test_the_tables_name_linux_programs(self):
        chrome, edge = AGENT.USER_BROWSERS["chrome"], AGENT.USER_BROWSERS["user_edge"]
        self.assertEqual(chrome.programs[:2], ("google-chrome-stable", "google-chrome"))
        self.assertIn("chromium", chrome.programs)
        self.assertEqual(edge.programs[:2], ("microsoft-edge-stable", "microsoft-edge"))
        self.assertIn("/etc/opt/chrome/policies/managed", chrome.policy_folders)
        self.assertEqual(edge.policy_folders, ("/etc/opt/edge/policies/managed",))

    def test_find(self):
        target = self.chrome()
        with only_path(self.bin):
            self.assertIsNone(target.find())
            (self.bin / "google-chrome").write_text("not a program")  # no run permission: not it
            self.assertIsNone(target.find())
            chromium = program(self.bin / "chromium")
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(self.folder / "cfg")}):
                self.assertEqual(target.find(), chromium)
                self.assertEqual(target.user_data, self.folder / "cfg" / "chromium")
                stable = program(self.bin / "google-chrome-stable")
                self.assertEqual(target.find(), stable)  # Chrome comes before Chromium
                self.assertEqual(target.user_data, self.folder / "google-chrome")
                stable.unlink()
                with mock.patch.dict(os.environ, {"CHROME_USER_DATA_DIR": "/data/chrome"}):
                    self.assertEqual(target.find(), chromium)
                    self.assertEqual(target.user_data, self.folder / "google-chrome")  # the folder Chromium was told
            # A profile folder given to the agent (tests) is never swapped for Chromium's.
            target = self.chrome(override=True)
            self.assertEqual(target.find(), chromium)
            self.assertEqual(target.user_data, self.folder / "google-chrome")
        full = program(self.folder / "opt" / "chrome" / "google-chrome")
        with only_path(self.bin):
            self.assertEqual(self.chrome(programs=("nothing-here", str(full))).find(), full)

    def test_version(self):
        exe = program(self.bin / "google-chrome", 'echo "Google Chrome 158.0.8127.18 beta"')
        self.assertEqual(AGENT.UserBrowser.version(exe), (158, 0, 8127, 18))
        exe = program(self.bin / "chromium", 'echo "Chromium 143.0.7499.40 Arch Linux"; echo noise >&2')
        self.assertEqual(AGENT.UserBrowser.version(exe), (143, 0, 7499, 40))
        self.assertIsNone(AGENT.UserBrowser.version(program(self.bin / "odd", "echo version 12.5")))
        self.assertIsNone(AGENT.UserBrowser.version(program(self.bin / "broken", "exit 3")))
        self.assertIsNone(AGENT.UserBrowser.version(self.bin / "missing"))
        target = self.chrome()
        with only_path(self.bin), mock.patch.object(target, "find", return_value=exe):
            self.assertEqual(AGENT.attach_problem(target)[0], None)
            self.assertIn("Chrome 143.0.7499.40 is too old", AGENT.attach_problem(target)[1])

    def test_policy_files(self):
        managed, other = self.folder / "managed", self.folder / "other"
        target = self.chrome(policy_folders=(str(self.folder / "missing"), str(managed), str(other)))
        self.assertFalse(target.policy_blocks())
        managed.mkdir()
        other.mkdir()
        (managed / "a.json").write_text('{"HomepageLocation": "https://example.test/"}', encoding="utf-8")
        (managed / "broken.json").write_text("{not json", encoding="utf-8")
        (managed / "list.json").write_text("[1, 2]", encoding="utf-8")
        (managed / "notes.txt").write_text('{"RemoteDebuggingAllowed": false}', encoding="utf-8")
        self.assertFalse(target.policy_blocks())
        (other / "z.json").write_text('{"RemoteDebuggingAllowed": true}', encoding="utf-8")
        self.assertFalse(target.policy_blocks())
        (other / "z.json").write_text('{"RemoteDebuggingAllowed": false}', encoding="utf-8")
        self.assertTrue(target.policy_blocks())
        with mock.patch.object(target, "find", return_value=Path("/usr/bin/google-chrome")):
            self.assertIn("policy (RemoteDebuggingAllowed)", AGENT.attach_problem(target)[1])

    def test_running_follows_the_singleton_lock(self):
        target = self.chrome()
        self.assertFalse(target.running())  # no profile folder at all
        target.user_data.mkdir()
        self.assertFalse(target.running())
        lock = target.user_data / "SingletonLock"
        host = socket.gethostname()
        child = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        os.symlink(f"{host}-{child.pid}", lock)
        self.assertTrue(target.running())
        child.kill()
        child.wait()
        self.assertFalse(target.running())  # left behind by a crash
        lock.unlink()
        os.symlink(f"{host}-1", lock)  # init: another user's process (or, for root, simply a running one)
        self.assertTrue(target.running())
        lock.unlink()
        os.symlink(f"another-pc-{child.pid}", lock)
        self.assertTrue(target.running())
        lock.unlink()
        lock.write_text("a plain file")  # not Chromium's link
        self.assertFalse(target.running())

    def test_start_gives_the_browser_a_session_of_its_own(self):
        note = self.folder / "started"
        exe = program(self.bin / "google-chrome",
                      f'echo "$(ps -o sid= -p $$ | tr -d " ") $$ $*" > "{note}.tmp"; mv "{note}.tmp" "{note}"')
        target = self.chrome(override=True)
        target.start(exe)
        self.assertTrue(helpers.wait_until(note.exists, timeout=20))
        sid, pid, args = note.read_text().split(None, 2)
        self.assertEqual(sid, pid)  # the leader of a new session: Ctrl+C in the agent's terminal passes it by
        self.assertNotEqual(int(sid), os.getsid(0))
        self.assertEqual(args.strip(), f"--user-data-dir={target.user_data}")
        note.unlink()
        target.override = None
        target.start(exe)  # the user's everyday profile: no folder is named
        self.assertTrue(helpers.wait_until(note.exists, timeout=20))
        self.assertEqual(len(note.read_text().split()), 2)
        with self.assertRaises(OSError):
            target.start(self.bin / "missing")  # no Explorer to ask here


@unittest.skipUnless(LINUX, "Linux only")
class ClipboardTests(unittest.TestCase):
    def test_the_clipboard_goes_through_the_linux_programs(self):
        board = {"text": "the user's own"}
        with patch_agents(linux_clipboard_get=lambda: board["text"],
                          linux_clipboard_set=lambda text: board.update(text=text) or True):
            self.assertEqual(AGENT.get_clipboard_text(), "the user's own")
            give_back = AGENT.lend_clipboard(AGENT.INSPECT_URL)
            self.assertEqual(board["text"], AGENT.INSPECT_URL)
            give_back()
            self.assertEqual(board["text"], "the user's own")
            self.assertTrue(AGENT.copy_to_clipboard("Größe 5 µm"))
            self.assertEqual(board["text"], "Größe 5 µm")

    def test_without_a_clipboard_program_nothing_is_copied(self):
        folder = helpers.temp_dir(self)
        program(folder / "clip", f'cat > "{folder}/clip-ran"')  # Windows' clip must never be looked for here
        with mock.patch.dict(os.environ, {"PATH": str(folder), "DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-0"}):
            self.assertIsNone(AGENT.get_clipboard_text())
            self.assertFalse(AGENT.set_clipboard_text("x"))
            self.assertFalse(AGENT.copy_to_clipboard("x"))
            self.assertIsNone(AGENT.lend_clipboard("x"))
        self.assertFalse((folder / "clip-ran").exists())

    def test_through_a_stand_in_xclip(self):
        folder = helpers.temp_dir(self)
        board = folder / "board"
        program(folder / "xclip", f'case "$*" in *-o*) [ -f "{board}" ] && cat "{board}" || exit 1;; '
                                  f'*) cat > "{board}";; esac')
        env = {k: v for k, v in os.environ.items() if k != "WAYLAND_DISPLAY"}
        env.update(PATH=f"{folder}{os.pathsep}/usr/bin{os.pathsep}/bin", DISPLAY=":0")
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertIsNone(AGENT.get_clipboard_text())
            self.assertTrue(AGENT.copy_to_clipboard("chrome://inspect/#remote-debugging"))
            self.assertEqual(AGENT.get_clipboard_text(), "chrome://inspect/#remote-debugging")


@unittest.skipUnless(LINUX, "Linux only")
class DownloadMarkTests(unittest.TestCase):
    def setUp(self):
        self.folder = helpers.temp_dir(self)

    def supports_notes(self):
        probe = self.folder / "probe"
        probe.write_bytes(b"")
        try:
            os.setxattr(probe, "user.ghostagent.test", b"1")
            return True
        except OSError:
            return False
        finally:
            probe.unlink()

    def test_no_stray_file_and_no_run_permission(self):
        f = self.folder / "tool.sh"
        f.write_bytes(b"#!/bin/sh\n")
        f.chmod(0o4755)
        with patch_agent("linux_origin_xattr", return_value=False) as note:
            self.assertFalse(AGENT.mark_of_the_web(f, "https://example.test/tool.sh"))
        note.assert_called_once_with(f, "https://example.test/tool.sh")
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), ["tool.sh"])  # no "tool.sh:Zone.Identifier"
        self.assertEqual(stat.S_IMODE(f.stat().st_mode), 0o644)
        self.assertEqual(f.read_bytes(), b"#!/bin/sh\n")

    def test_the_address_is_noted_on_the_file(self):
        if not self.supports_notes():
            self.skipTest("the temporary folder's drive cannot hold extended attributes")
        f = self.folder / "x.bin"
        f.write_bytes(b"x")
        self.assertTrue(AGENT.mark_of_the_web(f, "https://example.test/x.bin?token=1"))
        self.assertEqual(os.getxattr(f, "user.xdg.origin.url"), b"https://example.test/x.bin?token=1")
        g = self.folder / "y.bin"
        g.write_bytes(b"y")
        self.assertTrue(AGENT.mark_of_the_web(g, "data:text/plain;base64," + "QUJD" * 100000))
        self.assertEqual(os.getxattr(g, "user.xdg.origin.url"), b"about:internet")  # as on Windows: no page content

    def test_a_missing_file_is_no_error(self):
        self.assertFalse(AGENT.mark_of_the_web(self.folder / "gone", "https://example.test/"))

    def test_a_download_that_cannot_be_noted_is_logged_not_warned_about(self):
        scratch_paths(self)
        b = AGENT.Browser(settings(browser="bundled"), headless=True)
        saved = {}

        class Download:
            url = "https://example.test/file.txt"
            suggested_filename = "file.txt"

            def path(self):
                return str(source)

            def failure(self):
                return None

            def save_as(self, target):
                Path(target).write_bytes(source.read_bytes())
                saved["to"] = Path(target)

        source = self.folder / "source"
        source.write_bytes(b"hello")
        logged = []
        with patch_agent("linux_origin_xattr", return_value=False), \
                patch_agent("log_only", lambda text: logged.append(text)), quiet() as out:
            b._on_download(Download())
        self.assertIn("to", saved, b.events)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(len(logged), 1)
        self.assertIn("could not be marked with the address it was downloaded from", logged[0])
        self.assertNotIn("Windows", " ".join(logged + b.events))
        self.assertIn("Downloaded file.txt (5 bytes)", " ".join(b.events))
        self.assertEqual(sorted(p.name for p in saved["to"].parent.iterdir()), ["file.txt"])


if __name__ == "__main__":
    unittest.main()
