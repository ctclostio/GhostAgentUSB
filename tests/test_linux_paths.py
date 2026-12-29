"""Where the agent keeps things on Linux (ghostagent\\paths.py, console.py, browsercache.py and
forgetpc.py): the linux program folder, the XDG folders on this PC, the Downloads folder, the home
folder written as ~ in logs, a drive that cannot hold links, the terminal's title and NO_COLOR, the
browser cache's lock, and /forget-pc. Every test has a home folder of its own; nothing here reads
or writes the real one. Skipped on Windows."""

import builtins
import io
import os
import subprocess
import sys
import unittest
import unittest.mock as mock
from pathlib import Path

import helpers
from agent_support import AGENT, patch_agent, quiet, scratch_paths, settings

POSIX = os.name != "nt"
# The real ones: scratch_paths replaces them so a test never retitles the runner's own terminal.
SET_TITLE = AGENT.set_console_title
FOCUS = AGENT.focus_console


def linux_home(test, **extra):
    """A home folder of its own for one test, with no XDG variable set except those in `extra`
    (None removes one). Returns the home folder."""
    home = helpers.temp_dir(test, "home-")
    values = {"HOME": str(home), "XDG_DATA_HOME": None, "XDG_CACHE_HOME": None, "XDG_CONFIG_HOME": None,
              "NO_COLOR": None, "TERM": "xterm-256color"}
    values.update(extra)
    patcher = mock.patch.dict(os.environ, {k: str(v) for k, v in values.items() if v is not None})
    patcher.start()
    test.addCleanup(patcher.stop)
    for name, value in values.items():
        if value is None:
            os.environ.pop(name, None)
    return home


def run_agent_python(code, *args, **env):
    """Run code in a fresh Python that can import the agent's package; returns what it printed."""
    r = subprocess.run([sys.executable, "-I", "-B", "-c", "import sys; sys.path.insert(0, sys.argv[1])\n" + code,
                        str(helpers.AGENT_DIR), *map(str, args)],
                       capture_output=True, text=True, timeout=60, env=dict(os.environ, **env))
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


class _Terminal(io.StringIO):
    """A stand-in for sys.stdout that says whether it is a terminal."""

    def __init__(self, tty=True):
        super().__init__()
        self.tty = tty

    def isatty(self):
        return self.tty


@unittest.skipUnless(POSIX, "Linux only")
class ProgramFolderTests(unittest.TestCase):
    def test_the_programs_are_in_the_linux_folder(self):
        self.assertEqual(AGENT.PLATFORM_DIR, AGENT.ROOT / "linux")
        self.assertEqual(AGENT.BIN, AGENT.ROOT / "linux" / "bin")
        # (BROWSERS is read in a fresh Python below: the test helpers may point this process's at a
        # browser built elsewhere.)
        self.assertEqual(AGENT.DEFAULTS_FILE, AGENT.ROOT / "settings.default.json")  # shared with Windows

    def test_a_fresh_start_uses_this_drives_browsers_and_the_linux_profile(self):
        out = run_agent_python("import os\nfrom ghostagent import paths\n"
                               "print(os.environ['PLAYWRIGHT_BROWSERS_PATH'])\nprint(paths.BROWSERS)\n"
                               "print(paths.PROFILE)\nprint(paths.LOGS)",
                               PLAYWRIGHT_BROWSERS_PATH="/elsewhere/browsers")
        root = helpers.REPO.resolve() / "GhostAgent"
        self.assertEqual(out.splitlines(), [str(root / "linux" / "browsers"), str(root / "linux" / "browsers"),
                                            str(root / "browser-profile-linux"), str(root / "logs")])

    def test_a_data_folder_gets_the_linux_profile_name(self):
        scratch_paths(self)
        folder = helpers.temp_dir(self) / "data"
        AGENT.set_data_dir(folder)
        self.assertEqual(AGENT.PROFILE, folder.resolve() / "browser-profile-linux")
        self.assertEqual(AGENT.LOGS, folder.resolve() / "logs")
        self.assertEqual(AGENT.DOWNLOADS, folder.resolve() / "downloads")
        self.assertEqual(AGENT.SETTINGS_FILE, folder.resolve() / "settings.json")


@unittest.skipUnless(POSIX, "Linux only")
class PcFolderTests(unittest.TestCase):
    def test_what_stays_on_this_pc_is_in_the_data_folder(self):
        home = linux_home(self)
        self.assertEqual(AGENT.pc_data_dir(), home / ".local" / "share" / "GhostAgent")
        self.assertEqual(AGENT.screenshots_dir(), home / ".local" / "share" / "GhostAgent" / "screenshots")
        with mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(home / "data")}):
            self.assertEqual(AGENT.pc_data_dir(), home / "data" / "GhostAgent")
        for ignored in ("relative/data", ""):  # the XDG rule: only a full path counts
            with mock.patch.dict(os.environ, {"XDG_DATA_HOME": ignored}):
                self.assertEqual(AGENT.pc_data_dir(), home / ".local" / "share" / "GhostAgent")

    def test_windows_variables_do_not_move_it(self):
        home = linux_home(self, LOCALAPPDATA="/somewhere/else", USERPROFILE="/somewhere/else", TEMP="/somewhere/else")
        self.assertEqual(AGENT.pc_data_dir(), home / ".local" / "share" / "GhostAgent")
        self.assertEqual(AGENT.temp_folder(), home / ".cache" / "GhostAgent")
        with patch_agent("DOWNLOADS", None):
            self.assertEqual(AGENT.download_folder(), home / "Downloads" / "GhostAgent")

    def test_what_the_agent_keeps_on_this_pc_is_for_this_account_only(self):
        # Windows keeps %LOCALAPPDATA% and %TEMP% private to the account. Here that is up to the
        # home folder and the umask, so the agent's two folders are made 0700 themselves.
        mode = lambda path: oct(os.stat(path).st_mode & 0o777)
        old = os.umask(0o022)
        self.addCleanup(os.umask, old)
        for case, make in (
                ("pc.json", lambda home: AGENT.write_pc_settings(asked=True)),
                ("the model copy", lambda home: AGENT.keep_private(AGENT.model_cache_dir()).mkdir(parents=True)),
                ("screenshots", lambda home: AGENT.keep_private(AGENT.screenshots_dir()).mkdir(parents=True)),
                ("the folder itself", lambda home: AGENT.keep_private(AGENT.pc_data_dir()))):
            home = linux_home(self)
            data = home / ".local" / "share" / "GhostAgent"
            make(home)
            self.assertEqual(mode(data), "0o700", case)
            self.assertEqual(mode(data.parent), "0o755", case)  # not the agent's: as the system makes it
            self.assertFalse((home / ".cache").exists(), case)
        home = linux_home(self)
        cache = AGENT.browser_cache_dir()
        lock = AGENT.FolderLock.take(cache)
        self.addCleanup(lock.release)
        self.assertEqual(cache.parent, home / ".cache" / "GhostAgent")
        self.assertEqual((mode(cache.parent), mode(home / ".cache")), ("0o700", "0o755"))
        self.assertFalse((home / ".local").exists())
        # With XDG folders elsewhere too.
        home = linux_home(self, XDG_DATA_HOME="", XDG_CACHE_HOME="")
        with mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(home / "d"), "XDG_CACHE_HOME": str(home / "c")}):
            AGENT.write_pc_settings(asked=True)
            AGENT.keep_private(AGENT.temp_folder() / "x" / "y")
            self.assertEqual((mode(home / "d" / "GhostAgent"), mode(home / "c" / "GhostAgent")), ("0o700", "0o700"))
            self.assertFalse((home / "c" / "GhostAgent" / "x").exists())  # only the agent's folder is made

    def test_folders_that_are_there_or_elsewhere_are_left_alone(self):
        home = linux_home(self)
        old = os.umask(0o022)
        self.addCleanup(os.umask, old)
        data = home / ".local" / "share" / "GhostAgent"
        data.mkdir(parents=True)  # the owner's own choice (or an older version's folder)
        AGENT.write_pc_settings(asked=True)
        self.assertEqual(os.stat(data).st_mode & 0o777, 0o755)
        stick = helpers.temp_dir(self) / "stick" / "GhostAgent" / "browser-profile-linux"
        self.assertEqual(AGENT.keep_private(stick), stick)
        self.assertFalse(stick.parent.exists())
        self.assertEqual(AGENT.keep_private(str(home / "elsewhere")), str(home / "elsewhere"))
        self.assertEqual(sorted(p.name for p in home.iterdir()), [".local"])

    def test_profile_off_the_stick_goes_to_the_data_folder(self):
        home = linux_home(self)
        scratch_paths(self)
        on_stick = AGENT.PROFILE
        AGENT.use_profile_location({"profile_on_stick": True})
        self.assertEqual(AGENT.PROFILE, on_stick)
        AGENT.use_profile_location({"profile_on_stick": False})
        self.assertEqual(AGENT.PROFILE, home / ".local" / "share" / "GhostAgent" / "browser-profile")


@unittest.skipUnless(POSIX, "Linux only")
class DownloadFolderTests(unittest.TestCase):
    def setUp(self):
        self.home = linux_home(self)
        patcher = patch_agent("DOWNLOADS", None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def dirs(self, text, config=None):
        folder = Path(config or self.home / ".config")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "user-dirs.dirs").write_text(text, encoding="utf-8")

    def test_without_a_desktop_setting_it_is_downloads(self):
        self.assertEqual(AGENT.download_folder(), self.home / "Downloads" / "GhostAgent")
        self.dirs('# nothing about downloads\nXDG_DESKTOP_DIR="$HOME/Desktop"\n')
        self.assertEqual(AGENT.download_folder(), self.home / "Downloads" / "GhostAgent")

    def test_the_desktops_own_downloads_folder(self):
        self.dirs('XDG_DESKTOP_DIR="$HOME/Bureau"\nXDG_DOWNLOAD_DIR="$HOME/Téléchargements"\n')
        self.assertEqual(AGENT.download_folder(), self.home / "Téléchargements" / "GhostAgent")
        self.dirs('  XDG_DOWNLOAD_DIR = "/data/My \\"Downloads\\"/"  \n')
        self.assertEqual(AGENT.download_folder(), Path('/data/My "Downloads"') / "GhostAgent")
        self.dirs('XDG_DOWNLOAD_DIR="/first"\nXDG_DOWNLOAD_DIR="/second"\n')  # the last one counts
        self.assertEqual(AGENT.download_folder(), Path("/second/GhostAgent"))

    def test_settings_that_name_no_folder_are_ignored(self):
        for text in ('XDG_DOWNLOAD_DIR="$HOME/"\n',        # the home folder itself: "no Downloads folder"
                     'XDG_DOWNLOAD_DIR="$HOME"\n',
                     'XDG_DOWNLOAD_DIR="relative/folder"\n',
                     'XDG_DOWNLOAD_DIR=""\n',
                     '#XDG_DOWNLOAD_DIR="/commented/out"\n',
                     'XDG_DOWNLOAD_DIR=/not/in/quotes\n',
                     "\x00\xff not a text file"):
            self.dirs(text)
            self.assertEqual(AGENT.download_folder(), self.home / "Downloads" / "GhostAgent", text)

    def test_the_config_folder_can_be_elsewhere(self):
        self.dirs('XDG_DOWNLOAD_DIR="$HOME/wrong"\n')
        elsewhere = helpers.temp_dir(self)
        self.dirs('XDG_DOWNLOAD_DIR="$HOME/dl"\n', config=elsewhere)
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(elsewhere)}):
            self.assertEqual(AGENT.download_folder(), self.home / "dl" / "GhostAgent")

    def test_a_data_folder_still_wins(self):
        self.dirs('XDG_DOWNLOAD_DIR="$HOME/dl"\n')
        with patch_agent("DOWNLOADS", self.home / "scratch"):
            self.assertEqual(AGENT.download_folder(), self.home / "scratch")


@unittest.skipUnless(POSIX, "Linux only")
class HideHomeTests(unittest.TestCase):
    def test_the_home_folder_is_written_as_a_tilde(self):
        home = str(linux_home(self))
        h = AGENT.hide_home
        self.assertEqual(h(home + "/x/y.txt"), "~/x/y.txt")
        self.assertEqual(h(home), "~")
        self.assertEqual(h(f'"{home}" and {home}'), '"~" and ~')
        self.assertEqual(h(f"--model={home}/m.gguf --log '{home}'"), "--model=~/m.gguf --log '~'")
        self.assertEqual(h(f"file://{home}/page.html"), "file://~/page.html")
        self.assertEqual(h(f"first {home}/a\nthen {home}/b"), "first ~/a\nthen ~/b")
        # The folder itself, with punctuation after it.
        self.assertEqual(h(f"bash: line 1: {home}: Is a directory"), "bash: line 1: ~: Is a directory")
        self.assertEqual(h(f"PATH={home}:/bin; ({home}), [{home}], {home}. Next, {home}."),
                         "PATH=~:/bin; (~), [~], ~. Next, ~.")
        self.assertEqual(h(""), "")
        self.assertIsNone(h(None))

    def test_only_that_exact_folder(self):
        home = str(linux_home(self))
        h = AGENT.hide_home
        for other in (home + "2/x", home + "-old/x", home + ".bak", "/var" + home + "/x", "backup" + home + "/x",
                      home.upper() + "/x",          # capitals count on Linux
                      home.replace("/", "\\")):
            self.assertEqual(h(other), other)

    def test_the_account_name_in_a_removable_drives_folder(self):
        # udisks mounts a stick at /run/media/<name>/<label> (/media/<name>/<label> on Debian and
        # Ubuntu): the agent runs from there, so its logs on the stick would name every account.
        import pwd
        name = pwd.getpwuid(os.getuid()).pw_name
        linux_home(self)
        h = AGENT.hide_home
        self.assertEqual(h(f"/run/media/{name}/GHOST/GhostAgent/linux/bin/llama-server --model /run/media/{name}/GHOST/m.gguf"),
                         "/run/media/$USER/GHOST/GhostAgent/linux/bin/llama-server --model /run/media/$USER/GHOST/m.gguf")
        self.assertEqual(h(f"'/media/{name}/My Stick/GhostAgent/logs'"), "'/media/$USER/My Stick/GhostAgent/logs'")
        self.assertEqual(h(f"file:///run/media/{name}/GHOST/page.html"), "file:///run/media/$USER/GHOST/page.html")
        self.assertEqual(h(f"/run/media/{name}"), "/run/media/$USER")
        self.assertEqual(h(f"ls: /run/media/{name}: Permission denied"), "ls: /run/media/$USER: Permission denied")
        for other in (f"/run/media/{name}2/GHOST", f"/srv/media/{name}/x", f"/media/other-{name}/x", f"/mnt/{name}/x",
                      f"/run/media/{name.upper()}X/x"):
            self.assertEqual(h(other), other)
        # Also for an account whose home folder is too short to be rewritten.
        with mock.patch.dict(os.environ, {"HOME": "/"}):
            self.assertEqual(h(f"/run/media/{name}/GHOST/x"), "/run/media/$USER/GHOST/x")
        console_log = AGENT._ConsoleLogFile(helpers.temp_dir(self) / "agent-1.log")
        console_log.write_line(f"  model: /run/media/{name}/GHOST/GhostAgent/models/m.gguf")
        console_log.close()
        self.assertEqual(console_log.path.read_text(encoding="utf-8"), "  model: /run/media/$USER/GHOST/GhostAgent/models/m.gguf\n")

    def test_a_home_folder_that_is_a_link(self):
        real = helpers.temp_dir(self, "realhome-")
        link = helpers.temp_dir(self) / "home"
        os.symlink(real, link)
        with mock.patch.dict(os.environ, {"HOME": str(link)}):
            # A program that asked the system where it is writes the real folder.
            self.assertEqual(AGENT.hide_home(f"{link}/a and {real}/b"), "~/a and ~/b")

    def test_a_very_short_home_folder_is_left_alone(self):
        with mock.patch.dict(os.environ, {"HOME": "/"}):
            self.assertEqual(AGENT.hide_home("/usr/bin/x"), "/usr/bin/x")
        with mock.patch.dict(os.environ, {"HOME": "/r"}):
            self.assertEqual(AGENT.hide_home("/r/x"), "/r/x")

    def test_a_finished_log_file_and_the_console_log(self):
        home = linux_home(self)
        log = helpers.temp_dir(self) / "llama-server-1.log"
        log.write_text(f"loading {home}/.local/share/GhostAgent/models/m.gguf\n", encoding="utf-8")
        AGENT.hide_home_in_file(log)
        self.assertEqual(log.read_text(encoding="utf-8"), "loading ~/.local/share/GhostAgent/models/m.gguf\n")
        console_log = AGENT._ConsoleLogFile(helpers.temp_dir(self) / "agent-1.log")
        console_log.write_line(f"\x1b[33m  ! saved to {home}/Downloads/GhostAgent\x1b[0m")
        console_log.close()
        self.assertEqual(console_log.path.read_text(encoding="utf-8"), "  ! saved to ~/Downloads/GhostAgent\n")


@unittest.skipUnless(POSIX, "Linux only")
class WritableDataTests(unittest.TestCase):
    def setUp(self):
        self.home = linux_home(self)
        self.stick = scratch_paths(self)
        self.pc = self.home / ".local" / "share" / "GhostAgent"
        notice = patch_agent("_PROFILE_NOTICE", None)
        notice.start()
        self.addCleanup(notice.stop)

    def test_a_drive_that_holds_links_keeps_everything(self):
        self.assertIsNone(AGENT.ensure_writable_data())
        self.assertEqual(AGENT.LOGS, self.stick / "logs")
        self.assertEqual(AGENT.PROFILE, self.stick / "browser-profile")
        self.assertEqual([p.name for p in self.stick.iterdir()], ["logs"])  # no test link, no profile folder yet
        self.assertEqual(list((self.stick / "logs").iterdir()), [])
        self.assertFalse(self.pc.exists())

    def test_a_drive_without_links_moves_only_the_profile(self):
        tried = []

        def no_links(target, link, *a, **k):  # what FAT and exFAT answer
            tried.append(Path(link))
            raise PermissionError(1, "Operation not permitted")
        with mock.patch.object(AGENT.os, "symlink", no_links):
            self.assertIsNone(AGENT.ensure_writable_data())  # said when the profile is used, not at every start
        self.assertEqual([p.parent for p in tried], [self.stick])
        self.assertEqual(AGENT.PROFILE, self.pc / "browser-profile")
        self.assertEqual(AGENT.LOGS, self.stick / "logs")  # the logs need no links
        self.assertEqual([p.name for p in self.stick.iterdir()], ["logs"])
        notice = AGENT.take_profile_notice({"profile_on_stick": True})
        self.assertIn("cannot hold the links", notice)
        self.assertIn(str(self.pc), notice)
        self.assertIsNone(AGENT.take_profile_notice({"profile_on_stick": True}))  # once

    def test_a_profile_kept_on_this_pc_by_choice_gets_no_notice(self):
        with mock.patch.object(AGENT.os, "symlink", side_effect=PermissionError(1, "Operation not permitted")):
            self.assertIsNone(AGENT.ensure_writable_data())
        AGENT.use_profile_location({"profile_on_stick": False})
        self.assertEqual(AGENT.PROFILE, self.pc / "browser-profile")
        self.assertIsNone(AGENT.take_profile_notice({"profile_on_stick": False}))

    def test_a_folder_that_cannot_be_written_is_not_called_a_drive_without_links(self):
        for number in (13, 30):  # no permission, a read-only drive
            with mock.patch.object(AGENT.os, "symlink", side_effect=OSError(number, os.strerror(number))):
                self.assertTrue(AGENT._holds_links(AGENT.PROFILE))
                self.assertIsNone(AGENT.ensure_writable_data())
            self.assertEqual(AGENT.PROFILE, self.stick / "browser-profile")
            self.assertIsNone(AGENT.take_profile_notice({}))
        for number in (1, 95, 38):  # what drives without links answer
            with mock.patch.object(AGENT.os, "symlink", side_effect=OSError(number, os.strerror(number))):
                self.assertFalse(AGENT._holds_links(AGENT.PROFILE))

    def test_the_link_is_tried_in_the_nearest_folder_that_exists(self):
        with patch_agent("PROFILE", self.stick / "not" / "made" / "yet" / "browser-profile"):
            self.assertTrue(AGENT._holds_links(AGENT.PROFILE))
            self.assertIsNone(AGENT.ensure_writable_data())
        self.assertFalse((self.stick / "not").exists())
        self.assertEqual([p.name for p in self.stick.iterdir()], ["logs"])

    def test_a_drive_that_cannot_be_written_moves_logs_and_profile(self):
        blocker = self.stick / "blocker"
        blocker.write_bytes(b"")  # a folder cannot be made under a file (root may write anywhere else)
        with patch_agent("LOGS", blocker / "logs"), patch_agent("PROFILE", blocker / "browser-profile"):
            notice = AGENT.ensure_writable_data()
            self.assertIn("cannot be written to", notice)
            self.assertIn(str(self.pc), notice)
            self.assertEqual(AGENT.LOGS, self.pc / "logs")
            self.assertEqual(AGENT.PROFILE, self.pc / "browser-profile")
            self.assertTrue(AGENT.LOGS.is_dir())
            # The logs hold the tasks and the answers: other accounts on this PC cannot get to them.
            self.assertEqual(os.stat(self.pc).st_mode & 0o777, 0o700)

    def test_nowhere_to_write(self):
        blocker = self.stick / "blocker"
        blocker.write_bytes(b"")
        with patch_agent("LOGS", blocker / "logs"), mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(blocker)}):
            self.assertIn("no logs are kept", AGENT.ensure_writable_data())


@unittest.skipUnless(POSIX, "Linux only")
class ConsoleTests(unittest.TestCase):
    def setUp(self):
        linux_home(self)
        for name, value in (("PLAIN_OUTPUT", False), ("COLOUR_OFF", False), ("HEADLESS", False)):
            patcher = patch_agent(name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def start_up(self, tty=True, **env):
        with mock.patch.object(sys, "stdout", _Terminal(tty)), mock.patch.object(sys, "stderr", _Terminal(tty)), \
                mock.patch.dict(os.environ, env):
            AGENT._enable_ansi()

    def test_a_terminal_gets_colours(self):
        self.start_up()
        self.assertFalse(AGENT.PLAIN_OUTPUT)
        self.assertFalse(AGENT.COLOUR_OFF)
        self.assertEqual(AGENT.c("hello", "33"), "\033[33mhello\033[0m")

    def test_no_color_turns_colours_off_but_lines_are_still_redrawn(self):
        self.start_up(NO_COLOR="1")
        self.assertFalse(AGENT.PLAIN_OUTPUT)
        self.assertEqual(AGENT.c("hello", "33"), "hello")
        with quiet() as out:
            AGENT.warn("careful")
            line = AGENT.LiveLine()
            line.show("thinking 1s")
            line.show("thinking 2s")
            line.close()
        self.assertEqual(out.getvalue(), "  ! careful\n\r  thinking 1s   \r  thinking 2s   \n")
        self.start_up(NO_COLOR="")  # set but empty does not count
        self.assertEqual(AGENT.c("hello", "33"), "\033[33mhello\033[0m")

    def test_a_dumb_terminal_gets_plain_lines(self):
        self.start_up(TERM="dumb")
        self.assertTrue(AGENT.PLAIN_OUTPUT)
        self.assertEqual(AGENT.c("hello", "33"), "hello")
        self.start_up(tty=False)
        self.assertTrue(AGENT.PLAIN_OUTPUT)

    def title(self, text="GhostAgent - ready", tty=True, **env):
        out = _Terminal(tty)
        with mock.patch.object(sys, "stdout", out), mock.patch.dict(os.environ, env):
            SET_TITLE(text)
        return out.getvalue()

    def test_the_terminal_title(self):
        self.assertEqual(self.title(), "\033]0;GhostAgent - ready\007")
        self.assertEqual(self.title("a\x07\x1b]0;evil\x07 b\nc"), "\033]0;a b c\007")

    def test_no_title_where_it_would_show_as_text(self):
        self.assertEqual(self.title(tty=False), "")
        self.assertEqual(self.title(TERM="dumb"), "")
        self.assertEqual(self.title(TERM="linux"), "")  # the bare console without a desktop
        os.environ.pop("TERM")
        self.assertEqual(self.title(), "")
        with patch_agent("PLAIN_OUTPUT", True):
            self.assertEqual(self.title(), "")
        with patch_agent("HEADLESS", True):  # an unattended run leaves the terminal's title alone
            self.assertEqual(self.title(), "")

    def test_the_title_stays_out_of_the_console_log(self):
        log = AGENT._ConsoleLogFile(helpers.temp_dir(self) / "agent-1.log")
        terminal = _Terminal()
        with mock.patch.object(sys, "stdout", AGENT._Tee(terminal, log)):
            SET_TITLE("GhostAgent - step 3")
            print("a line")
        log.close()
        self.assertEqual(terminal.getvalue(), "\033]0;GhostAgent - step 3\007a line\n")
        self.assertEqual(log.path.read_text(encoding="utf-8"), "a line\n")

    def test_bringing_the_console_forward_does_nothing(self):
        out = _Terminal()
        with mock.patch.object(sys, "stdout", out):
            self.assertIsNone(FOCUS())
        self.assertEqual(out.getvalue(), "")


HOLD_LOCK = ("import time\nfrom ghostagent import browsercache\n"
             "lock = browsercache.FolderLock.take(sys.argv[2])\n"
             "print('held' if lock else 'refused', flush=True)\n"
             "time.sleep(60)\n")


@unittest.skipUnless(POSIX, "Linux only")
class BrowserCacheTests(unittest.TestCase):
    def setUp(self):
        self.home = linux_home(self)
        scratch_paths(self)
        self.temp = self.home / ".cache" / "GhostAgent"

    def make(self, name="ghost-agent-browser-cache-0123456789ab"):
        folder = self.temp / name
        (folder / "Cache_Data").mkdir(parents=True)
        (folder / "Cache_Data" / "data_0").write_bytes(b"x")
        (folder / AGENT.CACHE_LOCK_FILE).write_bytes(b"")
        return folder

    def other_agent(self, folder):
        """Another process that takes the lock of `folder` and keeps it until it is killed."""
        child = subprocess.Popen([sys.executable, "-I", "-B", "-c",
                                  "import sys; sys.path.insert(0, sys.argv[1])\n" + HOLD_LOCK,
                                  str(helpers.AGENT_DIR), str(folder)], stdout=subprocess.PIPE, text=True)

        def end():
            if child.poll() is None:
                child.kill()
            child.wait(10)
            child.stdout.close()
        self.addCleanup(end)
        self.assertEqual(child.stdout.readline().strip(), "held")
        return child

    def test_the_caches_are_in_this_accounts_cache_folder(self):
        self.assertEqual(AGENT.temp_folder(), self.temp)
        cache = AGENT.browser_cache_dir()
        self.assertEqual(cache.parent, self.temp)
        self.assertRegex(cache.name, r"^ghost-agent-browser-cache-[0-9a-f]{12}$")
        elsewhere = helpers.temp_dir(self)
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(elsewhere)}):
            self.assertEqual(AGENT.temp_folder(), elsewhere / "GhostAgent")
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": "relative", "TMPDIR": str(elsewhere)}):
            self.assertEqual(AGENT.temp_folder(), self.temp)
        # Capitals count on Linux: two profiles that differ only there have a cache each.
        self.assertNotEqual(AGENT.browser_cache_dir("/media/stick/one"), AGENT.browser_cache_dir("/media/stick/ONE"))

    def test_a_lock_is_a_real_lock_inside_one_process(self):
        folder = self.temp / "ghost-agent-browser-cache-0123456789ab"
        lock = AGENT.FolderLock.take(folder)
        self.addCleanup(lock.release)
        self.assertTrue((folder / AGENT.CACHE_LOCK_FILE).is_file())
        self.assertTrue(AGENT.FolderLock.holds(folder))
        self.assertIsNone(AGENT.FolderLock.take(folder))  # before, Linux handed out a second "lock"
        self.assertTrue(AGENT.FolderLock.holds(folder))
        lock.release()
        self.assertFalse(AGENT.FolderLock.holds(folder))
        again = AGENT.FolderLock.take(folder)
        self.assertIsNotNone(again)
        again.release()
        again.release()  # twice is harmless

    def test_another_agents_cache_is_left_alone_until_that_agent_ends(self):
        folder = self.make()
        child = self.other_agent(folder)
        self.assertIsNone(AGENT.FolderLock.take(folder))
        self.assertTrue(AGENT.held_by_another_agent(folder))
        self.assertFalse(AGENT.browser_cache_is_stale(folder))
        self.assertFalse(AGENT.delete_browser_cache(folder))
        self.assertEqual(AGENT.prune_browser_caches(), 0)
        self.assertEqual(AGENT.browser_caches_to_forget(), [])
        self.assertTrue((folder / "Cache_Data" / "data_0").exists())
        child.kill()  # however it ends, the system lets go of the lock
        child.wait(10)
        self.assertFalse(AGENT.held_by_another_agent(folder))
        self.assertTrue(AGENT.browser_cache_is_stale(folder))
        self.assertEqual(AGENT.browser_caches_to_forget(), [("a browser cache left by an earlier run", folder)])
        self.assertEqual(AGENT.prune_browser_caches(), 1)
        self.assertFalse(folder.exists())

    def test_removing_a_cache_takes_the_lock_file_and_the_folder(self):
        folder = self.make()
        lock = AGENT.FolderLock.take(folder)
        AGENT.remove_browser_cache(folder, lock)
        self.assertFalse(folder.exists())
        self.assertFalse(AGENT.FolderLock.holds(folder))
        self.assertIsNone(lock.f)

    def test_the_last_cache_takes_the_agents_cache_folder_with_it(self):
        # ~/.cache/GhostAgent is the agent's own: left behind empty, it would name the agent on every PC.
        first, second = self.make(), self.make("ghost-agent-browser-cache-ba9876543210")
        AGENT.remove_browser_cache(first, AGENT.FolderLock.take(first))
        self.assertTrue(self.temp.is_dir())  # another cache is still there
        AGENT.remove_browser_cache(second, AGENT.FolderLock.take(second))
        self.assertFalse(self.temp.exists())
        self.assertTrue(self.temp.parent.is_dir())  # ~/.cache is the account's, not the agent's
        # Something else in it keeps it.
        third = self.make()
        (self.temp / "note.txt").write_bytes(b"x")
        AGENT.remove_browser_cache(third, AGENT.FolderLock.take(third))
        self.assertEqual([p.name for p in self.temp.iterdir()], ["note.txt"])
        # A cache kept somewhere else (not in the agent's folder) takes nothing else with it.
        elsewhere = helpers.temp_dir(self) / "cache"
        (elsewhere / "Cache_Data").mkdir(parents=True)
        AGENT.remove_browser_cache(elsewhere, AGENT.FolderLock.take(elsewhere))
        self.assertFalse(elsewhere.exists())
        self.assertTrue(elsewhere.parent.is_dir())

    def test_removing_a_cache_that_is_already_gone(self):
        folder = self.make()
        lock = AGENT.FolderLock.take(folder)
        AGENT.shutil.rmtree(folder)  # Linux lets someone delete it under a running browser
        AGENT.remove_browser_cache(folder, lock)
        self.assertFalse(AGENT.FolderLock.holds(folder))
        folder = self.make()
        lock = AGENT.FolderLock.take(folder)
        (folder / AGENT.CACHE_LOCK_FILE).unlink()
        AGENT.remove_browser_cache(folder, lock)
        self.assertFalse(folder.exists())

    def test_what_cannot_be_deleted_keeps_its_lock_file(self):
        folder = self.make()
        lock = AGENT.FolderLock.take(folder)
        with patch_agent("empty_folder", lambda folder, keep=(): None):  # as if the browser still held a file
            AGENT.remove_browser_cache(folder, lock)
        self.assertTrue((folder / AGENT.CACHE_LOCK_FILE).exists())
        self.assertTrue((folder / "Cache_Data" / "data_0").exists())
        self.assertFalse(AGENT.FolderLock.holds(folder))
        self.assertTrue(AGENT.delete_browser_cache(folder))  # the next start deletes the rest at once

    def test_a_lock_on_a_deleted_lock_file_does_not_count(self):
        folder = self.make()
        path = folder / AGENT.CACHE_LOCK_FILE
        f = open(path, "a+b")
        path.unlink()  # another agent removed the cache between this agent's open and its lock ...
        path.write_bytes(b"")  # ... and a third one set it up again
        self.assertFalse(AGENT._linux_lock_in_place(f, path))
        self.assertTrue(f.closed)
        f = open(path, "a+b")
        path.unlink()
        self.assertFalse(AGENT._linux_lock_in_place(f, path))  # nothing at that place any more
        self.assertTrue(f.closed)
        path.write_bytes(b"")
        f = open(path, "a+b")
        self.addCleanup(f.close)
        self.assertTrue(AGENT._linux_lock_in_place(f, path))
        self.assertFalse(f.closed)

    def test_a_removed_cache_can_be_set_up_again_at_once(self):
        folder = self.make()
        AGENT.remove_browser_cache(folder, AGENT.FolderLock.take(folder))
        lock = AGENT.FolderLock.take(folder)
        self.assertIsNotNone(lock)
        self.addCleanup(lock.release)
        child = subprocess.run([sys.executable, "-I", "-B", "-c",
                                "import sys; sys.path.insert(0, sys.argv[1])\n"
                                + HOLD_LOCK.replace("time.sleep(60)\n", ""), str(helpers.AGENT_DIR), str(folder)],
                               capture_output=True, text=True, timeout=60)
        self.assertEqual(child.stdout.strip(), "refused", child.stderr)


@unittest.skipUnless(POSIX, "Linux only")
class ForgetPcTests(unittest.TestCase):
    def setUp(self):
        self.runtime = helpers.temp_dir(self, "runtime-")
        self.home = linux_home(self, XDG_RUNTIME_DIR=self.runtime)
        scratch_paths(self)
        self.pc = self.home / ".local" / "share" / "GhostAgent"
        self.caches = self.home / ".cache" / "GhostAgent"
        self.cache = AGENT.browser_cache_dir()

    def make_leftovers(self):
        for rel in ("models/Holo4.gguf", "screenshots/a.png", "browser-profile/Default/Cookies",
                    "browser-profile-edge/Default/Cookies", "browser-profile-chrome/Default/Cookies",
                    "chrome-profile/Default/Cookies", "logs/agent-1.log", "downloads/file.pdf", "pc.json"):
            path = self.pc / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        (self.cache / "Cache_Data").mkdir(parents=True)
        (self.cache / "Cache_Data" / "data_0").write_bytes(b"x")
        build = self.home / ".cache" / "GhostAgent-build"
        (build / "python" / "bin").mkdir(parents=True)
        (build / "python" / "bin" / "python3.14").write_bytes(b"x")
        return [self.pc / "models", self.pc / "screenshots", self.pc / "browser-profile",
                self.pc / "browser-profile-edge", self.pc / "browser-profile-chrome", self.pc / "chrome-profile",
                self.pc / "logs", self.pc / "downloads", self.pc / "pc.json", self.cache, build]

    def test_every_profile_the_agent_can_make_on_this_pc_is_known(self):
        # The profile kept on this PC, plus one per installed browser Linux can fall back to.
        profile = AGENT.pc_data_dir() / "browser-profile"
        made = [profile] + [Path(str(profile) + suffix) for _, _, suffix, _ in AGENT.LINUX_INSTALLED_BROWSERS]
        self.assertEqual(len(made), 3)
        for folder in made:
            (folder / "Default").mkdir(parents=True)
            (folder / "Default" / "Cookies").write_bytes(b"x")
        self.assertCountEqual([p for _, p in AGENT.pc_leftovers()], made)
        later, out = self.forget("y")
        self.assertEqual(later, [])
        self.assertFalse(self.pc.exists())  # nothing kept the data folder from going

    def forget(self, answer):
        later = []
        with quiet() as out, mock.patch.object(builtins, "input", lambda prompt="": answer):
            AGENT.forget_pc(settings(), later)
        return later, out.getvalue()

    def test_nothing_to_forget(self):
        later, out = self.forget("y")
        self.assertIn("keeps nothing on this PC", out)
        self.assertEqual(later, [])

    def test_everything_on_this_pc_is_listed(self):
        paths = self.make_leftovers()
        self.assertCountEqual([p for _, p in AGENT.pc_leftovers()], paths)
        later, out = self.forget("")
        self.assertIn("Nothing was deleted", out)
        for p in paths:
            self.assertTrue(p.exists(), p)
            self.assertIn(str(p), out)

    def test_yes_deletes_everything_and_the_empty_folders(self):
        paths = self.make_leftovers()
        later, out = self.forget("y")
        self.assertEqual(later, [])
        for p in paths:
            self.assertFalse(p.exists(), p)
        self.assertFalse(self.pc.exists())
        self.assertFalse(self.caches.exists())
        self.assertTrue((self.home / ".cache").is_dir())  # the account's own folders stay
        self.assertTrue((self.home / ".local" / "share").is_dir())

    def test_another_programs_folders_are_not_touched(self):
        self.make_leftovers()
        others = [self.pc.parent / "HoloAgent" / "models" / "theirs.bin",  # Windows' old name; never ours on Linux
                  self.home / ".cache" / "ghost-agent-browser-cache-0123456789ab" / "data",
                  self.caches / "something-else" / "data"]
        for p in others:
            p.parent.mkdir(parents=True)
            p.write_bytes(b"x")
        listed = [p for _, p in AGENT.pc_leftovers()]
        self.assertNotIn(self.pc.parent / "HoloAgent", listed)
        later, out = self.forget("y")
        self.assertNotIn("HoloAgent", out)
        for p in others:
            self.assertTrue(p.exists(), p)
        self.assertTrue(self.caches.is_dir())  # not empty, so it stays
        self.assertFalse(self.pc.exists())

    def test_a_cache_left_under_another_cache_folder_setting_is_found_there(self):
        elsewhere = helpers.temp_dir(self)
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(elsewhere)}):
            left = elsewhere / "GhostAgent" / "ghost-agent-browser-cache-0123456789ab"
            left.mkdir(parents=True)
            (left / AGENT.CACHE_LOCK_FILE).write_bytes(b"")
            self.assertEqual(AGENT.pc_leftovers(), [("a browser cache left by an earlier run", left)])
            later, out = self.forget("y")
            self.assertEqual(later, [])
            self.assertFalse((elsewhere / "GhostAgent").exists())
            self.assertTrue(elsewhere.is_dir())

    def test_a_running_browsers_profile_and_cache_go_when_ghostagent_closes(self):
        self.make_leftovers()
        # What a running Chromium has in its profile on Linux, and the cache lock this agent holds.
        os.symlink("thispc-12345", self.pc / "browser-profile" / "SingletonLock")
        lock = AGENT.FolderLock.take(self.cache)
        later, out = self.forget("yes")
        self.assertCountEqual([p for _, p in later], [self.pc / "browser-profile", self.cache])
        self.assertEqual(out.count("is in use; it is deleted when GhostAgent closes"), 2)
        self.assertTrue((self.pc / "browser-profile" / "Default" / "Cookies").exists())
        self.assertTrue((self.cache / "Cache_Data" / "data_0").exists())
        self.assertTrue(AGENT.FolderLock.holds(self.cache))
        self.assertFalse((self.pc / "models").exists())
        self.assertFalse((self.pc / "chrome-profile").exists())
        AGENT.remove_browser_cache(self.cache, lock)  # the browser closes ...
        with quiet() as out:
            AGENT.finish_forget_pc(later)  # ... and then the rest goes
        self.assertEqual(out.getvalue(), "")
        self.assertFalse(self.pc.exists())
        self.assertFalse(self.caches.exists())

    def instance_lock(self):
        """This process as the running agent: it holds the lock file from here to the end of the test."""
        import ghostagent.linuxsys as linuxsys

        def drop():
            fd, linuxsys._LINUX_INSTANCE_FD = linuxsys._LINUX_INSTANCE_FD, None
            if fd is not None:
                os.close(fd)
        drop()
        self.addCleanup(drop)
        self.assertFalse(AGENT.already_running())
        return self.runtime / "ghostagent.lock"

    def test_the_file_that_marks_a_running_agent_goes_when_ghostagent_closes(self):
        lock = self.instance_lock()
        self.assertEqual(AGENT.pc_leftovers(), [("the file that keeps a second GhostAgent from starting", lock)])
        later, out = self.forget("y")
        self.assertEqual([p for _, p in later], [lock])
        self.assertIn("is in use; it is deleted when GhostAgent closes", out)
        self.assertTrue(lock.exists())
        # Still held: a second agent is kept out for as long as this one runs.
        self.assertEqual(run_agent_python("from ghostagent import linuxsys\nprint(linuxsys.linux_single_instance())"),
                         "True")
        with quiet() as out:
            AGENT.finish_forget_pc(later)
        self.assertEqual(out.getvalue(), "")
        self.assertFalse(lock.exists())
        # The next agent starts with a file of its own (the deleted one keeps nobody out).
        self.assertEqual(run_agent_python("from ghostagent import linuxsys\nprint(linuxsys.linux_single_instance(), "
                                          "linuxsys.linux_single_instance_holder())"), "False this")

    def test_the_file_an_earlier_run_left_goes_at_once(self):
        lock = self.runtime / "ghostagent.lock"
        lock.write_bytes(b"")
        self.assertIn(lock, [p for _, p in AGENT.pc_leftovers()])
        later, out = self.forget("y")
        self.assertEqual(later, [])
        self.assertIn("deleted the file that keeps a second GhostAgent from starting", out)
        self.assertFalse(lock.exists())

    def test_another_running_agents_file_is_left_alone(self):
        lock = self.runtime / "ghostagent.lock"
        other = subprocess.Popen([sys.executable, "-I", "-B", "-c",
                                  "import sys; sys.path.insert(0, sys.argv[1])\n"
                                  "from ghostagent import linuxsys\n"
                                  "print(linuxsys.linux_single_instance(), flush=True); sys.stdin.read()\n",
                                  str(helpers.AGENT_DIR)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(other.wait, 10)
        self.addCleanup(other.stdin.close)
        self.addCleanup(other.stdout.close)
        self.assertEqual(other.stdout.readline().strip(), "False")
        later, out = self.forget("y")  # this agent runs on an external server and holds no lock itself
        self.assertEqual(later, [])
        self.assertIn("is in use by another GhostAgent window, so it was left alone", out)
        self.assertTrue(lock.exists())

    def test_a_file_of_that_name_that_is_not_a_plain_file_is_not_listed(self):
        os.symlink(self.home / "elsewhere", self.runtime / "ghostagent.lock")
        self.assertEqual(AGENT.pc_leftovers(), [])

    def test_this_runs_log_on_this_pc_goes_at_the_end(self):
        self.make_leftovers()
        os.symlink("thispc-12345", self.pc / "browser-profile" / "SingletonLock")
        log = AGENT._ConsoleLogFile(self.pc / "browser-profile" / "agent-1.log")
        self.addCleanup(log.close)
        with patch_agent("_CONSOLE_LOG", log):
            later, out = self.forget("y")
            with quiet():
                AGENT.finish_forget_pc(later)
            self.assertIsNone(AGENT._CONSOLE_LOG)
        self.assertFalse(self.pc.exists())
