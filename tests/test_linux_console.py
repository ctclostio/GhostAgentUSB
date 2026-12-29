"""The agent in a Linux terminal (ghostagent\\questions.py, agentloop.read_task, cli.py): questions and
the Task> prompt over a pseudo-terminal, which must have its settings back on every way out; a paste
of several lines as one task; Ctrl+C; and the terminal being closed or the agent being told to end
(SIGHUP, SIGTERM), which must still stop what the agent started. Skipped on Windows."""

import builtins
import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
import unittest
import unittest.mock as mock
from pathlib import Path

import helpers
from agent_support import AGENT, patch_agent, quiet, reset_stop, scratch_paths

LINUX = sys.platform.startswith("linux")

# A child Python with a pseudo-terminal as its terminal (made its controlling one here, so Ctrl+C and
# closing it reach the child the way they do in a real terminal window). It loads the agent's package
# and then runs the code given to it; what it finds out goes to the file named in sys.argv[2].
CHILD = ("import fcntl, json, os, signal, subprocess, sys, termios, time\n"
         "from pathlib import Path\n"
         "fcntl.ioctl(0, termios.TIOCSCTTY, 0)\n"
         "sys.path.insert(0, sys.argv[1])\n"
         "from ghostagent import agentloop, cli, modelclient, questions, runstate\n"
         "OUT = Path(sys.argv[2])\n"
         "def usual():\n"
         "    flags = termios.tcgetattr(0)[3]\n"
         "    return bool(flags & termios.ICANON) and bool(flags & termios.ECHO)\n"
         "def report(value):\n"
         "    OUT.with_suffix('.tmp').write_text(json.dumps(value), encoding='utf-8')\n"
         "    os.replace(OUT.with_suffix('.tmp'), OUT)\n")


class FakeStdin:
    """sys.stdin for the agent: the terminal end of a pseudo-terminal (or any other descriptor)."""

    def __init__(self, fd):
        self.fd = fd

    def fileno(self):
        return self.fd

    def isatty(self):
        return os.isatty(self.fd)


class PtyCase(unittest.TestCase):
    """A pseudo-terminal: self.slave is the terminal's end (the agent's), self.master the end where
    the user types and reads."""

    def setUp(self):
        import pty
        self.master, self.slave = pty.openpty()
        self.addCleanup(self.close, "slave")
        self.addCleanup(self.close, "master")
        self.seen = b""

    def close(self, end):
        fd = getattr(self, end)
        if fd is not None:
            setattr(self, end, None)
            os.close(fd)

    def type(self, data):
        os.write(self.master, data if isinstance(data, bytes) else data.encode("utf-8"))

    def screen(self):
        """Everything the terminal has shown so far."""
        while self.master is not None and select.select([self.master], [], [], 0)[0]:
            try:
                data = os.read(self.master, 65536)
            except OSError:
                break
            if not data:
                break
            self.seen += data
        return self.seen.decode("utf-8", "replace")

    def wait_for(self, text, timeout=20, count=1):
        self.assertTrue(helpers.wait_until(lambda: self.screen().count(text) >= count, timeout, 0.02),
                        f"{text!r} did not appear {count} time(s) in {self.screen()!r}")

    def usual_settings(self):
        """The terminal reads line by line and shows what is typed, as it does outside the agent."""
        import termios
        flags = termios.tcgetattr(self.slave)[3]
        return bool(flags & termios.ICANON) and bool(flags & termios.ECHO)

    def when_reading_keys(self, action, pause=0.2):
        """Run action() in the background once the agent reads single keys (and has dropped what was
        typed before)."""
        def run():
            if helpers.wait_until(lambda: self.slave is not None and not self.usual_settings(), 10, 0.01):
                time.sleep(pause)
                action()
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 15)
        return thread

    def start_child(self, code, *args, term=None):
        """Start CHILD + code with the pseudo-terminal as its terminal. Returns (process, result file).
        term: the kind of terminal it is told it has (TERM). None = none, so the terminal's own line
        mode is used and not the line editor, whatever terminal the tests themselves run in."""
        out = helpers.temp_dir(self) / "result.json"
        env = {k: v for k, v in os.environ.items() if k not in ("TERM", "TERMINFO", "TERMINFO_DIRS", "NO_COLOR")}
        if term:
            env["TERM"] = term
        child = subprocess.Popen([sys.executable, "-I", "-B", "-c", CHILD + code, str(helpers.AGENT_DIR), str(out),
                                  *map(str, args)],
                                 stdin=self.slave, stdout=self.slave, stderr=self.slave, start_new_session=True,
                                 cwd=str(helpers.temp_dir(self)), env=env)

        def end():
            if child.poll() is None:
                child.kill()
            child.wait(10)
        self.addCleanup(end)
        return child, out

    def result(self, out, child=None, timeout=30):
        self.assertTrue(helpers.wait_until(out.exists, timeout, 0.02),
                        f"the child reported nothing; its terminal shows {self.screen()!r}")
        value = json.loads(out.read_text(encoding="utf-8"))
        out.unlink()
        return value


@unittest.skipUnless(LINUX, "Linux terminals")
class KeyboardTests(PtyCase):
    def setUp(self):
        super().setUp()
        saved = dict(AGENT._TERMINAL_KEYS)
        AGENT._TERMINAL_KEYS.clear()
        self.addCleanup(AGENT._TERMINAL_KEYS.update, saved)
        self.addCleanup(AGENT._TERMINAL_KEYS.clear)

    def test_a_terminal_can_be_asked(self):
        with mock.patch.object(AGENT.sys, "stdin", FakeStdin(self.slave)), patch_agent("HEADLESS", False):
            keys = AGENT._keyboard()
            self.assertIsInstance(keys, AGENT.LinuxKeys)
            self.assertEqual(keys.fd, self.slave)
            self.assertIs(AGENT._keyboard(), keys)  # one per run: it holds the terminal's settings
            with patch_agent("HEADLESS", True):
                self.assertIsNone(AGENT._keyboard())  # an unattended run asks nobody
        self.assertTrue(self.usual_settings())  # asking for the keyboard changes nothing yet

    def test_input_that_is_no_terminal_cannot_be_asked(self):
        read_end, write_end = os.pipe()
        self.addCleanup(os.close, read_end)
        self.addCleanup(os.close, write_end)
        with patch_agent("HEADLESS", False):
            with mock.patch.object(AGENT.sys, "stdin", FakeStdin(read_end)):
                self.assertIsNone(AGENT._keyboard())
                self.assertEqual(AGENT.ask_yes_no("Allow?"), (False, "unattended"))
            with mock.patch.object(AGENT.sys, "stdin", None):
                self.assertIsNone(AGENT._keyboard())


@unittest.skipUnless(LINUX, "Linux terminals")
class QuestionTests(PtyCase):
    """ask_console with the real keys of a terminal."""

    def setUp(self):
        super().setUp()
        reset_stop(self)
        scratch_paths(self)
        saved = dict(AGENT._TERMINAL_KEYS)
        AGENT._TERMINAL_KEYS.clear()
        self.addCleanup(AGENT._TERMINAL_KEYS.update, saved)
        self.addCleanup(AGENT._TERMINAL_KEYS.clear)
        for patcher in (mock.patch.object(AGENT.sys, "stdin", FakeStdin(self.slave)), patch_agent("HEADLESS", False)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_yes_typed_in_the_terminal(self):
        self.type("n\r")  # typed before the question: not an answer to it
        self.when_reading_keys(lambda: self.type("yex\x7fs\r"))
        with quiet():
            self.assertEqual(AGENT.ask_yes_no("Send the message?"), (True, "answered"))
        self.assertTrue(self.usual_settings())
        # The terminal showed the early "n" itself; the agent's own echo goes to its console (quiet()).
        self.assertNotIn("yes", self.screen())

    def test_escape_and_no_answer_are_no(self):
        self.when_reading_keys(lambda: self.type("y\x1b"))
        with quiet():
            self.assertEqual(AGENT.ask_yes_no("Delete it?"), (False, "cancelled"))
        self.assertTrue(self.usual_settings())
        with quiet() as out, patch_agent("ASK_SECONDS", 0.3):
            self.assertEqual(AGENT.ask_yes_no("Delete it?"), (False, "timeout"))
        self.assertIn("No answer in time", out.getvalue())
        self.assertTrue(self.usual_settings())

    def test_ctrl_c_during_a_question(self):
        if threading.current_thread() is not threading.main_thread():
            self.skipTest("signals reach only the main thread")
        self.when_reading_keys(lambda: os.kill(os.getpid(), signal.SIGINT))
        with quiet() as out:
            self.assertEqual(AGENT.ask_yes_no("Pay now?"), (False, "stopped"))
        self.assertTrue(AGENT.STOP.is_set())
        self.assertIn("Stopping after the current browser action", out.getvalue())
        self.assertTrue(self.usual_settings())

    def test_the_terminal_is_restored_when_reading_fails(self):
        keys = AGENT._keyboard()
        seen = []

        def getwch():
            seen.append(self.usual_settings())
            raise RuntimeError("the read failed")

        self.when_reading_keys(lambda: self.type("y"))
        with mock.patch.object(keys, "getwch", getwch), quiet(), self.assertRaises(RuntimeError):
            AGENT.ask_yes_no("Allow?")
        self.assertEqual(seen, [False])  # single keys while the question was open
        self.assertTrue(self.usual_settings())

    def test_a_closed_terminal_means_no(self):
        self.when_reading_keys(lambda: self.close("master"))
        with quiet():
            self.assertEqual(AGENT.ask_yes_no("Allow?"), (False, "cancelled"))

    def test_the_question_outside_the_agent_leaves_other_keyboards_alone(self):
        # msvcrt and the tests' stand-ins have no raw(): read_console_line takes them as they are.
        class Keys:
            waiting = list("ok\r")

            def kbhit(self):
                return bool(self.waiting)

            def getwch(self):
                return self.waiting.pop(0)

        keys = Keys()
        real = keys.kbhit
        keys.kbhit = lambda: keys.__dict__.pop("first", None) is None and real()
        keys.first = True  # nothing waits before the question, so nothing is dropped
        with quiet():
            self.assertEqual(AGENT.read_console_line(keys, 5), ("ok", "answered"))


@unittest.skipUnless(LINUX, "Linux terminals")
class ReadTaskTests(PtyCase):
    """read_task with the terminal's real keys; input() is a stand-in that reads the terminal the way
    the real one does (one whole line)."""

    def setUp(self):
        super().setUp()
        self.keys = AGENT.LinuxKeys(self.slave)

    def read_task(self):
        def fake_input(prompt=""):
            line = os.read(self.slave, 4096).decode("utf-8")
            if not line:
                raise EOFError
            return line.rstrip("\n")

        t0 = time.monotonic()
        with mock.patch.object(builtins, "input", fake_input), quiet() as out:
            text = AGENT.read_task("Task> ", self.keys)
        self.echo = out.getvalue()
        if self.master is not None:
            self.assertTrue(self.usual_settings())
        return text, time.monotonic() - t0

    def test_one_typed_line(self):
        self.type("find the weather\r")
        text, took = self.read_task()
        self.assertEqual(text, "find the weather")
        self.assertLess(took, 2)
        self.assertEqual(self.echo, "")

    def test_a_pasted_block_is_one_task(self):
        self.type("compare these:  \rfirst item\r\rthird item\r")
        text, took = self.read_task()
        self.assertEqual(text, "compare these:\nfirst item\n\nthird item")
        self.assertLess(took, 2)
        self.assertEqual(self.echo, "")  # the terminal showed the paste itself

    def test_a_paste_without_a_last_line_break_waits_for_enter(self):
        # How most copied text ends. The terminal does not hand over "third" until Enter is pressed.
        self.type("first\rsecond\rthird")
        self.when_reading_keys(lambda: self.type(" itemm\x7f\x1b[A\tx\r"), pause=0.6)
        text, took = self.read_task()
        self.assertEqual(text, "first\nsecond\nthird item\tx")
        self.assertGreater(took, 0.5)  # it waited for the Enter instead of starting with two lines
        self.assertEqual(self.echo, " itemm\b \b x\n")  # only what came later is shown by the agent
        self.assertEqual(self.screen().count("third"), 1)

    def test_the_letter_a_grave_is_not_taken_for_an_arrow_key(self):
        # Its code is the one that starts an arrow key on Windows.
        self.type("trouve un train\rde Lyon \u00e0 Paris")
        self.when_reading_keys(lambda: self.type(" d\u00e9j\u00e0\x1b[A\r"))
        self.assertEqual(self.read_task()[0], "trouve un train\nde Lyon \u00e0 Paris d\u00e9j\u00e0")

    def test_a_line_typed_later_is_the_next_task(self):
        self.type("first task\r")
        timer = threading.Timer(1.0, self.type, ["second task\r"])
        timer.start()
        self.addCleanup(timer.join)
        self.assertEqual(self.read_task()[0], "first task")
        timer.join()
        self.assertEqual(self.read_task()[0], "second task")

    def test_ctrl_d_ends_the_task_where_it_is(self):
        self.type("first\rsec")
        self.when_reading_keys(lambda: self.type("ond\x04"))
        self.assertEqual(self.read_task()[0], "first\nsecond")

    def test_ctrl_c_drops_the_task_and_restores_the_terminal(self):
        if threading.current_thread() is not threading.main_thread():
            self.skipTest("signals reach only the main thread")
        self.type("first\rsecond")
        self.when_reading_keys(lambda: os.kill(os.getpid(), signal.SIGINT))
        with self.assertRaises(KeyboardInterrupt):
            self.read_task()
        self.assertTrue(self.usual_settings())

    def test_a_closed_terminal_ends_the_wait(self):
        self.type("first\rsecond")
        self.when_reading_keys(lambda: self.close("master"))
        text, took = self.read_task()
        self.assertEqual(text, "first\nsecond")
        self.assertLess(took, 10)


@unittest.skipUnless(LINUX, "Linux terminals")
class RealTerminalTests(PtyCase):
    """The same through Python's own input() and the terminal's own Ctrl+C, in a child process whose
    terminal is the pseudo-terminal."""

    def test_tasks_at_the_prompt(self):
        child, out = self.start_child(
            "tasks = []\n"
            "for n in range(4):\n"
            "    try:\n"
            "        tasks.append(agentloop.read_task('Task%d> ' % n))\n"
            "    except KeyboardInterrupt:\n"
            "        tasks.append('<ctrl-c>')\n"
            "    tasks.append(usual())\n"
            "    report(tasks)\n")
        self.wait_for("Task0> ")
        self.type("first line\rsecond line\rthird")  # a paste whose last line has no line break
        time.sleep(0.7)
        self.assertFalse(out.exists(), "the task started before Enter was pressed")
        self.type(" and more\r")
        self.assertEqual(self.result(out), ["first line\nsecond line\nthird and more", True])
        self.assertEqual(self.screen().count("third"), 1)
        self.assertEqual(self.screen().count(" and more"), 1)

        self.wait_for("Task1> ")
        self.type("one typed line\r")
        self.assertEqual(self.result(out)[2:], ["one typed line", True])

        self.wait_for("Task2> ")
        self.type("a\rb\rc\r")
        self.assertEqual(self.result(out)[4:], ["a\nb\nc", True])

        self.wait_for("Task3> ")
        self.type("kept back\rnot finished")
        time.sleep(0.5)
        self.type("\x03")  # Ctrl+C while the pasted task waits for its Enter
        self.assertEqual(self.result(out)[6:], ["<ctrl-c>", True])
        self.assertEqual(child.wait(20), 0)

    def test_questions_and_ctrl_c(self):
        child, out = self.start_child(
            "got = {}\n"
            "try:\n"
            "    with modelclient.ctrl_c_stops_task():\n"
            "        got['one'] = questions.ask_yes_no('Allow one?')\n"
            "        got['usual_one'] = usual()\n"
            "        got['two'] = questions.ask_yes_no('Allow two?')\n"
            "        got['usual_two'] = usual()\n"
            "        got['stop'] = runstate.STOP.is_set()\n"
            "        print('after-two', flush=True)\n"
            "        while True:\n"
            "            time.sleep(0.02)\n"
            "except modelclient.ForcedStop:\n"
            "    got['forced'] = True\n"
            "got['usual_end'] = usual()\n"
            "report(got)\n")
        self.wait_for("Allow one?")
        time.sleep(0.3)
        self.type("y\r")
        self.wait_for("Allow two?")
        time.sleep(0.3)
        self.type("\x03")  # the first Ctrl+C: the question is over, the task is asked to stop
        self.wait_for("after-two")
        self.assertIn("Stopping after the current browser action", self.screen())
        self.type("\x03")  # the second within 3 seconds: out at once
        self.assertEqual(self.result(out), {
            "one": [True, "answered"], "usual_one": True, "two": [False, "stopped"], "usual_two": True,
            "stop": True, "forced": True, "usual_end": True})
        self.assertEqual(child.wait(20), 0)


def needs_line_editor(test):
    """Skip unless the Task> prompt can have line editing here: a described xterm and Python's readline."""
    import importlib.util
    with mock.patch.dict(os.environ, {"TERM": "xterm"}):
        if not AGENT._terminal_is_known():
            test.skipTest("this system has no description of an xterm terminal")
    if importlib.util.find_spec("readline") is None:
        test.skipTest("this Python has no readline")


@unittest.skipUnless(LINUX, "Linux terminals")
class LineEditingTests(PtyCase):
    """The Task> prompt with line editing (console.read_edited_line): the arrow keys work on the line
    instead of ending up in the task, as they do in the Windows console."""

    TASKS = ("cli._enable_ansi()\n"
             "from ghostagent import console\n"
             "if len(sys.argv) > 4:\n"
             "    console._LINE_EDITOR_CODE = sys.argv[4]\n"
             "tasks = []\n"
             "for n in range(int(sys.argv[3])):\n"
             "    try:\n"
             "        tasks.append(agentloop.read_task(console.c('Task%d> ' % n, '1;32')))\n"
             "    except KeyboardInterrupt:\n"
             "        tasks.append('<ctrl-c>')\n"
             "        print()\n"
             "    except EOFError:\n"
             "        tasks.append('<end>')\n"
             "    tasks.append(usual())\n"
             "    report({'tasks': tasks, 'editor in the agent': 'readline' in sys.modules,\n"
             "            'children': open('/proc/self/task/%d/children' % os.getpid()).read().split(),\n"
             "            'failed': console._LINE_EDITOR_FAILED})\n")

    def tasks(self, count, *args, term="xterm"):
        if term == "xterm":
            needs_line_editor(self)
        return self.start_child(self.TASKS, count, *args, term=term)

    def prompt(self, n):
        # The colour ends before the prompt's last space, and no code shows up as text.
        self.wait_for(f"\x1b[1;32mTask{n}>\x1b[0m ")
        self.assertNotIn("\x01", self.screen())
        self.assertNotIn("^[", self.screen())

    def test_arrow_keys_edit_the_line_and_bring_back_earlier_tasks(self):
        child, out = self.tasks(6)
        self.prompt(0)
        self.type("open exmple.com" + "\x1b[D" * 8 + "a\r")  # eight times left, and the missing letter
        # (the editor is a helper process: it is gone again, and the agent itself never loads it)
        self.assertEqual(self.result(out), {"tasks": ["open example.com", True], "editor in the agent": False,
                                            "children": [], "failed": False})
        self.prompt(1)
        self.type("bcd\x1b[Ha\x1b[Fe\x1b[D\x1b[3~\tz\x7f\r")  # Home, End, left, Delete, a tab, Backspace
        self.assertEqual(self.result(out)["tasks"][2:], ["abcd", True])
        self.prompt(2)
        # Every account on the PC can read the arguments of a program that runs: no earlier task in them.
        (editor,) = Path(f"/proc/{child.pid}/task/{child.pid}/children").read_text().split()
        arguments = Path(f"/proc/{editor}/cmdline").read_bytes()
        self.assertIn(b"readline", arguments)
        self.assertNotIn(b"example", arguments)
        self.type("\x1b[A\x1b[A now\r")  # twice up: the first task again
        self.assertEqual(self.result(out)["tasks"][4:], ["open example.com now", True])
        self.prompt(3)
        self.type("a\tb\r")  # a tab is text, not a request for file names
        self.assertEqual(self.result(out)["tasks"][6:], ["a\tb", True])
        self.prompt(4)
        self.type("dropped\x03")  # Ctrl+C reaches the editor and the agent: one KeyboardInterrupt, not two
        self.assertEqual(self.result(out)["tasks"][8:], ["<ctrl-c>", True])
        self.prompt(5)
        time.sleep(0.7)
        self.type("after it\r")
        self.assertEqual(self.result(out), {"tasks": ["open example.com", True, "abcd", True, "open example.com now",
                                                      True, "a\tb", True, "<ctrl-c>", True, "after it", True],
                                            "editor in the agent": False, "children": [], "failed": False})
        self.assertEqual(child.wait(20), 0)
        self.assertNotIn("Traceback", self.screen())

    def test_a_paste_of_several_lines_is_still_one_task_and_is_shown_once(self):
        child, out = self.tasks(2)
        self.prompt(0)
        self.type("first line\rsecond line\rthird")  # a paste whose last line has no line break
        time.sleep(0.7)
        self.assertFalse(out.exists(), "the task started before Enter was pressed")
        self.type(" and more\r")
        self.assertEqual(self.result(out)["tasks"], ["first line\nsecond line\nthird and more", True])
        for text in ("first line", "second line", "third", " and more"):
            self.assertEqual(self.screen().count(text), 1, text)
        self.prompt(1)
        self.type("\x1b[A\x04")  # a paste is not brought back by the up arrow; Ctrl+D on the empty line
        self.assertEqual(self.result(out)["tasks"][2:], ["<end>", True])
        self.assertEqual(child.wait(20), 0)

    def test_a_terminal_this_system_does_not_know_keeps_its_own_line_mode(self):
        for term in (None, "dumb", "no-such-terminal"):
            with self.subTest(term=term):
                self.seen = b""
                child, out = self.tasks(1, term=term)
                self.wait_for("Task0> ")
                self.type("plain\r")
                self.assertEqual(self.result(out)["tasks"], ["plain", True])
                self.assertNotIn("No entry for terminal", self.screen())
                self.assertEqual(child.wait(20), 0)

    def test_an_editor_that_cannot_be_used_is_given_up_for_the_run(self):
        # (a Python without readline, say: its helper says so, and the prompt is read the plain way)
        child, out = self.tasks(2, "import os, sys\nos.write(int(sys.argv[1]), b'{\"unusable\": true}')\n")
        self.wait_for("\x1b[1;32mTask0> \x1b[0m")
        self.type("one\r")
        self.assertEqual(self.result(out), {"tasks": ["one", True], "editor in the agent": False, "children": [],
                                            "failed": True})
        self.wait_for("\x1b[1;32mTask1> \x1b[0m")
        self.type("two\r")
        self.assertEqual(self.result(out)["tasks"][2:], ["two", True])
        self.assertEqual(child.wait(20), 0)

    def test_an_editor_that_ends_by_itself_is_given_up_too(self):
        child, out = self.tasks(1, "raise SystemExit(1)\n")
        self.wait_for("\x1b[1;32mTask0> \x1b[0m")
        self.type("one\r")
        self.assertEqual(self.result(out), {"tasks": ["one", True], "editor in the agent": False, "children": [],
                                            "failed": True})
        self.assertEqual(child.wait(20), 0)

    def test_the_terminal_closed_at_the_edited_prompt_ends_the_agent_and_the_editor(self):
        needs_line_editor(self)
        child, out = self.start_child(SHUTDOWN, 0, 20, term="xterm")
        self.wait_for("Task>\x1b[0m ")
        time.sleep(0.3)
        editors = [int(p) for p in Path(f"/proc/{child.pid}/task/{child.pid}/children").read_text().split()]
        self.assertEqual(len(editors), 1)
        self.close("master")
        code = child.wait(20)
        # (the end of input and SIGHUP race: either ends it, with the whole shutdown)
        self.assertIn(code, (0, 128 + signal.SIGHUP))
        self.assertEqual(self.result(out), ["browser.close begun", "browser.close done", "server.stop",
                                            "finish_forget_pc", f"exit {code}"])
        self.assertTrue(helpers.wait_until(lambda: gone(editors[0]), 10))

    def test_when_the_prompt_is_edited(self):
        with mock.patch.dict(os.environ, {"TERM": "xterm"}), patch_agent("_terminal_is_known", lambda: True), \
                patch_agent("HEADLESS", False), patch_agent("_LINE_EDITOR_FAILED", False):
            with patch_agent("_input_is_the_terminal", lambda: True):
                self.assertTrue(AGENT.line_editing())
                with patch_agent("HEADLESS", True):
                    self.assertFalse(AGENT.line_editing())  # nobody types in an unattended run
                with patch_agent("_LINE_EDITOR_FAILED", True):
                    self.assertFalse(AGENT.line_editing())
                with patch_agent("_terminal_is_known", lambda: False):
                    self.assertFalse(AGENT.line_editing())
            # The tests' own input is no terminal of theirs: read_task reads the plain way here.
            with patch_agent("_input_is_the_terminal", lambda: False):
                self.assertFalse(AGENT.line_editing())
        coloured = "\x1b[1;32mTask> \x1b[0m"
        self.assertEqual(AGENT._editor_prompt(coloured), "\x01\x1b[1;32m\x02Task>\x01\x1b[0m\x02 ")
        self.assertEqual(AGENT._editor_prompt("Task> "), "Task> ")

    def test_which_lines_the_up_arrow_brings_back(self):
        with patch_agent("_TYPED_LINES", []), patch_agent("TYPED_LINES_KEPT", 3):
            for text in ("one", "one", "  ", "two\nlines", " two ", "three", "four", "four"):
                AGENT.remember_line(text)
            self.assertEqual(AGENT._TYPED_LINES, ["two", "three", "four"])

    def test_which_terminals_this_system_knows(self):
        folder = helpers.temp_dir(self)
        (folder / "x").mkdir()
        (folder / "x" / "xterm-test").write_bytes(b"")
        (folder / "66").mkdir()
        (folder / "66" / "foot-test").write_bytes(b"")
        for term, known in (("xterm-test", True), ("foot-test", True), ("other", False), ("dumb", False),
                            ("", False), ("../x/xterm-test", False)):
            with mock.patch.dict(os.environ, {"TERM": term, "TERMINFO": str(folder), "HOME": str(folder)}), \
                    patch_agent("_TERMINFO_FOLDERS", ()):
                os.environ.pop("TERMINFO_DIRS", None)
                self.assertEqual(AGENT._terminal_is_known(), known, term)
        with mock.patch.dict(os.environ, {"TERM": "xterm-test", "TERMINFO_DIRS": f"/nowhere:{folder}",
                                          "HOME": "/nowhere"}), patch_agent("_TERMINFO_FOLDERS", ()):
            os.environ.pop("TERMINFO", None)
            self.assertTrue(AGENT._terminal_is_known())


# The agent's main() replaced by one that starts a program of its own (as it starts the model server:
# in its own session, so the terminal's signals do not reach it) and then waits, with the shutdown in
# a finally, as cli.run_interactive has it.
STOPPABLE = ("def main(argv=None):\n"
             "    cli._stop_on_signals()\n"
             "    server = subprocess.Popen(['sleep', '600'], start_new_session=True, stdin=subprocess.DEVNULL,\n"
             "                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
             "    report({'server': server.pid})\n"
             "    try:\n"
             "        print('ready', flush=True)\n"
             "        while True:\n"
             "            time.sleep(0.02)\n"
             "    finally:\n"
             "        print('shutting down ...', flush=True)\n"
             "        if len(sys.argv) > 3:\n"
             "            time.sleep(600)  # a shutdown that hangs\n"
             "        server.terminate()\n"
             "        server.wait()\n"
             "        report({'stopped': True})\n"
             "cli.main = main\n"
             "if len(sys.argv) > 3:\n"
             "    cli.STOP_SIGNAL_GRACE_SECONDS = float(sys.argv[3])\n"
             "code = cli.run_main([])\n"
             "sys.exit(code)\n")


# The agent's own cli.run_interactive on the terminal, with a stand-in browser (closing it takes
# sys.argv[3] seconds) and model server; every shutdown call that ran is reported.
SHUTDOWN = ("ran = []\n"
            "def note(what):\n"
            "    ran.append(what)\n"
            "    report(ran)\n"
            "class Browser:\n"
            "    attached = False\n"
            "    quit_note = None\n"
            "    def start(self):\n"
            "        pass\n"
            "    def close(self):\n"
            "        note('browser.close begun')\n"
            "        end = time.monotonic() + (float(sys.argv[3]) if len(sys.argv) > 3 else 0.6)\n"
            "        while time.monotonic() < end:\n"
            "            time.sleep(0.005)\n"
            "        note('browser.close done')\n"
            "class Server:\n"
            "    proc = None\n"
            "    log_path = None\n"
            "    def describe(self):\n"
            "        return 'stand-in'\n"
            "    def alive(self):\n"
            "        return True\n"
            "    def stop(self):\n"
            "        note('server.stop')\n"
            "cli.start_model_server = lambda server, backend: ('stand-in', 0.0)\n"
            "cli.Agent = lambda *a: None\n"
            "cli.finish_forget_pc = lambda later: note('finish_forget_pc')\n"
            "def main(argv=None):\n"
            "    cli._enable_ansi()\n"
            "    cli._stop_on_signals()\n"
            "    if len(sys.argv) > 5:\n"
            "        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGHUP})  # on its way, but not here yet\n"
            "    return cli.run_interactive({}, Server(), Browser())\n"
            "cli.main = main\n"
            "if len(sys.argv) > 4:\n"
            "    cli.STOP_SIGNAL_GRACE_SECONDS = float(sys.argv[4])\n"
            "code = cli.run_main([])\n"
            "note(f'exit {code}')\n"
            "os._exit(code)\n")


def gone(pid):
    """True when no process `pid` runs any more (one that ended and waits to be collected counts as gone)."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            return f.read().rsplit(b")", 1)[1].split()[0] == b"Z"
    except OSError:
        return True


@unittest.skipUnless(LINUX, "Linux signals")
class StopSignalTests(PtyCase):
    def start(self, *args):
        child, out = self.start_child(STOPPABLE, *args)
        server = self.result(out)["server"]

        def end():
            try:
                os.kill(server, signal.SIGKILL)
            except OSError:
                pass
        self.addCleanup(end)
        self.wait_for("ready")
        self.assertFalse(gone(server))
        return child, out, server

    def test_closing_the_terminal_stops_what_the_agent_started(self):
        child, out, server = self.start()
        self.close("master")  # the terminal window is closed: SIGHUP, and every write to it fails from now on
        self.assertEqual(self.result(out), {"stopped": True})
        self.assertEqual(child.wait(20), 128 + signal.SIGHUP)
        self.assertTrue(helpers.wait_until(lambda: gone(server), 10))

    def test_a_kill_stops_what_the_agent_started(self):
        child, out, server = self.start()
        child.send_signal(signal.SIGTERM)
        self.assertEqual(self.result(out), {"stopped": True})
        self.assertEqual(child.wait(20), 128 + signal.SIGTERM)
        self.assertTrue(helpers.wait_until(lambda: gone(server), 10))
        self.wait_for("shutting down ...")  # the terminal is still there, so it still shows what is printed

    def test_a_second_signal_does_not_cut_the_shutdown_short_and_a_hanging_one_ends(self):
        child, out, server = self.start(1.5)
        t0 = time.monotonic()
        child.send_signal(signal.SIGTERM)
        self.wait_for("shutting down ...")
        child.send_signal(signal.SIGTERM)
        child.send_signal(signal.SIGHUP)
        time.sleep(0.5)
        self.assertIsNone(child.poll())  # still shutting down
        self.assertEqual(child.wait(20), 128 + signal.SIGTERM)  # ended by the time limit, not by a signal
        self.assertGreater(time.monotonic() - t0, 1.4)

    # The shutdown itself must not be cut short either: it is what /quit runs, and what a closed
    # terminal starts when the Task> prompt notices the end of its input before SIGHUP is handled.
    def quit_and(self, then, *args):
        child, out = self.start_child(SHUTDOWN, *args)
        self.wait_for("Task> ")
        def ran():
            try:
                return json.loads(out.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return []
        if then is not None:
            self.type("/quit\r")
            self.assertTrue(helpers.wait_until(lambda: ran() == ["browser.close begun"], 20, 0.02), ran())
        if then != "nothing":
            (then or (lambda child: self.close("master")))(child)
        return child.wait(20), ran()

    def test_a_signal_during_the_shutdown_lets_it_finish(self):
        whole = ["browser.close begun", "browser.close done", "server.stop", "finish_forget_pc"]
        self.assertEqual(self.quit_and("nothing"), (0, whole + ["exit 0"]))
        self.assertEqual(self.quit_and(lambda child: child.send_signal(signal.SIGTERM)), (0, whole + ["exit 0"]))
        # (the terminal window closed while the browser was closing: the lines printed after it go nowhere)
        self.assertEqual(self.quit_and(lambda child: self.close("master")), (0, whole + ["exit 0"]))

    def test_a_shutdown_that_hangs_after_such_a_signal_still_ends(self):
        t0 = time.monotonic()
        code, ran = self.quit_and(lambda child: child.send_signal(signal.SIGTERM), 600, 1.5)
        self.assertEqual((code, ran), (128 + signal.SIGTERM, ["browser.close begun"]))
        self.assertGreater(time.monotonic() - t0, 1.4)

    def test_a_terminal_closed_at_the_prompt_before_the_signal_is_seen(self):
        # SIGHUP is held back, so the prompt's end of input comes first and the shutdown's own first
        # line ("shutting down ...") is written to a terminal that is gone.
        code, ran = self.quit_and(None, 0, 20, "hold")
        self.assertEqual((code, ran), (0, ["browser.close begun", "browser.close done", "server.stop",
                                           "finish_forget_pc", "exit 0"]))

    def test_handlers_are_set_once_and_put_back(self):
        if threading.current_thread() is not threading.main_thread():
            self.skipTest("signals are set only in the main thread")
        before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}
        self.addCleanup(lambda: [signal.signal(s, h) for s, h in before.items()])
        self.addCleanup(AGENT._SIGNALS_BEFORE.clear)
        AGENT._SIGNALS_BEFORE.clear()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)  # started under nohup
        AGENT._stop_on_signals()
        AGENT._stop_on_signals()
        self.assertIs(signal.getsignal(signal.SIGTERM), AGENT._on_stop_signal)
        self.assertIs(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)  # stays ignored
        self.assertEqual(AGENT._SIGNALS_BEFORE, {signal.SIGTERM: signal.SIG_DFL})
        # run_main puts things back when the agent ends, however it ends.
        with patch_agent("main", mock.Mock(side_effect=SystemExit(0))), patch_agent("HEADLESS", True):
            self.assertEqual(AGENT.run_main([]), 0)
        self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)
        self.assertEqual(AGENT._SIGNALS_BEFORE, {})

    def test_a_terminal_that_is_there_keeps_its_output(self):
        # Only a terminal that is gone is given up; a file or a pipe (and a live terminal) is left alone.
        fds = []
        real_dup2 = os.dup2
        with mock.patch.object(os, "dup2", lambda a, b: fds.append(b) or real_dup2(a, b)):
            AGENT._leave_closed_terminal()
        self.assertEqual(fds, [])


@unittest.skipUnless(LINUX, "Linux terminals")
class CliWordingTests(unittest.TestCase):
    def pause(self, value):
        asked = []
        env = dict(os.environ)
        env.pop("GHOSTAGENT_PAUSE", None)
        if value is not None:
            env["GHOSTAGENT_PAUSE"] = value
        with mock.patch.dict(os.environ, env, clear=True), patch_agent("HEADLESS", False), \
                mock.patch.object(builtins, "input", lambda prompt="": asked.append(prompt) or ""):
            AGENT._pause()
        return asked

    def test_the_pause_is_only_for_a_terminal_the_launcher_opened(self):
        self.assertEqual(self.pause(None), [])  # a terminal stays open by itself
        self.assertEqual(self.pause("0"), [])
        self.assertEqual(len(self.pause("1")), 1)
        with mock.patch.dict(os.environ, {"GHOSTAGENT_PAUSE": "1"}), patch_agent("HEADLESS", True), \
                mock.patch.object(builtins, "input", side_effect=AssertionError("asked")):
            AGENT._pause()  # an unattended run never waits

    def test_help_names_the_results_file_the_way_this_system_writes_paths(self):
        with quiet() as out, self.assertRaises(SystemExit):
            AGENT.parse_args(["--help"])
        text = " ".join(out.getvalue().split())
        self.assertIn("logs/results-<date>-<time>.jsonl", text)
        self.assertNotIn("logs\\results", text)


if __name__ == "__main__":
    unittest.main()
