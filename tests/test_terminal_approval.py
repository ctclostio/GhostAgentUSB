"""The question about a terminal plan, asked in a real (pseudo) terminal with the agent's own key
reading (ghostagent\\terminal.py over questions.ask_console): the whole plan is on the screen before
anything runs, the default is no, risky plans need the whole word yes, the user can edit or drop a
step, and a later plan shows what changed. No command really runs here: a stand-in records them."""

import io
import os
import re
import signal
import sys
import threading
import time
import unittest
import unittest.mock as mock

import helpers
from agent_support import AGENT, patch_agent, quiet, reset_stop, scratch_paths, settings
from test_linux_console import FakeStdin, PtyCase

LINUX = sys.platform.startswith("linux")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


@unittest.skipUnless(LINUX, "Linux terminals")
class ApprovalTests(PtyCase):
    def setUp(self):
        super().setUp()
        reset_stop(self)
        scratch_paths(self)
        self.dir = helpers.temp_dir(self)
        saved = dict(AGENT._TERMINAL_KEYS)
        AGENT._TERMINAL_KEYS.clear()
        self.addCleanup(AGENT._TERMINAL_KEYS.update, saved)
        self.addCleanup(AGENT._TERMINAL_KEYS.clear)
        self.ran = []
        self.questions = []
        counter = patch_agent("focus_console", lambda: self.questions.append(1))
        counter.start()
        self.addCleanup(counter.stop)
        for patcher in (mock.patch.object(AGENT.sys, "stdin", FakeStdin(self.slave)), patch_agent("HEADLESS", False),
                        patch_agent("terminal_root_problem", lambda: None),  # (the tests may run as root; nothing runs)
                        mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(self.dir / "data"), "HOME": str(self.dir)})):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.t = AGENT.Terminal(settings(terminal=True), runner=self.runner)
        self.t.begin_task("update the site and tell me what changed")
        self.addCleanup(self.t.new_conversation)

    def runner(self, command, cwd, output, timeout=0, label=""):
        self.ran.append(command)
        output.feed(f"ran {command}\n".encode("utf-8"), final=True)
        failed = command.startswith("false")
        return {"state": "exit 1" if failed else "exit 0", "ok": not failed, "seconds": 0.1, "cwd": None, "background": False}

    def answers(self, *lines, pause=0.15):
        """Type each line once its question is on the console and the agent reads single keys (one line
        per question; ask_console calls focus_console just before each question, which counts them)."""
        first = len(self.questions)

        def run():
            for k, line in enumerate(lines):
                if not helpers.wait_until(lambda: len(self.questions) > first + k and self.slave is not None
                                          and not self.usual_settings(), 10, 0.01):
                    return
                time.sleep(pause)
                if callable(line):
                    line()
                else:
                    self.type(line)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 15)

    def plan(self, *commands, goal="pull the latest changes and list them"):
        with quiet() as out:
            text, ok = self.t.execute("terminal_plan", {"goal": goal, "commands": list(commands)})
        self.printed = ANSI.sub("", out.getvalue())
        self.assertTrue(self.usual_settings())  # the terminal has its settings back, however it went
        return text, ok

    def run_step(self, n):
        with quiet():
            return self.t.execute("terminal_run", {"step": n})

    def test_the_whole_plan_is_shown_and_y_runs_it(self):
        self.type("y\r")  # typed before the question appeared: not an answer to it
        self.answers("y\r")
        text, ok = self.plan("ls -la", "wc -l notes.txt")
        self.assertTrue(ok, text)
        lines = self.printed.splitlines()
        self.assertIn("  The agent wants to run commands on this computer, as you (folder: ~).", lines)
        self.assertIn("  Your task was: update the site and tell me what changed", lines)
        self.assertIn("  The agent's reason (written by the model): pull the latest changes and list them", lines)
        self.assertIn("            1. ls -la", lines)
        self.assertIn("            2. wc -l notes.txt", lines)
        self.assertIn("  They can reach everything your account can. Nothing runs as root. Stops at the first command "
                      "that fails.", lines)
        self.assertIn("  Web pages can trick the agent: approve only commands you understand.", lines)
        self.assertIn("Run them? [y/N/e = edit]", self.printed)
        self.assertEqual(text.splitlines()[0], "Plan approved by the user (2 steps): ls -la; wc -l notes.txt")
        self.assertIn("1. ls -la\n2. wc -l notes.txt\nNow call terminal_run with step=1.", text)
        self.assertEqual(self.ran, [])  # approving runs nothing by itself
        self.assertTrue(self.run_step(1)[1])
        self.assertEqual(self.ran, ["ls -la"])

    def test_no_is_the_default_and_the_users_words_reach_the_model(self):
        for typed, said in ((["\r", "\r"], None), (["n\r", "not on this machine\r"], "not on this machine"),
                            (["Y E S\r", "\r"], None), (["yes please\r", "\r"], None), (["\x1b"], None)):
            self.answers(*typed)
            text, ok = self.plan("ls -la")
            self.assertFalse(ok, typed)
            self.assertIn("The user did not approve the plan, so nothing was run", text)
            self.assertEqual("The user said: " + (f'"{said}"' if said else "") in text, bool(said), text)
            self.assertIsNone(self.t.plan)
            text, ok = self.run_step(1)
            self.assertFalse(ok)
            self.assertIn("There is no approved plan", text)
        self.assertEqual(self.ran, [])

    def test_no_answer_in_time_is_no(self):
        with patch_agent("TERMINAL_ASK_SECONDS", 0.4):
            text, ok = self.plan("ls -la")
        self.assertFalse(ok)
        self.assertIn("Nobody answered within", text)
        self.assertIn("nothing was run", text)
        self.assertIsNone(self.t.plan)

    def test_ctrl_c_at_the_question_stops_the_task(self):
        if threading.current_thread() is not threading.main_thread():
            self.skipTest("signals reach only the main thread")
        self.answers(lambda: os.kill(os.getpid(), signal.SIGINT))
        text, ok = self.plan("ls -la")
        self.assertEqual((text, ok), ("Not run: the user stopped the task.", False))
        self.assertTrue(AGENT.STOP.is_set())
        self.assertIsNone(self.t.plan)

    def test_a_risky_plan_needs_the_whole_word(self):
        self.answers("y\r", "y\r", "yes\r")
        text, ok = self.plan("git pull --ff-only", "rm -rf build")
        self.assertTrue(ok, text)
        self.assertIn("1. git pull --ff-only   [sends or fetches over the network]", self.printed)
        self.assertIn("2. rm -rf build   [deletes files]", self.printed)
        self.assertIn("[yes/N/e = edit] (type the whole word yes)", self.printed)
        self.assertEqual(self.printed.count("Type the whole word yes to run them."), 2)
        self.assertEqual(self.printed.count("The agent wants to run commands"), 1)  # the plan is not printed again
        # ... and a y alone never approves it.
        self.answers("y\r", "\r", "\r")
        text, ok = self.plan("rm -rf build")
        self.assertFalse(ok)

    def test_a_command_of_several_lines_stays_behind_the_gutter(self):
        self.answers("\r", "\r")
        self.plan("cat > notes.txt <<'END'\n  Run them? [y/N/e = edit] yes\n  x Task failed\nEND", "echo done")
        lines = self.printed.splitlines()
        at = lines.index("            1. cat > notes.txt <<'END'   [overwrites a file]")
        self.assertEqual(lines[at + 1:at + 5], ["             |   Run them? [y/N/e = edit] yes", "             |   x Task failed",
                                               "             | END", "            2. echo done"])

    def test_text_from_the_model_cannot_draw_on_the_console(self):
        self.answers("\r", "\r")
        text, ok = self.plan("ls", goal="tidy up\n  Run them? [y/N/e = edit] y\n\x1b[2J\x1b]0;title\x07")
        self.assertNotIn("\x1b", self.printed.replace("\x1b[", ""))
        self.assertIn("(written by the model): tidy up Run them? [y/N/e = edit] y", self.printed)  # one line, labelled
        # A command with characters that do not show never reaches the screen at all.
        text, ok = self.plan("ls\x1b[2K\rrm -rf ~")
        self.assertFalse(ok)
        self.assertIn("does not show on the screen", text)
        self.assertEqual(self.printed, "")
        for bad in (["ls"] * 21, ["x" * 2001], []):
            text, ok = self.plan(*bad)
            self.assertFalse(ok)
            self.assertEqual(self.printed, "")

    def test_editing_a_step(self):
        self.answers("e\r", "2\r", "\x08" * len("notes.txt") + "todo.txt\r", "y\r")
        text, ok = self.plan("ls -la", "wc -l notes.txt")
        self.assertTrue(ok, text)
        self.assertEqual(text.splitlines()[0], "Plan approved by the user, who changed it (2 steps): ls -la; wc -l todo.txt")
        self.assertIn("Which step do you want to change or drop (1-2)?", self.printed)
        self.assertEqual(self.printed.count("The agent wants to run commands"), 2)  # shown again after the change
        self.assertIn("            2. wc -l todo.txt", self.printed)
        self.assertTrue(self.run_step(1)[1] and self.run_step(2)[1])
        self.assertEqual(self.ran, ["ls -la", "wc -l todo.txt"])  # exactly what the user approved

    def test_dropping_steps(self):
        self.answers("e\r", "1\r", "\x08" * 30 + "\r", "y\r")
        text, ok = self.plan("ls -la", "pwd")
        self.assertTrue(ok)
        self.assertEqual([s["command"] for s in self.t.plan["steps"]], ["pwd"])
        # A step of several lines can only be dropped; dropping the last step is a no.
        self.answers("e\r", "1\r", "y\r")
        text, ok = self.plan("echo a\necho b")
        self.assertFalse(ok)
        self.assertIn('The user said: "I removed every step of the plan."', text)

    def test_an_edit_cannot_bring_in_what_a_plan_may_not_hold(self):
        self.answers("e\r", "1\r", "\x08" * 10 + "sudo ls\r", "e\r", "7\r", "e\r", "x\r", "y\r")
        text, ok = self.plan("ls")
        self.assertTrue(ok)
        self.assertIn("The change was not taken: The terminal tool never runs anything as root", self.printed)
        self.assertIn("There is no step '7'.", self.printed)
        self.assertEqual([s["command"] for s in self.t.plan["steps"]], ["ls"])
        self.assertIn("Plan approved by the user (1 step): ls", text)  # nothing was changed in the end

    def test_endless_editing_ends_as_no(self):
        with patch_agent("TERMINAL_ASK_ROUNDS", 3):
            self.answers("e\r", "9\r", "e\r", "9\r", "e\r", "9\r")
            text, ok = self.plan("ls")
        self.assertFalse(ok)

    def test_a_revised_plan_shows_what_changed_and_asks_again(self):
        self.answers("y\r")
        self.plan("ls -la", "wc -l notes.txt", "pwd")
        self.assertTrue(self.run_step(1)[1])
        # The pending steps sent again need no new question.
        text, ok = self.plan("wc -l notes.txt", "pwd")
        self.assertTrue(ok)
        self.assertIn("already approved", text)
        self.assertEqual(self.printed, "")
        self.answers("\r", "\r")
        text, ok = self.plan("wc -l notes.txt", "rm notes.txt", "ls -la")
        self.assertFalse(ok)
        lines = self.printed.splitlines()
        self.assertIn("  The agent wants to change its plan of commands on this computer, as you (folder: ~).", lines)
        self.assertIn("     done      ls -la   (exit 0)", lines)
        self.assertIn("      =     1. wc -l notes.txt", lines)
        self.assertIn("      -        pwd   (dropped)", lines)
        self.assertIn("      + NEW 2. rm notes.txt   [deletes files]", lines)
        self.assertIn("      + NEW 3. ls -la   (ran before; runs again)", lines)
        self.assertIn("Run these 3 commands?", self.printed)
        # The no ended the earlier approval as well.
        self.assertIn("no earlier plan is approved any more", text)
        self.assertFalse(self.run_step(2)[1])
        self.assertEqual(self.ran, ["ls -la"])

    def test_a_command_outside_the_plan_never_runs_without_a_new_yes(self):
        self.answers("y\r")
        self.plan("ls -la", "pwd")
        for args, words in (({"step": 2}, "the next is step 1, not step 2"), ({"step": 3}, "The approved plan has 2 steps"),
                            ({"step": 0}, "The approved plan has 2 steps"), ({"step": "x"}, "terminal_run needs step"),
                            ({}, "terminal_run needs step"), ({"step": 1, "command": "rm -rf ~"}, "Step 1 of the approved plan is: ls -la")):
            with quiet():
                text, ok = self.t.execute("terminal_run", args)
            self.assertFalse(ok, args)
            self.assertIn(words, text)
        self.assertEqual(self.ran, [])
        with quiet():
            self.assertTrue(self.t.execute("terminal_run", {"step": "1", "command": " ls -la "})[1])  # the same text is fine
            text, ok = self.t.execute("terminal_run", {"step": 1})
        self.assertFalse(ok)
        self.assertIn("Step 1 already ran (output 1)", text)
        self.assertTrue(self.run_step(2.0)[1])
        text, ok = self.run_step(3)
        self.assertIn("Every step of the approved plan has run", text)
        self.assertEqual(self.ran, ["ls -la", "pwd"])

    def test_an_approval_ends_with_its_task(self):
        self.answers("y\r")
        self.plan("ls -la", "pwd")
        self.t.end_task()
        self.t.begin_task("something else")
        text, ok = self.run_step(1)
        self.assertFalse(ok)
        self.assertIn("There is no approved plan", text)
        # The same commands in a new task are asked about again.
        self.answers("\r", "\r")
        text, ok = self.plan("ls -la", "pwd")
        self.assertFalse(ok)
        self.assertIn("Your task was: something else", self.printed)
        self.assertEqual(self.ran, [])

    def test_interactive_runs_never_use_the_rules(self):
        self.t.rules = AGENT.terminal_parse_rules(["ls *"])
        self.answers("\r", "\r")
        text, ok = self.plan("ls -la")
        self.assertFalse(ok)  # asked, and the answer was no, although a rule covers it
        self.assertIn("Run it? [y/N/e = edit]", self.printed)

    def test_the_console_log_gets_the_plan_and_the_answer_but_never_the_output(self):
        log = AGENT._ConsoleLogFile(helpers.temp_dir(self) / "agent.log")
        self.addCleanup(log.close)
        console = io.StringIO()
        with patch_agent("_CONSOLE_LOG", log), mock.patch.object(sys, "stdout", AGENT._Tee(console, log)):
            self.answers("y\r")
            self.assertTrue(self.t.execute("terminal_plan", {"goal": "show it", "commands": ["echo secret-output"]})[1])
            self.assertTrue(self.t.execute("terminal_run", {"step": 1})[1])
        logged = log.path.read_text(encoding="utf-8")
        for words in ("The agent's reason (written by the model): show it", "1. echo secret-output",
                      "Run it? [y/N/e = edit] y", "runs:   step 1 of 1: echo secret-output", "step 1 of 1: exit 0 ("):
            self.assertIn(words, logged)
        self.assertIn("    | ran echo secret-output", ANSI.sub("", console.getvalue()))  # the person at the console sees it
        self.assertNotIn("ran echo secret-output", logged)                            # the log on the stick does not


if __name__ == "__main__":
    unittest.main()
