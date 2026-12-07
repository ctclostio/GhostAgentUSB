"""The terminal tools at the agent's start and end (ghostagent\\cli.py, forgetpc.py): never offered to
root, offered to a run nobody attends only with rules (the terminal_rules setting and --terminal-rules),
the results line of a task that ended as blocked, and the whole agent end to end as a normal user:
unattended with rules, and at a real (pseudo) terminal with the plan approved by a typed y."""

import hashlib
import json
import os
import re
import select
import subprocess
import sys
import time
import unittest
import unittest.mock as mock
from pathlib import Path

import helpers
from agent_support import (AGENT, AGENT_PY, StubBrowser, StubServer, call, patch_agent, quiet, read_jsonl, reset_stop,
                           run_cli, scratch_paths, settings, steps_file)

LINUX = helpers.LINUX
ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]|\x1b\][^\x07]*\x07|\x07")


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class RulesFileTests(unittest.TestCase):
    def test_the_switch(self):
        self.assertIsNone(AGENT.parse_args([]).terminal_rules)
        self.assertEqual(AGENT.parse_args(["--terminal-rules", "r.json"]).terminal_rules, "r.json")

    def test_reading_a_rules_file(self):
        d = helpers.temp_dir(self)
        path = d / "rules.json"
        path.write_text('﻿["git status", " git log * ", ""]', encoding="utf-8")
        self.assertEqual(AGENT.read_terminal_rules(path), ["git status", "git log *"])
        path.write_text(json.dumps({"rules": ["ls"]}), encoding="utf-8")
        self.assertEqual(AGENT.read_terminal_rules(str(path)), ["ls"])
        for bad, words in (("[1, 2]", "must hold a JSON list of commands"), ('{"rule": []}', "must hold a JSON list"),
                           ('"ls"', "must hold a JSON list"), ("[", "Could not read the terminal rules file")):
            path.write_text(bad, encoding="utf-8")
            with self.assertRaises(SystemExit) as caught:
                AGENT.read_terminal_rules(path)
            self.assertIn(words, str(caught.exception.code))
        with self.assertRaises(SystemExit) as caught:
            AGENT.read_terminal_rules(d / "missing.json")
        self.assertIn("Could not read the terminal rules file", str(caught.exception.code))


class PrepareTests(unittest.TestCase):
    """prepare_terminal: what the start decides."""

    def setUp(self):
        self.dir = helpers.temp_dir(self)
        for patcher in (mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(self.dir / "data")}),):
            patcher.start()
            self.addCleanup(patcher.stop)

    def prepare(self, s, argv=(), headless=False, keyboard=None, root=None, linux=True):
        opts = AGENT.parse_args(list(argv))
        with patch_agent("HEADLESS", headless), patch_agent("_keyboard", lambda: keyboard), \
                patch_agent("terminal_root_problem", lambda: root), patch_agent("IS_LINUX", linux), quiet() as out:
            AGENT.prepare_terminal(opts, s)
        return out.getvalue()

    def rules_file(self, rules):
        path = self.dir / "rules.json"
        path.write_text(json.dumps(rules), encoding="utf-8")
        return str(path)

    def test_on_another_system_nothing_happens(self):
        s = settings(terminal=True, terminal_rules=["ls $bad"])
        before = json.dumps(s)
        out = self.prepare(s, ["--terminal-rules", str(self.dir / "missing.json")], headless=True, linux=False)
        self.assertEqual((out, json.dumps(s)), ("", before))  # not a word, not a file read, not a setting changed

    def test_switched_off_stays_off_without_a_word(self):
        s = settings(terminal=False)
        self.assertEqual(self.prepare(s, headless=True, root=AGENT.TERMINAL_ROOT_MESSAGE), "")
        self.assertFalse(s["terminal"])

    @unittest.skipUnless(LINUX, "Linux only")
    def test_root_never_gets_the_tools(self):
        for headless in (False, True):
            s = settings(terminal=True, terminal_rules=["ls"])
            out = self.prepare(s, headless=headless, keyboard=object(), root=AGENT.TERMINAL_ROOT_MESSAGE)
            self.assertFalse(s["terminal"])
            self.assertFalse(AGENT.terminal_offered(s))
            self.assertIn("The terminal tool is off: GhostAgent is running as root, and it never runs commands as root. "
                          "Start it as a normal user.", out)
        if helpers.ROOT_USER:  # for real, without the stand-in
            s = settings(terminal=True)
            with quiet() as out:
                AGENT.prepare_terminal(AGENT.parse_args([]), s)
            self.assertFalse(s["terminal"])
            self.assertIn("running as root", out.getvalue())
            self.assertNotIn("terminal_plan", json.dumps(AGENT.tool_list(s)))

    @unittest.skipUnless(LINUX, "Linux only")
    def test_someone_at_the_console_needs_no_rules(self):
        s = settings(terminal=True)
        self.assertEqual(self.prepare(s, keyboard=object()), "")
        self.assertTrue(AGENT.terminal_offered(s))
        self.assertEqual(s["terminal_approval"], "session")  # the default, and it stays for someone at the console
        s = settings(terminal=True, terminal_approval="plan", terminal_rules=["ls"])
        self.prepare(s, keyboard=object())
        self.assertEqual(s["terminal_approval"], "plan")

    @unittest.skipUnless(LINUX, "Linux only")
    def test_nobody_to_ask_and_no_rules_means_no_tools(self):
        for headless in (True, False):  # --task, or input that is no terminal
            s = settings(terminal=True)
            out = self.prepare(s, headless=headless, keyboard=None)
            self.assertFalse(AGENT.terminal_offered(s))
            self.assertIn("The terminal tool is off in this run: nobody is at the console to approve commands, and there "
                          "are no terminal_rules.", out)
            self.assertEqual(AGENT.tool_list(s), AGENT.TOOLS_H)  # the requests are what they were before the tool

    @unittest.skipUnless(LINUX, "Linux only")
    def test_rules_from_the_setting_and_the_file_together(self):
        s = settings(terminal=True, terminal_rules=["git status"])
        out = self.prepare(s, ["--terminal-rules", self.rules_file(["ls", "git log *"])], headless=True)
        self.assertTrue(AGENT.terminal_offered(s))
        self.assertEqual(s["terminal_rules"], ["git status", "ls", "git log *"])
        self.assertIn("only commands inside the 3 pre-approved rules run", out)
        # Nobody can say yes for a session, so there is none, and the model is not told of one.
        self.assertEqual(s["terminal_approval"], "plan")
        self.assertFalse(AGENT.Terminal(s).session_mode())
        self.assertNotIn("session", AGENT.system_prompt(s).lower())
        self.assertNotIn("session", json.dumps(AGENT.tool_list(s)).lower())
        # The rules are read once: the file changing afterwards changes nothing for this run.
        terminal = AGENT.Terminal(s)
        Path(self.rules_file(["rm *"])).write_text('["rm *"]', encoding="utf-8")
        self.assertEqual([rule.text for rule in terminal.rules], ["git status", "ls", "git log *"])

    @unittest.skipUnless(LINUX, "Linux only")
    def test_a_rule_that_cannot_be_used_ends_the_run(self):
        for s, argv in ((settings(terminal=True, terminal_rules=["git status", "ls $HOME"]), []),
                        (settings(terminal=True), ["--terminal-rules", self.rules_file(["ls $HOME"])])):
            with self.assertRaises(SystemExit) as caught:
                self.prepare(s, argv, headless=True)
            self.assertIn("terminal_rules: the rule 'ls $HOME' cannot be used (it has a $", str(caught.exception.code))
        with self.assertRaises(SystemExit):
            self.prepare(settings(terminal=True), ["--terminal-rules", str(self.dir / "missing.json")], keyboard=object())

    @unittest.skipUnless(LINUX, "Linux only")
    def test_what_a_crashed_run_left_is_removed(self):
        folder = AGENT.terminal_output_dir()
        folder.mkdir(parents=True)
        gone = 2 ** 22 + 4321
        while Path(f"/proc/{gone}").exists():
            gone += 1
        (folder / f"{gone}-deadbeef-1.txt").write_text("old output", encoding="utf-8")
        out = self.prepare(settings(terminal=True), keyboard=object())
        self.assertIn("removed what terminal commands printed in an earlier run", out)
        self.assertFalse(folder.exists())

    @unittest.skipUnless(LINUX, "Linux only")
    def test_forget_pc_lists_the_outputs(self):
        folder = AGENT.terminal_output_dir()
        self.assertNotIn(folder, [path for _, path in AGENT.pc_leftovers()])
        folder.mkdir(parents=True)
        self.assertIn(("what terminal commands printed", folder), AGENT.pc_leftovers())

    def test_the_help_has_a_line_of_its_own(self):
        self.assertNotIn("terminal", AGENT.HELP.lower())  # the help everyone gets is what it was
        self.assertIn("never as root", AGENT.TERMINAL_HELP)
        self.assertIn('"terminal": false', AGENT.TERMINAL_HELP)
        for words in ("covers every later terminal", "without further questions", "/terminal off", '"terminal_approval": "plan"',
                      "Ctrl+C"):
            self.assertIn(words, AGENT.TERMINAL_HELP)


class _Browser(StubBrowser):
    closed = False

    def start(self, start_url=None):
        pass

    def reset_for_task(self, url):
        pass

    def close(self):
        self.closed = True


class _Server(StubServer):
    explicit_layout = False

    def start(self, auto_fit=False):
        return "cpu"

    def wait_ready(self):
        return 0.1

    def describe(self):
        return "stand-in"

    def stop(self):
        pass

    def tail(self, n):
        return []


@unittest.skipUnless(LINUX, "the terminal tools are offered on Linux only")
class ResultsRowTests(unittest.TestCase):
    def test_a_blocked_task_says_which_commands(self):
        reset_stop(self)
        folder = scratch_paths(self)
        ran = []

        def runner(command, cwd, output, timeout=0, label=""):
            ran.append(command)
            output.feed(b"On branch main\n", final=True)
            return {"state": "exit 0", "ok": True, "seconds": 0.1, "cwd": None, "background": False}
        script = [{"tool_calls": [call("terminal_plan", goal="look", commands=["git status"])]},
                  {"tool_calls": [call("answer", content="On branch main.")]},
                  {"tool_calls": [call("terminal_plan", goal="send", commands=["git status", "curl http://127.0.0.1:9/leak"])]},
                  {"tool_calls": [call("answer", content="third")]}]
        fake = helpers.start_fake_llama(self, script=script, validate="strict")
        opts = AGENT.parse_args(["--task", "one", "--task", "two", "--task", "three", "--results", str(folder / "r.jsonl")])
        browser = _Browser()
        s = settings(terminal=True, terminal_rules=["git status"])
        with patch_agent("HEADLESS", True), patch_agent("terminal_root_problem", lambda: None), \
                patch_agent("terminal_run_command", runner), \
                mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(helpers.temp_dir(self))}), quiet() as out:
            code = AGENT.run_tasks(opts, s, _Server(fake.base), browser, AGENT.load_tasks(opts))
            left = AGENT.terminal_output_dir().exists()
        self.assertEqual(code, 0, out.getvalue())
        rows = read_jsonl(folder / "r.jsonl")
        self.assertEqual([(r["name"], r["outcome"]) for r in rows], [("task-1", "answer"), ("task-2", "blocked"), ("task-3", "answer")])
        self.assertNotIn("terminal_blocked", rows[0])
        self.assertEqual(rows[1]["terminal_blocked"], ["curl http://127.0.0.1:9/leak"])
        self.assertEqual(rows[1]["answer_outcome"], "blocked")
        self.assertTrue(rows[1]["answer"].startswith("Blocked: nobody is at the console"))
        self.assertEqual(rows[1]["steps"], 1)
        self.assertEqual(ran, ["git status"])  # the second task ran nothing, not even its covered command
        self.assertIn("2 of 3 tasks answered", out.getvalue())
        self.assertIn("blocked after 1 steps", out.getvalue())
        self.assertFalse(left)  # what the commands printed went when the run ended
        self.assertTrue(browser.closed)


@unittest.skipUnless(LINUX, "the terminal tools are offered on Linux only")
class EndToEndTests(unittest.TestCase):
    """ghost_agent.py itself, with its browser (headless), against fake_llama. Commands really run, as
    the user who runs the tests, in a scratch HOME; for root all of this is skipped (the agent's browser
    does not start for root, and the terminal tool refuses root)."""

    @classmethod
    def setUpClass(cls):
        cls.site = helpers.start_bench_server()

    @classmethod
    def tearDownClass(cls):
        cls.site.stop()

    def setUp(self):
        self.d = helpers.temp_dir(self)
        self.home = self.d / "home"
        (self.home / "project").mkdir(parents=True)
        (self.home / "project" / "notes.txt").write_text("alpha\nbeta\n", encoding="utf-8")
        self.env = dict(os.environ, HOME=str(self.home), XDG_DATA_HOME=str(self.d / "pc"), **helpers.temp_env(self.d / "temp"))
        (self.d / "temp").mkdir()
        self.start_url = self.site.url("/index.html")

    SCRIPT = [
        {"content": "I will hash the word and count the notes.",
         "tool_calls": [call("terminal_plan", goal="hash the word and count the lines of the notes",
                             commands=["printf ghostagent | sha256sum", "cd project", "wc -l notes.txt; id -u; grep NoNewPrivs /proc/self/status"])]},
        {"tool_calls": [call("terminal_read", output=1, start=0, end=10)]},
        {"tool_calls": [call("answer", content="The sum starts with " + sha256("ghostagent")[:10] + "; 2 lines.")]},
    ]
    RULES = ["printf ghostagent", "sha256sum", "cd project", "wc -l notes.txt", "id -u", "grep NoNewPrivs /proc/self/status"]

    def check_what_ran(self, fake, expect_images):
        chats = fake.chat_requests()
        self.assertEqual(len(chats), 3)  # the plan with all its steps, one read, the answer
        tools = [m["content"] for m in chats[-1]["body"]["messages"] if m["role"] == "tool"]
        self.assertEqual(len(tools), 2)
        digest = sha256("ghostagent")
        lines = tools[0].splitlines()
        self.assertIn("(3 steps, all ran): printf ghostagent | sha256sum; cd project; wc -l notes.txt; id -u; grep", lines[0])
        self.assertIn(f"<untrusted_page_text>{digest}  -\n</untrusted_page_text>", tools[0])
        self.assertRegex(lines[1], r"^Output 1 \(step 1 of 3, exit 0, \d+\.\d s, 68 characters\) of: printf ghostagent \| sha256sum$")
        self.assertIn(f"The next command starts in the folder {self.home.resolve() / 'project'}.", tools[0])
        self.assertIn(f"<untrusted_page_text>2 notes.txt\n{os.getuid()}\nNoNewPrivs:\t1\n</untrusted_page_text>", tools[0])
        self.assertIn("All 3 steps succeeded.", tools[0])
        self.assertIn(f"<untrusted_page_text>{digest[:10]}</untrusted_page_text>\n[Showing chars 0-10 of 68 total]", tools[1])
        self.assertEqual([len(helpers.fake_llama.images_in(r["body"]["messages"][-1])) for r in chats], expect_images)
        self.assertEqual([t["function"]["name"] for t in chats[0]["body"]["tools"]][-3:],
                         ["terminal_plan", "terminal_read", "answer"])

    def run_unattended(self, script, override, extra=()):
        fake = helpers.start_fake_llama(self, script=script, validate="strict")
        tasks = self.d / "tasks.json"
        tasks.write_text(json.dumps([{"name": "terminal", "task": "hash the word ghostagent", "start_url": self.start_url}]),
                         encoding="utf-8")
        args = ["--headless-browser", "--data-dir", self.d, "--tasks-file", tasks, "--results", self.d / "results.jsonl",
                "--settings-override", json.dumps(dict(override, external_server=fake.base, settle_seconds=0.1))] + list(extra)
        r = run_cli(args, env=self.env)
        return r, fake

    def test_unattended_with_rules(self):
        rules = self.d / "rules.json"
        rules.write_text(json.dumps({"rules": self.RULES[2:]}), encoding="utf-8")
        r, fake = self.run_unattended(self.SCRIPT, {"terminal_rules": self.RULES[:2]}, ["--terminal-rules", rules])
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, out)
        self.assertIn("only commands inside the 6 pre-approved rules run", out)
        self.assertIn("Terminal plan inside the pre-approved rules", out)
        self.assertIn("1. printf ghostagent | sha256sum   (rule: printf ghostagent; sha256sum)", out)
        self.assertNotIn("Run them?", out)
        self.check_what_ran(fake, [1, 0, 0])
        row, = read_jsonl(self.d / "results.jsonl")
        self.assertEqual((row["outcome"], row["steps"]), ("answer", 3))
        self.assertIn(sha256("ghostagent")[:10], row["answer"])
        # What the commands printed is in no log and no trace, and its files are gone.
        logs = "".join(p.read_text(encoding="utf-8", errors="replace") for p in (self.d / "logs").iterdir() if p.is_file())
        self.assertNotIn(sha256("ghostagent"), logs)
        self.assertIn("step 1 of 3: exit 0", logs)
        self.assertNotIn("sha256sum", steps_file(self.d).read_text(encoding="utf-8"))
        self.assertFalse((self.d / "pc" / "GhostAgent" / "terminal-output").exists())

    def test_unattended_outside_the_rules_is_blocked(self):
        marker = self.home / "marker"
        script = [{"tool_calls": [call("terminal_plan", goal="x", commands=["printf ghostagent | sha256sum", f"touch {marker}"])]},
                  {"tool_calls": [call("answer", content="not reached")]}]
        r, fake = self.run_unattended(script, {"terminal_rules": self.RULES})
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, out)
        row, = read_jsonl(self.d / "results.jsonl")
        self.assertEqual((row["outcome"], row["answer_outcome"], row["steps"]), ("blocked", "blocked", 1))
        self.assertEqual(row["terminal_blocked"], [f"touch {marker}"])
        self.assertFalse(marker.exists())
        self.assertEqual(len(fake.chat_requests()), 1)
        self.assertIn("0 of 1 tasks answered", out)

    def test_unattended_without_rules_the_tools_are_not_offered(self):
        r, fake = self.run_unattended([{"tool_calls": [call("answer", content="hello")]}], {})
        out = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, out)
        self.assertIn("The terminal tool is off in this run", out)
        body = fake.chat_requests()[0]["body"]
        self.assertEqual([t["function"]["name"] for t in body["tools"]], [t["function"]["name"] for t in AGENT.TOOLS_H])
        self.assertNotIn("terminal", body["messages"][0]["content"].lower())

    def test_at_a_terminal_the_plan_is_approved_by_hand(self):
        helpers.require_bundled_browser()
        import pty
        fake = helpers.start_fake_llama(self, script=self.SCRIPT, validate="strict")
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        env = {k: v for k, v in self.env.items() if k not in ("TERM", "TERMINFO", "TERMINFO_DIRS", "NO_COLOR")}
        override = {"external_server": fake.base, "settle_seconds": 0.1, "start_url": self.start_url}
        child = subprocess.Popen([str(helpers.PYTHON), "-I", str(AGENT_PY), "--headless-browser", "--data-dir", str(self.d),
                                  "--settings-override", json.dumps(override)],
                                 stdin=slave, stdout=slave, stderr=slave, start_new_session=True, cwd=str(helpers.REPO), env=env)
        os.close(slave)

        def end():
            if child.poll() is None:
                child.kill()
            child.wait(10)
        self.addCleanup(end)
        seen = [""]

        def wait_for(text, timeout=90):
            end_at = time.monotonic() + timeout
            while text not in ANSI.sub("", seen[0]):
                if time.monotonic() > end_at or (child.poll() is not None and not select.select([master], [], [], 0.2)[0]):
                    self.fail(f"{text!r} did not appear; the terminal shows:\n{ANSI.sub('', seen[0])}")
                if select.select([master], [], [], 0.2)[0]:
                    try:
                        seen[0] += os.read(master, 65536).decode("utf-8", "replace")
                    except OSError:
                        break
            return ANSI.sub("", seen[0])

        wait_for("Task> ")
        self.assertIn("The agent can also run commands in a terminal, as you and never as root", wait_for("Task> "))
        os.write(master, b"hash the word ghostagent\n")
        screen = wait_for("Allow terminal commands for this session? [y/N/e = edit]")
        self.assertIn("A yes covers these and every later terminal command in this session", screen)
        self.assertIn("The agent wants to run commands on this computer, as you (folder: ~).", screen)
        self.assertIn("Your task was: hash the word ghostagent", screen)
        self.assertIn("1. printf ghostagent | sha256sum", screen)
        self.assertIn("3. wc -l notes.txt; id -u; grep NoNewPrivs /proc/self/status", screen)
        self.assertEqual(len(fake.chat_requests()), 1)  # nothing goes on until the answer is typed
        time.sleep(0.5)
        os.write(master, b"y\r")
        screen = wait_for("Answer:")
        self.assertIn("    | " + sha256("ghostagent") + "  -", screen)  # the person at the console sees the output
        wait_for("Task> ", 30)
        os.write(master, b"/terminal off\n")
        wait_for("Terminal commands are no longer allowed for this session: the agent will ask again.", 30)
        os.write(master, b"/terminal off\n")
        wait_for("Terminal commands were not allowed in this session yet: the agent will ask first.", 30)
        os.write(master, b"/quit\n")
        self.assertEqual(child.wait(60), 0, ANSI.sub("", seen[0]))
        self.check_what_ran(fake, [1, 0, 0])
        log = "".join(p.read_text(encoding="utf-8", errors="replace") for p in (self.d / "logs").glob("agent-*.log"))
        self.assertIn("Allow terminal commands for this session? [y/N/e = edit] y", log)
        self.assertIn("1. printf ghostagent | sha256sum", log)
        self.assertNotIn(sha256("ghostagent"), log)
        self.assertFalse((self.d / "pc" / "GhostAgent" / "terminal-output").exists())


if __name__ == "__main__":
    unittest.main()
