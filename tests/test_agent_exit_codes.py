"""Unattended runs tell a model server that could not be started apart from other failures by exit
code 2, also when the start fails outright (a blocked program, no usable port) instead of the
server exiting while it loads. And what a run whose server works writes for each task. No browser,
no model: stand-ins for both."""

import unittest

import helpers
from agent_support import AGENT, StubBrowser, call, quiet, read_jsonl, reset_stop, scratch_paths, settings


class _Browser:
    def __init__(self):
        self.started = False
        self.closed = False

    def start(self, start_url=None):
        self.started = True

    def close(self):
        self.closed = True


class _FailingServer:
    """A model server whose start raises SystemExit, the way LlamaServer does for a blocked program."""

    def __init__(self, where, message):
        self.where = where
        self.message = message
        self.stopped = False
        self.explicit_layout = False

    def begin(self, interactive=True):
        if self.where == "begin":
            raise SystemExit(self.message)
        return "cpu"

    def start(self, auto_fit=False, quiet=False):
        return "cpu"

    def wait_ready(self):
        if self.where == "wait":
            raise SystemExit(self.message)
        return 1.0

    def describe(self):
        return "stand-in"

    def stop(self):
        self.stopped = True


class ServerStartFailureTests(unittest.TestCase):
    def run_tasks(self, server):
        folder = scratch_paths(self)
        opts = AGENT.parse_args(["--task", "one", "--results", str(folder / "r.jsonl")])
        browser = _Browser()
        with quiet() as out:
            code = AGENT.run_tasks(opts, settings(), server, browser, AGENT.load_tasks(opts))
        return code, out.getvalue(), browser, folder

    def test_a_start_that_fails_outright_means_exit_code_2(self):
        msg = "Windows App Control (Smart App Control or your organization's policy) blocked llama-server.exe."
        server = _FailingServer("begin", msg)
        code, out, browser, folder = self.run_tasks(server)
        self.assertEqual(code, 2)
        self.assertIn("blocked llama-server.exe", out)
        self.assertIn("no task was run", out)
        self.assertFalse(browser.started)  # the browser is not started for nothing
        self.assertTrue(server.stopped and browser.closed)
        self.assertFalse((folder / "r.jsonl").exists())

    def test_a_failure_while_waiting_for_the_server_means_exit_code_2(self):
        server = _FailingServer("wait", "The model server could not be started.")
        code, out, browser, _ = self.run_tasks(server)
        self.assertEqual(code, 2)
        self.assertIn("could not be started", out)
        self.assertTrue(server.stopped and browser.closed)


class _TaskBrowser(StubBrowser):
    """StubBrowser with what run_tasks itself calls. A task whose start page is in `unreachable` fails
    before its first step."""

    def __init__(self, unreachable=(), **kw):
        super().__init__(**kw)
        self.unreachable = unreachable
        self.starts = []

    def start(self, start_url=None):
        pass

    def close(self):
        pass

    def reset_for_task(self, url):
        self.starts.append(url)
        if url in self.unreachable:
            raise RuntimeError(f"net::ERR_CONNECTION_REFUSED at {url}")


class ResultsTests(unittest.TestCase):
    def run_tasks(self, answers, starts, unreachable=()):
        reset_stop(self)
        folder = scratch_paths(self)
        fake = helpers.start_fake_llama(self, script=[{"tool_calls": [call("answer", content=a)]} for a in answers],
                                        validate="strict")
        browser = _TaskBrowser(unreachable)
        opts = AGENT.parse_args(["--task", "unused", "--results", str(folder / "r.jsonl")])
        tasks = [{"name": f"t{i}", "task": f"task {i}", "start_url": url} for i, url in enumerate(starts, 1)]
        with quiet() as out:
            code = AGENT.run_tasks(opts, settings(), AGENT.ExternalServer(fake.base), browser, tasks)
        return code, read_jsonl(folder / "r.jsonl"), browser, out.getvalue()

    def test_a_task_that_fails_is_recorded_and_the_next_ones_run(self):
        bad = "http://127.0.0.1:9/start"
        code, rows, browser, out = self.run_tasks(["one", "three"], [None, bad, "https://example.test/3"], (bad,))
        self.assertEqual(code, 0)
        self.assertEqual([(r["name"], r["outcome"], r["steps"]) for r in rows],
                         [("t1", "answer", 1), ("t2", "error", 0), ("t3", "answer", 1)])
        self.assertEqual([rows[0]["answer"], rows[2]["answer"]], ["one", "three"])
        self.assertIn("ERR_CONNECTION_REFUSED", rows[1]["answer"])
        self.assertIsNone(rows[1]["s_per_step"])
        self.assertEqual(browser.starts, [settings()["start_url"], bad, "https://example.test/3"])
        self.assertIn("2 of 3 tasks answered", out)

    def test_half_an_emoji_in_an_answer_does_not_end_the_run(self):
        # The model may write one as the escape \ud83d in its call: valid JSON, but no UTF-8.
        code, rows, _, _ = self.run_tasks(["caf\u00e9 \U0001f600 cut \ud83d", "two"], [None, None])
        self.assertEqual(code, 0)
        self.assertEqual([(r["outcome"], r["answer"]) for r in rows],
                         [("answer", "caf\u00e9 \U0001f600 cut ?"), ("answer", "two")])


if __name__ == "__main__":
    unittest.main()
