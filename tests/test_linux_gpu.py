"""An NVIDIA GPU stuck in a low-power state (ghostagent\\linuxsys.py: LinuxGpuWatch, and the agent loop
that feeds it): after a step that wrote slowly, the GPU's clock is read while the model is busy, and a
clock far below its highest gets one warning. nvidia-smi is never run here: a stand-in gives its text."""

import threading
import unittest
import unittest.mock as mock

import helpers
from agent_support import AGENT, StubBrowser, call, make_agent, patch_agent, quiet

STUCK = "180, 3090, 99\n"       # what the fault looked like: 180 MHz of 3090 MHz at full load
NORMAL = "2950, 3090, 97\n"
IDLE = "225, 3090, 0\n"         # an idle card clocks down too: that is no fault


class Query:
    """A stand-in for nvidia-smi: returns the next text of a list (the last one again and again)."""

    def __init__(self, *texts):
        self.texts = list(texts)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        if isinstance(text, Exception):
            raise text
        return text


def watch(*texts, delay=0):
    query = Query(*texts)
    with patch_agent("IS_LINUX", True):
        return AGENT.LinuxGpuWatch(query=query, delay=delay), query


def request(w):
    """One request of the model, long enough for a look at the GPU."""
    w.request_begins()
    thread = w._thread
    if thread is not None:
        helpers.wait_until(lambda: w._looking.is_set() or not thread.is_alive(), 5, 0.005)
    w.request_ends()
    if thread is not None:
        thread.join(5)


class ParseTests(unittest.TestCase):
    def test_numbers_with_and_without_units(self):
        self.assertEqual(AGENT.linux_nvidia_clocks(STUCK), [(180.0, 3090.0, 99.0)])
        self.assertEqual(AGENT.linux_nvidia_clocks("180 MHz, 3090 MHz, 99 %\r\n"), [(180.0, 3090.0, 99.0)])
        self.assertEqual(AGENT.linux_nvidia_clocks(STUCK + NORMAL), [(180.0, 3090.0, 99.0), (2950.0, 3090.0, 97.0)])

    def test_what_is_not_three_numbers_is_left_out(self):
        for text in ("", None, "[N/A], [N/A], [N/A]\n", "180, [N/A], 99\n", "[Not Supported], 3090, 99\n", "180, 3090\n",
                     "180, 3090, 99, 0x4\n", "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n",
                     "180, 0, 99\n", "-1, 3090, 99\n", "180, 3090, 250\n", "nan, nan, nan\n"):
            self.assertEqual(AGENT.linux_nvidia_clocks(text), [], text)
        self.assertEqual(AGENT.linux_nvidia_clocks("[N/A], [N/A], [N/A]\n" + NORMAL), [(2950.0, 3090.0, 97.0)])

    def test_held_down_means_busy_and_far_below_the_highest_clock(self):
        held = AGENT.linux_nvidia_held_down
        self.assertEqual(held([(180.0, 3090.0, 99.0)]), (180.0, 3090.0, 99.0))
        self.assertIsNone(held([(225.0, 3090.0, 0.0)]))       # idle: a low clock is normal
        self.assertIsNone(held([(180.0, 3090.0, 49.0)]))
        self.assertIsNone(held([(2950.0, 3090.0, 97.0)]))
        self.assertIsNone(held([(773.0, 3090.0, 100.0)]))     # a quarter of the highest clock is not "far below"
        self.assertEqual(held([(772.0, 3090.0, 50.0)]), (772.0, 3090.0, 50.0))
        self.assertEqual(held([(2950.0, 3090.0, 97.0), (180.0, 3090.0, 99.0)]), (180.0, 3090.0, 99.0))  # any of several
        self.assertIsNone(held([]))

    def test_the_query_asks_for_what_is_parsed_and_copes_without_nvidia_smi(self):
        self.assertEqual(AGENT.LINUX_GPU_QUERY, "clocks.current.graphics,clocks.max.graphics,utilization.gpu")
        with patch_agent("IS_LINUX", True), mock.patch.object(AGENT.shutil, "which", lambda name: None):
            self.assertEqual(AGENT.linux_nvidia_query(), "")
            self.assertFalse(AGENT.LinuxGpuWatch().active)
        ran = []

        def run(args, **kw):
            ran.append(args)
            return mock.Mock(returncode=0, stdout=STUCK)
        with patch_agent("IS_LINUX", True), mock.patch.object(AGENT.shutil, "which", lambda name: "/usr/bin/nvidia-smi"), \
                mock.patch.object(AGENT.subprocess, "run", run):
            self.assertEqual(AGENT.linux_nvidia_query(), STUCK)
            self.assertTrue(AGENT.LinuxGpuWatch().active)
        self.assertEqual(ran, [["/usr/bin/nvidia-smi", "--query-gpu=" + AGENT.LINUX_GPU_QUERY, "--format=csv,noheader,nounits"]])
        for failure in (OSError("gone"), AGENT.subprocess.TimeoutExpired("nvidia-smi", 10)):
            def fail(args, **kw):
                raise failure
            with patch_agent("IS_LINUX", True), mock.patch.object(AGENT.shutil, "which", lambda name: "/usr/bin/nvidia-smi"), \
                    mock.patch.object(AGENT.subprocess, "run", fail):
                self.assertEqual(AGENT.linux_nvidia_query(), "")
        with patch_agent("IS_LINUX", True), mock.patch.object(AGENT.shutil, "which", lambda name: "/usr/bin/nvidia-smi"), \
                mock.patch.object(AGENT.subprocess, "run", lambda args, **kw: mock.Mock(returncode=9, stdout="No devices\n")):
            self.assertEqual(AGENT.linux_nvidia_query(), "")
        with patch_agent("IS_LINUX", False), mock.patch.object(AGENT.shutil, "which", lambda name: "C:\\nvidia-smi.exe"):
            self.assertEqual(AGENT.linux_nvidia_query(), "")       # Linux only
            self.assertFalse(AGENT.LinuxGpuWatch().active)
            self.assertFalse(AGENT.LinuxGpuWatch(query=lambda: STUCK).active)


class WatchTests(unittest.TestCase):
    def test_a_slow_step_and_a_busy_gpu_at_a_low_clock_get_one_warning(self):
        w, query = watch(STUCK)
        request(w)
        self.assertIsNone(w.step_done(7.2, 180))  # slow: worth a look, during the next request
        self.assertEqual(query.calls, 0)
        request(w)
        self.assertEqual(query.calls, 1)
        text = w.step_done(6.9, 200)
        self.assertEqual(text, "The NVIDIA GPU seems to be stuck in a low-power state: it runs at 180 MHz of 3090 MHz while "
                               "it is busy, and the model wrote only 7 tokens per second. This often happens after the PC "
                               "was asleep; restarting the PC usually fixes it.")
        for _ in range(3):  # said once, and the GPU is not asked again
            request(w)
            self.assertIsNone(w.step_done(6.9, 200))
        self.assertEqual(query.calls, 1)

    def test_a_fast_model_never_asks_the_gpu(self):
        w, query = watch(STUCK)
        for speed, tokens in ((37.0, 200), (12.0, 500), (150.0, 16), (3.0, 15), (0, 0), (None, None), ("x", "y"), (0.0, 400)):
            request(w)
            self.assertIsNone(w.step_done(speed, tokens))
        self.assertEqual(query.calls, 0)  # (a few tokens give no speed, and no speed at all is not a slow one)

    def test_a_slow_model_on_a_gpu_that_is_fine_gets_no_warning_and_the_looking_ends(self):
        w, query = watch(NORMAL)
        self.assertIsNone(w.step_done(5.0, 100))
        for _ in range(10):
            request(w)
            self.assertIsNone(w.step_done(5.0, 100))
        self.assertEqual(query.calls, AGENT.LINUX_GPU_LOOKS)  # a slow PC is not asked about for ever

    def test_an_idle_gpu_says_nothing_either_way(self):
        w, query = watch(IDLE, IDLE, STUCK)
        self.assertIsNone(w.step_done(5.0, 100))
        for _ in range(2):
            request(w)
            self.assertIsNone(w.step_done(5.0, 100))
        self.assertEqual(w.looks, 0)   # the low clock of an idle card is neither a fault nor a clean bill
        request(w)
        self.assertIn("stuck in a low-power state", w.step_done(5.0, 100))

    def test_nothing_readable_means_no_warning(self):
        for text in ("", "[N/A], [N/A], [N/A]\n", "180, [N/A], 99\n", "garbage", RuntimeError("nvidia-smi broke")):
            w, query = watch(text)
            self.assertIsNone(w.step_done(5.0, 100))
            for _ in range(4):
                request(w)
                self.assertIsNone(w.step_done(5.0, 100))
            self.assertEqual(query.calls, 4)
            self.assertFalse(w.warned)

    def test_a_request_that_ends_before_the_look_asks_nothing_and_does_not_wait(self):
        w, query = watch(STUCK, delay=30)
        self.assertIsNone(w.step_done(5.0, 100))
        w.request_begins()
        thread = w._thread
        self.assertTrue(thread.is_alive())
        w.request_ends()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(query.calls, 0)
        self.assertIsNone(w.step_done(5.0, 100))
        w.request_ends()  # (without a look under way this is nothing)

    def test_off_linux_and_without_nvidia_smi_it_does_nothing(self):
        query = Query(STUCK)
        with patch_agent("IS_LINUX", False):
            w = AGENT.LinuxGpuWatch(query=query, delay=0)
        self.assertIsNone(w.step_done(5.0, 100))
        request(w)
        self.assertIsNone(w.step_done(5.0, 100))
        self.assertEqual((query.calls, w._thread), (0, None))


class LoopTests(unittest.TestCase):
    SLOW = {"predicted_n": 120, "predicted_ms": 16000.0, "predicted_per_second": 7.5}

    def script(self):
        return [{"tool_calls": [call("click_web", element="a", x=1, y=1)], "timings": self.SLOW},
                {"tool_calls": [call("click_web", element="b", x=2, y=2)], "timings": self.SLOW},
                {"tool_calls": [call("answer", content="done")], "timings": self.SLOW}]

    def test_the_agent_warns_once_and_carries_on(self):
        agent, fake, _ = make_agent(self, self.script(), browser=StubBrowser())
        self.assertFalse(agent.gpu_watch.active)  # a model server the agent did not start: never looked at
        agent.gpu_watch, query = watch(STUCK)
        looked = threading.Event()
        real = agent.gpu_watch._look

        def look(cancel, looking):
            real(cancel, looking)
            looked.set()
        agent.gpu_watch._look = look
        real_begin = agent.gpu_watch.request_begins

        def begin():
            real_begin()
            if agent.gpu_watch._thread is not None:
                looked.wait(5)  # (the stand-in model answers at once: let the look happen first)
        agent.gpu_watch.request_begins = begin
        with quiet() as out:
            self.assertEqual(agent.run("click twice"), "done")
        printed = out.getvalue()
        self.assertEqual(printed.count("The NVIDIA GPU seems to be stuck in a low-power state"), 1)
        self.assertIn("180 MHz of 3090 MHz", printed)
        self.assertIn("only 8 tokens per second", printed)
        self.assertEqual(query.calls, 1)
        self.assertEqual(agent.last["outcome"], "answer")  # never fatal

    def test_without_a_fault_the_agent_says_nothing(self):
        for texts in ((NORMAL,), ("[N/A], [N/A], [N/A]\n",), ("",)):
            agent, fake, _ = make_agent(self, self.script(), browser=StubBrowser())
            agent.gpu_watch, query = watch(*texts)
            with quiet() as out:
                self.assertEqual(agent.run("click twice"), "done")
            self.assertNotIn("low-power", out.getvalue())

    def test_a_watch_that_is_off_is_never_asked(self):
        agent, fake, _ = make_agent(self, self.script(), browser=StubBrowser())
        with mock.patch.object(AGENT.subprocess, "run", side_effect=AssertionError("nvidia-smi must not run")):
            with quiet() as out:
                self.assertEqual(agent.run("click twice"), "done")
        self.assertNotIn("low-power", out.getvalue())


if __name__ == "__main__":
    unittest.main()
