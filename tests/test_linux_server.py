"""The model server on Linux (ghostagent\\llamaserver.py, preflight.py, modelcopy.py): how llama-server
is started (a session of its own, handed to the helper that ends it with the agent), the SIGINT stop,
the load watched through /proc, a build that lacks a library, CPU affinity, the log's command line,
RAM from /proc/meminfo, and which drive the model is on.

No llama-server runs here: the program started is a small Python script named llama-server."""

import os
import signal
import subprocess
import sys
import unittest
import unittest.mock as mock
from pathlib import Path

import helpers
from agent_support import AGENT, patch_agent, quiet, scratch_paths, settings

LINUX = sys.platform.startswith("linux")

# What every stand-in for llama-server starts with: its arguments, and a SIGINT that it answers by
# saying so in its output (the server's log) and ending with exit code 0.
SCRIPT_HEAD = """import http.server, signal, sys, time
args = sys.argv[1:]

def value(flag):
    return args[args.index(flag) + 1]

def interrupted(signum, frame):
    print("fake llama-server: stopped by SIGINT", flush=True)
    sys.exit(0)

signal.signal(signal.SIGINT, interrupted)
print("fake llama-server: started", flush=True)
"""

# Reads the model like llama-server does, waits a little, then answers /health.
SERVE = SCRIPT_HEAD + """
with open(value("-m"), "rb") as f:
    while f.read(1 << 20):
        pass
print("fake llama-server: model read", flush=True)
time.sleep(1.2)

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *a):
        pass

http.server.HTTPServer(("127.0.0.1", int(value("--port"))), Handler).serve_forever()
"""

IDLE = SCRIPT_HEAD + "time.sleep(60)\n"


def fails_with(text, code):
    return f"import sys\nprint({text!r}, flush=True)\nsys.exit({code})\n"


class Proc:
    """Popen's stand-in: a process that runs until terminated."""
    pid = 4

    def __init__(self):
        self.code = None

    def poll(self):
        return self.code

    def terminate(self):
        self.code = 1

    def kill(self):
        self.code = 1

    def wait(self, timeout=None):
        return self.code


@unittest.skipUnless(LINUX, "Linux only")
class ServerCase(unittest.TestCase):
    def setUp(self):
        self.folder = scratch_paths(self)

    def program(self, code, backend="cpu", executable=True):
        """A script named llama-server in bin/<backend> of the scratch folder."""
        exe = self.folder / "bin" / backend / "llama-server"
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_text(f"#!{sys.executable} -I\n" + code, encoding="utf-8")
        exe.chmod(0o755 if executable else 0o644)
        return exe

    def model_files(self, size=4 * 2**20):
        model, mmproj = self.folder / "m.gguf", self.folder / "p.gguf"
        model.write_bytes(b"\0" * size)
        mmproj.write_bytes(b"\0" * 1024)
        return [model, mmproj]

    def start(self, exe, backend="cpu", popen=None, **over):
        """LlamaServer.start with the choice of build and the model files replaced; the process is
        real unless `popen` is given. Returns (server, what was printed)."""
        server = AGENT.LlamaServer(settings(port=helpers.free_port(), **over))
        self.addCleanup(server.stop)
        with patch_agent("pick_backend", return_value=(backend, exe, None)), \
                patch_agent("model_files", return_value=self.model_files()), \
                patch_agent("server_flags", return_value=None), quiet() as out:
            if popen is not None:
                with mock.patch.object(AGENT.subprocess, "Popen", popen):
                    server.start()
            else:
                server.start()
        return server, out.getvalue()

    def log(self, server):
        return server.log_path.read_text(encoding="utf-8")

    def wait_for_log(self, server, text):
        self.assertTrue(helpers.wait_until(lambda: text in self.log(server), timeout=15), self.log(server))


class StartTests(ServerCase):
    def launch(self, **over):
        launched, added = [], []
        with patch_agent("linux_reaper_add", lambda pid: added.append(pid) or True):
            server, out = self.start(self.program(IDLE), popen=lambda args, **kw: launched.append((args, kw)) or Proc(),
                                     **over)
        return launched[-1][0], launched[-1][1], added, server

    def test_the_server_gets_a_session_of_its_own(self):
        args, kw, added, server = self.launch()
        self.assertIs(kw.get("start_new_session"), True)
        self.assertNotIn("creationflags", kw)  # subprocess refuses it off Windows
        self.assertEqual(added, [Proc.pid])    # the helper ends it when the agent is gone
        self.assertEqual(kw["cwd"], str(self.folder / "bin" / "cpu"))
        self.assertEqual(kw["env"]["LLAMA_API_KEY"], server.api_key)
        self.assertNotIn(server.api_key, self.log(server))

    def test_graceful_stop_starts_it_the_same_way(self):
        with patch_agent("has_console", return_value=True):
            args, kw, added, server = self.launch(graceful_server_stop=True)
        self.assertIs(kw.get("start_new_session"), True)
        self.assertNotIn("creationflags", kw)
        self.assertTrue(server._graceful)
        sent = []
        with mock.patch.object(AGENT.os, "kill", lambda pid, sig: sent.append((pid, sig)) or setattr(server.proc, "code", 0)):
            server.stop()
        self.assertEqual(sent, [(Proc.pid, signal.SIGINT)])

    def test_a_real_start_is_a_session_leader_out_of_the_agents_group(self):
        server, out = self.start(self.program(IDLE))
        pid = server.proc.pid
        self.assertEqual(os.getsid(pid), pid)
        self.assertEqual(os.getpgid(pid), pid)
        self.assertNotEqual(os.getpgid(pid), os.getpgid(0))  # a terminal's Ctrl+C does not reach it
        self.wait_for_log(server, "fake llama-server: started")
        server.stop()
        self.assertEqual(server.proc.returncode, -signal.SIGTERM)  # not graceful: ended at once
        self.assertNotIn("stopped by SIGINT", self.log(server))

    def test_the_log_starts_with_a_command_line_a_shell_can_read(self):
        server, out = self.start(self.program(IDLE), extra_server_args=["--api-key", "se cret", "--alias=two words"])
        first = self.log(server).splitlines()[0]
        self.assertTrue(first.startswith("command: "))
        self.assertNotIn("se cret", first)
        self.assertIn("--api-key <hidden> ", first)
        self.assertIn("'--alias=two words'", first)

    def test_a_program_linux_refuses_to_run_is_named(self):
        exe = self.program(IDLE, backend="cuda13", executable=False)
        with self.assertRaises(SystemExit) as cm:
            self.start(exe, backend="cuda13")
        text = str(cm.exception)
        self.assertIn("llama-server (cuda13 build)", text)
        self.assertNotIn("unsigned", text)
        self.assertNotIn("Windows", text)


class StopTests(ServerCase):
    def test_graceful_stop_sends_sigint_and_waits(self):
        with patch_agent("has_console", return_value=True):
            server, out = self.start(self.program(IDLE), graceful_server_stop=True)
        self.wait_for_log(server, "fake llama-server: started")
        server.stop()
        self.assertEqual(server.proc.returncode, 0)  # it ended by itself, after writing its last lines
        self.assertIn("fake llama-server: stopped by SIGINT", self.log(server))

    def test_a_server_that_ignores_sigint_is_terminated(self):
        code = "import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\nprint('deaf', flush=True)\ntime.sleep(60)\n"
        with patch_agent("has_console", return_value=True):
            server, out = self.start(self.program(code), graceful_server_stop=True)
        self.wait_for_log(server, "deaf")
        waits = []
        real_wait = server.proc.wait

        def wait(timeout=None):
            waits.append(timeout)
            return real_wait(0.3 if timeout == 15 else timeout)

        with mock.patch.object(server.proc, "wait", wait):
            server.stop()
        self.assertEqual(waits[0], 15)
        self.assertEqual(server.proc.returncode, -signal.SIGTERM)

    def test_the_home_folder_is_hidden_in_the_finished_log(self):
        home = Path(os.environ["HOME"])
        code = f"print('model at {home}/models/m.gguf', flush=True)\nimport time\ntime.sleep(60)\n"
        server, out = self.start(self.program(code))
        self.wait_for_log(server, "model at")
        server.stop()
        self.assertNotIn(str(home), self.log(server))


    def test_the_home_folder_is_hidden_in_the_log_of_a_failed_start(self):
        """The next start (another layout or build) has a log of its own, so this one is cleaned up first."""
        home = Path(os.environ["HOME"])
        server, out = self.start(self.program(f"print('cannot load {home}/models/m.gguf', flush=True)\nraise SystemExit(1)\n"))
        with quiet():
            self.assertIsNone(server.wait_ready())
        self.assertIn("cannot load", self.log(server))
        self.assertNotIn(str(home), self.log(server))


class LoadTests(ServerCase):
    def test_the_load_is_watched_until_health_answers(self):
        server, out = self.start(self.program(SERVE))
        self.assertEqual(server.load_bytes, 4 * 2**20 + 1024)
        with patch_agent("record_load_speed") as recorded, quiet() as out:
            seconds = server.wait_ready()
        self.assertIsNotNone(seconds)
        self.assertGreater(seconds, 0.5)
        self.assertIn("loading the model", out.getvalue())
        self.assertTrue(recorded.called)
        self.assertTrue(server.alive())
        self.assertGreaterEqual(AGENT.process_read_bytes(server.proc), 4 * 2**20)  # /proc/<pid>/io
        self.assertIsNotNone(AGENT.process_cpu_seconds(server.proc))
        self.assertIn("fake llama-server: model read", self.log(server))
        server.stop()
        self.assertFalse(server.alive())

    def test_the_watch_sees_what_proc_reports(self):
        server, out = self.start(self.program(SERVE))
        samples = []
        real = AGENT.LoadWatch.update

        def update(watch, now, read, log_size, cpu):
            samples.append((read, log_size, cpu))
            return real(watch, now, read, log_size, cpu)

        with mock.patch.object(AGENT.LoadWatch, "update", update), patch_agent("record_load_speed"), quiet():
            self.assertIsNotNone(server.wait_ready())
        self.assertTrue(samples)
        for read, log_size, cpu in samples:
            self.assertIsInstance(read, int)
            self.assertGreater(log_size, 0)
            self.assertIsInstance(cpu, float)
        self.assertGreaterEqual(samples[-1][0], 4 * 2**20)

    def stopped(self, code, backend="cuda13"):
        server, out = self.start(self.program(code, backend=backend), backend=backend)
        with quiet() as out:
            self.assertIsNone(server.wait_ready())
        return out.getvalue()

    def test_a_missing_library_is_named(self):
        out = self.stopped(fails_with("/x/bin/cuda13/llama-server: error while loading shared libraries: libgomp.so.1: "
                                      "cannot open shared object file: No such file or directory", 127))
        self.assertIn("The model server stopped while loading", out)
        self.assertIn("The cuda13 build of llama-server needs libgomp.so.1, which this PC does not have.", out)
        self.assertNotIn("DLL", out)
        self.assertNotIn("Visual C++", out)

    def test_an_older_c_library_is_named(self):
        out = self.stopped(fails_with("/x/llama-server: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.38' not found "
                                      "(required by /x/libllama.so)", 1))
        self.assertIn("The cuda13 build of llama-server needs newer system libraries than this PC has (GLIBC_2.38).", out)

    def test_exit_code_127_without_a_name(self):
        out = self.stopped(fails_with("something went wrong", 127), backend="vulkan")
        self.assertIn("The vulkan build of llama-server could not load a library it needs", out)
        self.assertIn("build-ghostagent.sh", out)

    def test_another_failure_is_not_called_a_missing_library(self):
        out = self.stopped(fails_with("error: failed to load model", 1))
        self.assertIn("failed to load model", out)  # the log's last lines are shown
        self.assertNotIn("needs", out)
        self.assertNotIn("library", out)


@unittest.skipUnless(LINUX, "Linux only")
class AffinityTests(unittest.TestCase):
    def child(self):
        child = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(30)"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        return child

    def test_affinity_mask_on_a_real_child_process(self):
        child = self.child()
        mine = sorted(os.sched_getaffinity(0))
        cpu = mine[-1]
        self.assertEqual(AGENT.set_process_affinity(child, 1 << cpu), 1 << cpu)
        self.assertEqual(os.sched_getaffinity(child.pid), {cpu})
        spare = max(mine) + 1  # a CPU the agent may not use is dropped from the mask
        self.assertEqual(AGENT.set_process_affinity(child, 1 << mine[0] | 1 << spare), 1 << mine[0])
        self.assertEqual(os.sched_getaffinity(child.pid), {mine[0]})
        with quiet() as out:
            self.assertIsNone(AGENT.set_process_affinity(child, 1 << spare))
        self.assertIn("could not be applied", out.getvalue())
        self.assertEqual(os.sched_getaffinity(child.pid), {mine[0]})  # left as it was
        self.assertIsNone(AGENT.set_process_affinity(None, 1))

    def test_the_server_start_applies_the_mask(self):
        folder = scratch_paths(self)
        exe = folder / "bin" / "cpu" / "llama-server"
        exe.parent.mkdir(parents=True)
        exe.write_text(f"#!{sys.executable} -I\nimport time\ntime.sleep(60)\n", encoding="utf-8")
        exe.chmod(0o755)
        cpu = min(os.sched_getaffinity(0))
        server = AGENT.LlamaServer(settings(port=helpers.free_port()))
        server.affinity_mask = 1 << cpu
        self.addCleanup(server.stop)
        with patch_agent("pick_backend", return_value=("cpu", exe, None)), \
                patch_agent("model_files", return_value=[Path("m.gguf"), Path("p.gguf")]), \
                patch_agent("server_flags", return_value=None), quiet() as out:
            server.start()
        self.assertEqual(os.sched_getaffinity(server.proc.pid), {cpu})
        self.assertIn(f"mask {1 << cpu:#x}", out.getvalue())


@unittest.skipUnless(LINUX, "Linux only")
class CommandLineTests(unittest.TestCase):
    def test_the_log_line_hides_keys_and_the_home_folder(self):
        home = str(Path.home())
        line = AGENT.loggable_command(["/x/llama-server", "--api-key", "secret1", "--api-key=secret2", "-m",
                                       home + "/my models/m.gguf", "--alias", "it's"])
        self.assertNotIn("secret1", line)
        self.assertNotIn("secret2", line)
        self.assertNotIn(home, line)
        self.assertIn("my models/m.gguf'", line)   # quoted as a shell reads it, not as cmd.exe does
        self.assertIn("""'it'"'"'s'""", line)
        self.assertNotIn('"/x', line)
        self.assertTrue(line.startswith("/x/llama-server --api-key <hidden> --api-key=<hidden> -m "))
        # an argument that only looks like the placeholder is quoted like any other
        self.assertEqual(AGENT.loggable_command(["x", "--alias", "<hidden>"]), "x --alias '<hidden>'")


@unittest.skipUnless(LINUX, "Linux only")
class MemoryTests(unittest.TestCase):
    def test_real_memory_status(self):
        m = AGENT.memory_status()
        self.assertEqual(set(m), {"total", "avail", "commit_avail"})
        self.assertGreater(m["total"], 2**30)
        self.assertTrue(0 < m["avail"] <= m["total"])
        self.assertGreaterEqual(m["commit_avail"], m["avail"])  # free swap counts on top

    def check(self, total_gb, avail_gb, answer=None, interactive=False):
        status = {"total": total_gb * 2**30, "avail": avail_gb * 2**30, "commit_avail": avail_gb * 2**30}
        with patch_agent("linux_memory_status", return_value=status), patch_agent("ram_need_gb", return_value=22), \
                mock.patch("builtins.input", lambda prompt="": answer), quiet() as out:
            AGENT.check_ram(settings(), interactive)
        return out.getvalue()

    def test_check_ram_reads_linux_memory(self):
        self.assertEqual(self.check(64, 40), "")
        self.assertIn("Only 10 GB of memory is free right now", self.check(64, 10))
        self.assertIn("This PC has 16 GB of RAM", self.check(16, 12))
        self.assertIn("This PC has 16 GB of RAM", self.check(16, 12, answer="y", interactive=True))
        with self.assertRaises(SystemExit):
            self.check(16, 12, answer="n", interactive=True)

    def test_no_meminfo_means_no_check(self):
        with patch_agent("linux_memory_status", return_value=None), quiet() as out:
            AGENT.check_ram(settings(), True)
        self.assertEqual(out.getvalue(), "")


@unittest.skipUnless(LINUX, "Linux only")
class DriveTests(unittest.TestCase):
    def test_drive_type_follows_what_linux_says_about_the_disk(self):
        folder = helpers.temp_dir(self)
        asked = []
        with patch_agent("linux_is_removable", lambda path: asked.append(Path(path)) or True):
            self.assertEqual(AGENT.drive_type(folder / "m.gguf"), AGENT.DRIVE_REMOVABLE)
        self.assertEqual(asked, [folder])  # a file that is not there yet: its folder
        with patch_agent("linux_is_removable", return_value=False):
            self.assertEqual(AGENT.drive_type(folder), 3)
        self.assertIn(AGENT.drive_type(folder), (2, 3))  # the real answer for the scratch folder

    def test_same_drive_compares_file_systems(self):
        folder = helpers.temp_dir(self)
        (folder / "a").mkdir()
        (folder / "a" / "m.gguf").write_bytes(b"x")
        self.assertTrue(AGENT.same_drive(folder / "a" / "m.gguf", folder))
        self.assertTrue(AGENT.same_drive(folder / "a" / "m.gguf", folder / "not" / "there" / "yet"))
        self.assertNotEqual(os.stat("/proc").st_dev, folder.stat().st_dev)
        self.assertFalse(AGENT.same_drive(folder / "a" / "m.gguf", "/proc"))
        self.assertFalse(AGENT.same_drive("/proc/self", folder / "nothing"))
        with patch_agent("linux_disk_id", side_effect=OSError("gone")):
            self.assertFalse(AGENT.same_drive(folder, folder))
        # What counts is the disk, not the device number of the files: every btrfs subvolume has its own.
        (folder / "b").mkdir()
        ids = {folder / "a" / "m.gguf": ("mounted from", "/dev/sdx2", "btrfs"), folder / "a": ("device", 76),
               folder / "b": ("mounted from", "/dev/sdx2", "btrfs"), folder: ("device", 77)}
        with patch_agent("linux_disk_id", lambda path: ids[Path(path)]):
            self.assertTrue(AGENT.same_drive(folder / "a" / "m.gguf", folder / "b" / "copy" / "m.gguf"))
            self.assertFalse(AGENT.same_drive(folder / "a", folder))

    def files(self, folder):
        files = [folder / "stick" / "Holo4-35B-A3B-Q4_K_M.gguf", folder / "stick" / "Holo4-35B-A3B-mmproj-f16.gguf"]
        files[0].parent.mkdir(parents=True, exist_ok=True)
        for f in files:
            f.write_bytes(b"x" * 100)
        return files

    def decide(self, files, dest, removable, same=None):
        asked = []
        patches = [patch_agent("model_cache_dir", return_value=dest), patch_agent("read_pc_settings", return_value={}),
                   patch_agent("write_pc_settings"), patch_agent("free_bytes", return_value=10**13),
                   patch_agent("linux_is_removable", return_value=removable),
                   patch_agent("ask_console", lambda question, **kw: asked.append(question) or ("y", "answered"))]
        if same is not None:
            patches.append(patch_agent("same_drive", return_value=same))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        with quiet():
            got = AGENT.decide_model_copy(settings(model=str(files[0]), mmproj=str(files[1])), True)
        for p in patches:
            p.stop()
        return got, asked

    def test_a_model_on_this_pcs_disk_is_not_copied(self):
        folder = helpers.temp_dir(self)
        got, asked = self.decide(self.files(folder), folder / "pc" / "models", removable=True)
        self.assertFalse(got)       # the same file system: nothing to gain
        self.assertEqual(asked, [])

    def test_a_model_on_a_removable_drive_gets_the_question(self):
        folder = helpers.temp_dir(self)
        got, asked = self.decide(self.files(folder), folder / "pc" / "models", removable=True, same=False)
        self.assertTrue(got)
        self.assertEqual(len(asked), 1)
        got, asked = self.decide(self.files(folder), folder / "pc" / "models", removable=False, same=False)
        self.assertFalse(got)       # a fixed disk that never loaded slowly: not asked
        self.assertEqual(asked, [])

    def test_no_holoagent_folder_is_moved_on_linux(self):
        folder = helpers.temp_dir(self)
        files = self.files(folder)
        old = folder / "local" / "HoloAgent" / "models"
        old.mkdir(parents=True)
        (old / "keep.gguf").write_bytes(b"x")
        dest = folder / "pc" / "models"
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(folder / "local")}), \
                patch_agent("model_cache_dir", return_value=dest), \
                patch_agent("copy_model_file", lambda src, *a: src), patch_agent("prune_model_cache"), quiet():
            got = AGENT.model_files(settings(model=str(files[0]), mmproj=str(files[1])), copy=True)
        self.assertEqual(got, files)
        self.assertTrue((old / "keep.gguf").is_file())
        self.assertEqual(list(dest.iterdir()), [])


@unittest.skipUnless(LINUX, "Linux only")
class WordingTests(unittest.TestCase):
    def test_messages_name_the_linux_build_script(self):
        self.assertEqual(AGENT.BUILD_SCRIPT_FILE, "build-ghostagent.sh")
        folder = helpers.temp_dir(self)
        missing = settings(model=str(folder / "none.gguf"), mmproj=str(folder / "none-mmproj.gguf"))
        with self.assertRaises(SystemExit) as cm:
            AGENT.check_model_files(missing)
        self.assertIn("Run build-ghostagent.sh to download it.", str(cm.exception))
        with patch_agent("active_profile", return_value=("accurate", {})), self.assertRaises(SystemExit) as cm:
            AGENT.check_model_files(missing)
        self.assertIn("Run build-ghostagent.sh --profile accurate to download it", str(cm.exception))
        self.assertNotIn(".cmd", str(cm.exception))

    def test_a_short_model_file_names_the_linux_build_script(self):
        folder = helpers.temp_dir(self)
        model = folder / "m.gguf"
        model.write_bytes(b"x" * 10)
        with patch_agent("pinned_files", return_value={"m.gguf": (20, "fast")}), self.assertRaises(SystemExit) as cm:
            AGENT.check_model_files(settings(model=str(model), mmproj=str(model)))
        self.assertIn("Run build-ghostagent.sh again.", str(cm.exception))

    def test_a_weaker_lock_down_names_the_linux_build_script(self):
        folder = scratch_paths(self)
        exe = folder / "bin" / "cpu" / "llama-server"
        exe.parent.mkdir(parents=True)
        known = (set(AGENT.REQUIRED_SERVER_FLAGS) | set(AGENT.OPTIONAL_SERVER_FLAGS)) - {"--no-slots", "--alias"}
        server = AGENT.LlamaServer(settings(port=helpers.free_port()))
        with patch_agent("pick_backend", return_value=("cpu", exe, None)), \
                patch_agent("model_files", return_value=[Path("m.gguf"), Path("p.gguf")]), \
                patch_agent("server_flags", return_value=known), \
                mock.patch.object(AGENT.subprocess, "Popen", lambda args, **kw: Proc()), quiet() as out:
            server.start()
        text = out.getvalue()
        self.assertIn("locked down less tightly", text)
        self.assertIn("does not list --alias", text)
        self.assertEqual(text.count("Run build-ghostagent.sh again"), 2)
        self.assertNotIn(".cmd", text)

    def test_a_damaged_model_names_the_linux_build_script(self):
        folder = helpers.temp_dir(self)
        src = folder / "stick" / "m.gguf"
        src.parent.mkdir()
        src.write_bytes(b"x" * 100)
        (folder / "pc").mkdir()
        notes = []
        with patch_agent("expected_sha256", return_value="0" * 64):
            self.assertEqual(AGENT.copy_model_file(src, folder / "pc", notes=notes), src)
        self.assertEqual(len(notes), 1)
        self.assertIn("build-ghostagent.sh again to repair it", notes[0])


if __name__ == "__main__":
    unittest.main()
