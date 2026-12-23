"""The Linux layer under the agent (ghostagent\\linuxsys.py) and winproc's Linux branches: /proc and
/sys readers against real processes and made-up /sys trees, file locks across processes, keys over a
pseudo-terminal, the helper that ends child processes when the agent is killed, one agent at a time.
Everything but the spawn arguments is skipped on Windows."""

import errno
import io
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
import unittest
import unittest.mock as mock
from pathlib import Path

import helpers
from ghostagent import linuxsys, winproc

LINUX = sys.platform.startswith("linux")
LINUXSYS_FILE = Path(linuxsys.__file__).resolve()

# A child Python that loads linuxsys.py by its path (as `L`) and then runs the code given to it.
LOAD = ("import importlib.util, os, subprocess, sys, time\n"
        "spec = importlib.util.spec_from_file_location('linuxsys', sys.argv[1])\n"
        "L = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(L)\n")


def start_child(test, code, *args, **kwargs):
    """Start Python on LOAD + code; its output is a text pipe unless told otherwise."""
    kwargs.setdefault("stdout", subprocess.PIPE)
    kwargs.setdefault("text", True)
    child = subprocess.Popen([sys.executable, "-I", "-B", "-c", LOAD + code, str(LINUXSYS_FILE), *map(str, args)],
                             **kwargs)

    def end():
        if child.poll() is None:
            child.kill()
        child.wait(10)
        for pipe in (child.stdin, child.stdout, child.stderr):
            if pipe is not None:
                pipe.close()
    test.addCleanup(end)
    return child


def gone(pid):
    """True when no process `pid` runs any more (one that ended and waits to be collected counts as gone)."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            return f.read().rsplit(b")", 1)[1].split()[0] == b"Z"
    except OSError:
        return True


def write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def fake_cpus(sysfs, cores, capacity=None, max_freq=None, cpu_core=None):
    """A /sys tree for CPUs: cores[n] is CPU n's core_id; capacity and max_freq are per-CPU lists."""
    for n, core in enumerate(cores):
        cpu = Path(sysfs) / "devices" / "system" / "cpu" / f"cpu{n}"
        write(cpu / "topology" / "core_id", f"{core}\n")
        write(cpu / "topology" / "physical_package_id", "0\n")
        if capacity:
            write(cpu / "cpu_capacity", f"{capacity[n]}\n")
        if max_freq:
            write(cpu / "cpufreq" / "cpuinfo_max_freq", f"{max_freq[n]}\n")
    (Path(sysfs) / "devices" / "system" / "cpu" / "cpufreq").mkdir(exist_ok=True)  # not a CPU, as on a real PC
    if cpu_core is not None:
        write(Path(sysfs) / "devices" / "cpu_core" / "cpus", cpu_core + "\n")
    return sysfs


class SpawnTests(unittest.TestCase):
    """What every OS answers."""

    def test_spawn_flags(self):
        if os.name == "nt":
            self.assertEqual(winproc.spawn_flags(), {"creationflags": 0})
            self.assertEqual(winproc.spawn_flags(no_window=True), {"creationflags": winproc.CREATE_NO_WINDOW})
            self.assertEqual(winproc.spawn_flags(new_group=True, no_window=True),
                             {"creationflags": winproc.CREATE_NEW_PROCESS_GROUP | winproc.CREATE_NO_WINDOW})
            self.assertEqual(winproc.spawn_flags(new_group=True, breakaway=True),
                             {"creationflags": winproc.CREATE_NEW_PROCESS_GROUP | winproc.CREATE_BREAKAWAY_FROM_JOB})
        else:
            self.assertEqual(winproc.spawn_flags(), {})
            self.assertEqual(winproc.spawn_flags(no_window=True), {})
            self.assertEqual(winproc.spawn_flags(new_group=True), {"start_new_session": True})
            self.assertEqual(winproc.spawn_flags(breakaway=True, no_window=True), {"start_new_session": True})
        # They are Popen arguments: a child starts with them.
        run = subprocess.run([sys.executable, "-I", "-c", "print('ok')"], stdout=subprocess.PIPE,
                             **winproc.spawn_flags(no_window=True, new_group=True))
        self.assertEqual(run.stdout.strip(), b"ok")

    def test_the_server_program_is_named_per_system(self):
        if os.name == "nt":
            self.assertEqual(winproc.LLAMA_SERVER_EXE, "llama-server.exe")
            self.assertIn("llama-server.exe, an unsigned program", winproc.LLAMA_SERVER_WHAT)
        else:
            self.assertEqual(winproc.LLAMA_SERVER_EXE, "llama-server")
            self.assertNotIn(".exe", winproc.LLAMA_SERVER_WHAT)
            self.assertTrue(winproc.LLAMA_SERVER_WHAT.startswith("llama-server, "))
            self.assertTrue(winproc.has_console())

    def test_linuxsys_names_are_its_own(self):
        import ast
        tree = ast.parse(LINUXSYS_FILE.read_text(encoding="utf-8"))
        for node in tree.body:
            names = [node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else \
                [n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)] \
                if isinstance(node, ast.Assign) else []
            for name in names:
                self.assertTrue(name.lower().lstrip("_").startswith("linux") or name == "IS_LINUX", name)


@unittest.skipUnless(LINUX, "Linux only")
class ProcTests(unittest.TestCase):
    def test_memory_status(self):
        fake = write(helpers.temp_dir(self) / "meminfo",
                     "MemTotal:       65272728 kB\nMemFree:         1000000 kB\nMemAvailable:   53385080 kB\n"
                     "SwapTotal:      65272724 kB\nSwapFree:       65000000 kB\nHugePages_Total:       0\n")
        self.assertEqual(linuxsys.linux_memory_status(fake),
                         {"total": 65272728 * 1024, "avail": 53385080 * 1024,
                          "commit_avail": (53385080 + 65000000) * 1024})
        write(fake, "MemTotal: 100 kB\nMemAvailable: 40 kB\n")  # no swap at all
        self.assertEqual(linuxsys.linux_memory_status(fake), {"total": 102400, "avail": 40960, "commit_avail": 40960})
        write(fake, "MemTotal: 100 kB\n")  # a kernel too old to say what is available
        self.assertIsNone(linuxsys.linux_memory_status(fake))
        self.assertIsNone(linuxsys.linux_memory_status(fake.parent / "missing"))
        real = linuxsys.linux_memory_status()
        self.assertGreater(real["total"], real["avail"])
        self.assertGreater(real["avail"], 0)
        self.assertGreaterEqual(real["commit_avail"], real["avail"])

    def test_counters_of_a_real_child(self):
        child = start_child(self, "open(sys.executable, 'rb').read(); print('read', flush=True)\n"
                                  "x = sum(i * i for i in range(3000000)); print('done', flush=True); sys.stdin.read()\n",
                            stdin=subprocess.PIPE)
        self.assertEqual(child.stdout.readline().strip(), "read")
        size = os.path.getsize(os.path.realpath(sys.executable))
        first = linuxsys.linux_proc_read_bytes(child.pid)
        self.assertGreaterEqual(first, size)
        self.assertEqual(child.stdout.readline().strip(), "done")
        cpu = linuxsys.linux_proc_cpu_seconds(child.pid)
        self.assertGreater(cpu, 0)
        self.assertLess(cpu, 60)
        self.assertGreaterEqual(linuxsys.linux_proc_read_bytes(child.pid), first)
        # winproc's names answer for a Popen, as they do on Windows.
        self.assertGreaterEqual(winproc.process_read_bytes(child), first)
        self.assertGreaterEqual(winproc.process_cpu_seconds(child), cpu)
        self.assertIsNone(winproc.process_read_bytes(object()))
        self.assertIsNone(winproc.process_cpu_seconds(object()))
        child.stdin.close()
        child.wait(10)
        self.assertIsNone(linuxsys.linux_proc_read_bytes(child.pid))
        self.assertIsNone(linuxsys.linux_proc_cpu_seconds(child.pid))
        for bad in (None, 0, -1, "1", 2 ** 40):
            self.assertIsNone(linuxsys.linux_proc_read_bytes(bad))
            self.assertIsNone(linuxsys.linux_proc_cpu_seconds(bad))

    def test_cpu_time_of_a_program_with_brackets_in_its_name(self):
        folder = helpers.temp_dir(self)
        odd = folder / "a) b (c"
        shutil.copy(shutil.which("sleep"), odd)
        child = subprocess.Popen([str(odd), "30"])
        self.addCleanup(lambda: (child.kill(), child.wait(10)))
        self.assertTrue(helpers.wait_until(lambda: linuxsys.linux_proc_cpu_seconds(child.pid) is not None, timeout=10))
        self.assertLess(linuxsys.linux_proc_cpu_seconds(child.pid), 5)

    def test_affinity(self):
        child = subprocess.Popen(["sleep", "30"])
        self.addCleanup(lambda: (child.kill(), child.wait(10)))
        mine = sorted(os.sched_getaffinity(0))
        self.assertEqual(linuxsys.linux_usable_cpus(), len(mine))
        one = 1 << mine[-1]
        # Bits for CPUs the agent may not use (or that do not exist) are dropped.
        self.assertEqual(linuxsys.linux_set_affinity(child.pid, one | 1 << 4000), one)
        self.assertEqual(os.sched_getaffinity(child.pid), {mine[-1]})
        self.assertIsNone(linuxsys.linux_set_affinity(child.pid, 1 << 4000))
        self.assertIsNone(linuxsys.linux_set_affinity(child.pid, 0))
        self.assertEqual(os.sched_getaffinity(child.pid), {mine[-1]})
        child.kill()
        child.wait(10)
        self.assertIsNone(linuxsys.linux_set_affinity(child.pid, one))


@unittest.skipUnless(LINUX, "Linux only")
class CpuTests(unittest.TestCase):
    def test_intel_hybrid_lists_its_p_cores(self):
        # 6 P-cores with two threads each, then 8 E-cores: 12 fast CPUs are 6 cores.
        cores = [0, 0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20] + list(range(24, 32))
        sysfs = fake_cpus(helpers.temp_dir(self), cores, cpu_core="0-11")
        self.assertEqual(linuxsys.linux_performance_cores(sysfs), 6)
        # This PC's kind: 6 P-cores without a second thread among 16 CPUs.
        sysfs = fake_cpus(helpers.temp_dir(self), list(range(16)), cpu_core="0-5")
        self.assertEqual(linuxsys.linux_performance_cores(sysfs), 6)
        # A list in pieces, and a CPU in it that is switched off (it has no folder).
        sysfs = fake_cpus(helpers.temp_dir(self), list(range(8)), cpu_core="0,2-3,40")
        self.assertEqual(linuxsys.linux_performance_cores(sysfs), 3)

    def test_all_cores_alike_is_none(self):
        sysfs = fake_cpus(helpers.temp_dir(self), [0, 0, 1, 1], capacity=[1024] * 4, max_freq=[4000000] * 4)
        self.assertIsNone(linuxsys.linux_performance_cores(sysfs))
        sysfs = fake_cpus(helpers.temp_dir(self), [0, 1, 2, 3])  # nothing to tell them apart by
        self.assertIsNone(linuxsys.linux_performance_cores(sysfs))
        sysfs = fake_cpus(helpers.temp_dir(self), [0, 1, 2, 3], cpu_core="0-3")  # every CPU is a P-core
        self.assertIsNone(linuxsys.linux_performance_cores(sysfs))
        self.assertIsNone(linuxsys.linux_performance_cores(helpers.temp_dir(self)))  # no /sys at all

    def test_the_fastest_cores_by_capacity_then_frequency(self):
        sysfs = fake_cpus(helpers.temp_dir(self), list(range(8)), capacity=[1024, 1024, 758, 758, 758, 758, 400, 400])
        self.assertEqual(linuxsys.linux_performance_cores(sysfs), 2)
        sysfs = fake_cpus(helpers.temp_dir(self), [0, 0, 1, 1, 2, 3, 4, 5],
                          max_freq=[5300000] * 4 + [4000000] * 4)
        self.assertEqual(linuxsys.linux_performance_cores(sysfs), 2)
        # "Preferred" cores a few percent faster than their equals are not another kind of core.
        sysfs = fake_cpus(helpers.temp_dir(self), list(range(8)), max_freq=[5700000, 5700000] + [5500000] * 6)
        self.assertIsNone(linuxsys.linux_performance_cores(sysfs))
        sysfs = fake_cpus(helpers.temp_dir(self), list(range(8)),
                          max_freq=[5700000, 5700000, 5500000, 5500000] + [4300000] * 4)
        self.assertEqual(linuxsys.linux_performance_cores(sysfs), 4)

    def test_only_the_p_cores_this_process_may_use_count(self):
        # taskset, a container or a systemd slice: 6 P-cores (two threads each), 8 E-cores.
        cores = [0, 0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20] + list(range(24, 32))
        sysfs = fake_cpus(helpers.temp_dir(self), cores, cpu_core="0-11")
        self.assertEqual(linuxsys.linux_performance_cores(sysfs, usable={0, 1}), 1)  # both threads of one core
        self.assertEqual(linuxsys.linux_performance_cores(sysfs, usable={0, 2, 12, 13}), 2)  # two P-cores, two E-cores
        self.assertEqual(linuxsys.linux_performance_cores(sysfs, usable=set(range(20))), 6)
        self.assertIsNone(linuxsys.linux_performance_cores(sysfs, usable={12, 13, 14}))  # E-cores only: all alike
        self.assertEqual(linuxsys.linux_usable_cpu_numbers(), set(os.sched_getaffinity(0)))
        # The thread count follows: never more threads than the CPUs llama-server may run on.
        with mock.patch.object(winproc, "linux_performance_cores",
                               lambda usable=None: linuxsys.linux_performance_cores(sysfs, usable)):
            for usable, threads in (({0, 2}, 2), ({0, 1}, 1), (set(range(20)), 6), ({12, 13, 14}, 3)):
                with mock.patch.object(winproc, "linux_usable_cpu_numbers", lambda: usable), \
                        mock.patch.object(winproc, "linux_usable_cpus", lambda: len(usable)), \
                        mock.patch.object(os, "cpu_count", return_value=20):
                    self.assertEqual(winproc.default_threads(), threads, usable)

    def test_threads_in_a_process_kept_to_two_cpus(self):
        mine = sorted(os.sched_getaffinity(0))
        if len(mine) < 3:
            self.skipTest("needs more than two CPUs")
        code = ("import os, sys\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "os.sched_setaffinity(0, {int(sys.argv[2]), int(sys.argv[3])})\n"
                "from ghostagent import winproc\n"
                "print(winproc.default_threads())\n")
        out = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(helpers.AGENT_DIR), str(mine[0]), str(mine[1])],
                             capture_output=True, text=True, timeout=60)
        self.assertIn(out.stdout.strip(), ("1", "2"), out.stderr)

    def test_threads_follow_the_cores(self):
        p = winproc.performance_cores()
        self.assertTrue(p is None or 1 <= p <= os.cpu_count())
        self.assertEqual(p, linuxsys.linux_performance_cores(usable=os.sched_getaffinity(0)))
        with mock.patch.object(winproc, "performance_cores", return_value=16):
            self.assertEqual(winproc.default_threads(), 8)
        with mock.patch.object(winproc, "performance_cores", return_value=6):
            self.assertEqual(winproc.default_threads(), 6)
        with mock.patch.object(winproc, "performance_cores", return_value=None):
            with mock.patch.object(winproc, "linux_usable_cpus", return_value=3):
                self.assertEqual(winproc.default_threads(), min(3, os.cpu_count()))
            with mock.patch.object(winproc, "linux_usable_cpus", return_value=64), \
                    mock.patch.object(os, "cpu_count", return_value=64):
                self.assertEqual(winproc.default_threads(), 8)


@unittest.skipUnless(LINUX, "Linux only")
class GpuTests(unittest.TestCase):
    def fake_pci(self):
        sysfs = helpers.temp_dir(self)
        for slot, kind, vendor, device, driver in (
                ("0000:00:02.0", "0x030000", "0x8086", "0x7d51", "i915"),
                ("0000:00:1f.3", "0x040380", "0x8086", "0x7728", "snd_hda_intel"),  # sound: not a GPU
                ("0000:01:00.0", "0x030200", "0x10DE", "0x2db8", None)):  # a 3D controller without a driver
            dev = sysfs / "bus" / "pci" / "devices" / slot
            write(dev / "class", kind + "\n")
            write(dev / "vendor", vendor + "\n")
            write(dev / "device", device + "\n")
            if driver:
                (sysfs / "drivers" / driver).mkdir(parents=True)
                os.symlink(sysfs / "drivers" / driver, dev / "driver")
        return sysfs

    def test_pci_gpus(self):
        self.assertEqual(linuxsys.linux_pci_gpus(self.fake_pci()), [
            {"slot": "0000:00:02.0", "vendor": "0x8086", "device": "0x7d51", "class": "0x030000", "driver": "i915"},
            {"slot": "0000:01:00.0", "vendor": "0x10de", "device": "0x2db8", "class": "0x030200", "driver": ""}])
        self.assertEqual(linuxsys.linux_pci_gpus(helpers.temp_dir(self)), [])
        for gpu in linuxsys.linux_pci_gpus():
            self.assertRegex(gpu["vendor"], r"^0x[0-9a-f]{4}$")
            self.assertTrue(gpu["class"].startswith("0x03"))

    def test_nvidia_module_and_libraries_of_two_versions(self):
        sysfs, libs, other = (helpers.temp_dir(self) for _ in range(3))
        self.assertIsNone(linuxsys.linux_nvidia_mismatch(sysfs, [libs]))  # no NVIDIA module loaded
        write(sysfs / "module" / "nvidia" / "version", "620.73.04\n")
        self.assertIsNone(linuxsys.linux_nvidia_mismatch(sysfs, [libs]))  # no libraries to compare with
        write(libs / "libnvidia-ml.so.620.85.02", "")
        os.symlink("libnvidia-ml.so.620.85.02", libs / "libnvidia-ml.so.1")
        os.symlink("libnvidia-ml.so.1", libs / "libnvidia-ml.so")
        self.assertEqual(linuxsys.linux_nvidia_mismatch(sysfs, [libs / "missing", libs]), ("620.73.04", "620.85.02"))
        # The matching libraries anywhere among the folders: no mismatch.
        write(other / "libnvidia-ml.so.620.73.04", "")
        self.assertIsNone(linuxsys.linux_nvidia_mismatch(sysfs, [libs, other]))
        write(sysfs / "module" / "nvidia" / "version", "620.85.02\n")
        self.assertIsNone(linuxsys.linux_nvidia_mismatch(sysfs, [libs]))
        real = linuxsys.linux_nvidia_mismatch()
        self.assertTrue(real is None or (len(real) == 2 and real[0] != real[1]))

    def test_vulkan_devices(self):
        self.addCleanup(setattr, linuxsys, "_LINUX_VULKAN_CACHE", None)
        linuxsys._LINUX_VULKAN_CACHE = None
        devices = linuxsys.linux_vulkan_devices()
        self.assertIsInstance(devices, list)
        for d in devices:
            self.assertTrue(d["name"])
            self.assertIn(d["kind"], ("discrete", "integrated", "virtual", "cpu", "other"))
            self.assertRegex(d["vendor"], r"^0x[0-9a-f]{4}$")
        # Asked once: the second answer needs no helper, and is the caller's own copy.
        with mock.patch.object(linuxsys.subprocess, "run", side_effect=AssertionError("asked again")):
            again = linuxsys.linux_vulkan_devices()
        self.assertEqual(again, devices)
        again.append("x")
        self.assertEqual(linuxsys.linux_vulkan_devices(), devices)

    def test_a_vulkan_helper_that_crashes_means_no_devices(self):
        self.addCleanup(setattr, linuxsys, "_LINUX_VULKAN_CACHE", None)
        crashed = subprocess.CompletedProcess([], -11, b"some layer says hello\n", b"")
        with mock.patch.object(linuxsys.subprocess, "run", return_value=crashed):
            self.assertEqual(linuxsys.linux_vulkan_devices(refresh=True), [])
        with mock.patch.object(linuxsys.subprocess, "run", side_effect=subprocess.TimeoutExpired("x", 20)):
            self.assertEqual(linuxsys.linux_vulkan_devices(refresh=True), [])
        answer = (b"MangoHud says hello\n" + linuxsys._LINUX_VULKAN_MARK.encode()
                  + b'[{"name": "llvmpipe (LLVM 21.1.8, 256 bits)", "vendor": "0x10005", "device": "0x0000", "kind": "cpu"}]\n')
        with mock.patch.object(linuxsys.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, answer, b"")):
            self.assertEqual([d["kind"] for d in linuxsys.linux_vulkan_devices(refresh=True)], ["cpu"])


@unittest.skipUnless(LINUX, "Linux only")
class RefusedProgramTests(unittest.TestCase):
    WHAT = "llama-server, a program from the official llama.cpp release"

    def start(self, path):
        with self.assertRaises(OSError) as cm:
            subprocess.Popen([str(path)])
        return cm.exception

    def test_a_file_without_execute_permission(self):
        path = write(helpers.temp_dir(self) / "llama-server", "#!/bin/sh\nexit 0\n")
        path.chmod(0o644)
        msg = winproc.blocked_message(self.start(path), self.WHAT)
        self.assertIn("Linux refused to start llama-server, a program", msg)
        self.assertIn("execute permission", msg)

    def test_a_file_that_is_no_program(self):
        path = helpers.temp_dir(self) / "llama-server"
        path.write_bytes(b"MZ\x90\x00" + bytes(200))  # a Windows program
        path.chmod(0o755)
        e = self.start(path)
        self.assertEqual(e.errno, errno.ENOEXEC)
        self.assertIn("not a program for this kind of PC", winproc.blocked_message(e, self.WHAT))

    def test_a_program_whose_loader_is_missing(self):
        path = write(helpers.temp_dir(self) / "llama-server", "#!/no/such/loader\n")
        path.chmod(0o755)
        self.assertIn("different kind of Linux", winproc.blocked_message(self.start(path), self.WHAT))

    def test_a_noexec_drive_and_a_security_rule(self):
        path = write(helpers.temp_dir(self) / "llama-server", "#!/bin/sh\n")
        path.chmod(0o755)
        refused = PermissionError(errno.EACCES, "Permission denied", str(path))

        class Mounted:
            f_flag = os.ST_NOEXEC | os.ST_NOSUID

        with mock.patch.object(linuxsys.os, "statvfs", return_value=Mounted):
            msg = linuxsys.linux_exec_problem(refused, self.WHAT)
        self.assertIn("noexec", msg)
        self.assertIn("cannot run", msg)
        # Execute permission is there and the drive allows programs: something else said no.
        for e in (refused, PermissionError(errno.EPERM, "Operation not permitted", str(path)),
                  PermissionError(errno.EACCES, "Permission denied")):
            msg = linuxsys.linux_exec_problem(e, self.WHAT)
            self.assertIn("SELinux or AppArmor", msg)
        blocked = ImportError("/x/_greenlet.so: failed to map segment from shared object: Operation not permitted")
        self.assertIn("Linux refused to start Playwright", linuxsys.linux_exec_problem(blocked, "Playwright"))

    def test_nothing_to_say_and_no_way_around(self):
        self.assertIsNone(winproc.blocked_message(FileNotFoundError(errno.ENOENT, "No such file", "/no/such/file"), self.WHAT))
        self.assertIsNone(winproc.blocked_message(FileNotFoundError(errno.ENOENT, "No such file"), self.WHAT))
        self.assertIsNone(winproc.blocked_message(OSError(errno.ENOMEM, "Cannot allocate memory"), self.WHAT))
        self.assertIsNone(winproc.blocked_message(ImportError("No module named x"), "Playwright"))
        path = write(helpers.temp_dir(self) / "llama-server", "x")
        path.chmod(0o644)
        for e in (PermissionError(errno.EACCES, "Permission denied", str(path)),
                  PermissionError(errno.EACCES, "Permission denied"), OSError(errno.ENOEXEC, "Exec format error", str(path))):
            msg = linuxsys.linux_exec_problem(e, self.WHAT).lower()
            for hint in ("chmod", "remount", "sudo", "setenforce", "mount -o"):
                self.assertNotIn(hint, msg)

    def test_missing_library_and_version(self):
        missing = linuxsys.linux_missing_library
        self.assertEqual(missing("./llama-server: error while loading shared libraries: libgomp.so.1: "
                                 "cannot open shared object file: No such file or directory"), "libgomp.so.1")
        self.assertEqual(missing("llama-server: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.38' not found "
                                 "(required by llama-server)"), "GLIBC_2.38")
        self.assertEqual(missing("x: /usr/lib/libstdc++.so.6: version `GLIBCXX_3.4.32' not found (required by ./libllama.so)\n"
                                 "x: /usr/lib/libstdc++.so.6: version `CXXABI_1.3.15' not found"), "GLIBCXX_3.4.32")
        # A backend the server loads later says it without the loader's first words, and with a path.
        self.assertEqual(missing("load_backend: failed to load /x/libggml-cuda.so: /opt/cuda/libcublas.so.13: "
                                 "cannot open shared object file: No such file or directory"), "libcublas.so.13")
        self.assertEqual(missing("failed to load libvulkan.so.1: cannot open shared object file"), "libvulkan.so.1")
        for text in ("", None, "main: server is listening on http://127.0.0.1:8080", "error: unknown argument: --x",
                     "version 1.2 not found"):
            self.assertIsNone(missing(text))


@unittest.skipUnless(LINUX, "Linux only")
class LockTests(unittest.TestCase):
    HOLD = "f = open(sys.argv[2], 'a+b'); print(L.linux_lock_file(f), flush=True); sys.stdin.read()\n"

    def test_a_lock_held_by_another_process(self):
        path = helpers.temp_dir(self) / "lock"
        holder = start_child(self, self.HOLD, path, stdin=subprocess.PIPE)
        self.assertEqual(holder.stdout.readline().strip(), "True")
        with open(path, "a+b") as f:
            self.assertFalse(linuxsys.linux_lock_file(f))
            second = start_child(self, self.HOLD, path, stdin=subprocess.PIPE)
            self.assertEqual(second.stdout.readline().strip(), "False")
            holder.stdin.close()  # the holder ends: its lock goes with it
            holder.wait(10)
            self.assertTrue(linuxsys.linux_lock_file(f))
            third = start_child(self, self.HOLD, path, stdin=subprocess.PIPE)
            self.assertEqual(third.stdout.readline().strip(), "False")
            linuxsys.linux_unlock_file(f)
            fourth = start_child(self, self.HOLD, path, stdin=subprocess.PIPE)
            self.assertEqual(fourth.stdout.readline().strip(), "True")

    def test_two_opens_in_one_process_conflict(self):
        path = helpers.temp_dir(self) / "lock"
        with open(path, "a+b") as first, open(path, "a+b") as second:
            self.assertTrue(linuxsys.linux_lock_file(first))
            self.assertTrue(linuxsys.linux_lock_file(first))  # the holder may ask again
            self.assertFalse(linuxsys.linux_lock_file(second))
            # Closing another handle to the file does not drop the lock (lockf would).
            open(path, "rb").close()
            self.assertFalse(linuxsys.linux_lock_file(second))
            self.assertTrue(linuxsys.linux_lock_file(first.fileno()))  # a file descriptor will do
            linuxsys.linux_unlock_file(first)
            self.assertTrue(linuxsys.linux_lock_file(second))
        linuxsys.linux_unlock_file(second)  # closed: nothing happens
        self.assertFalse(linuxsys.linux_lock_file(second))

    def test_one_agent_at_a_time(self):
        self.addCleanup(self.drop_instance_lock)
        path = helpers.temp_dir(self) / "ghostagent.lock"
        code = "print(L.linux_single_instance(sys.argv[2]), flush=True); sys.stdin.read()\n"
        first = start_child(self, code, path, stdin=subprocess.PIPE)
        self.assertEqual(first.stdout.readline().strip(), "False")
        second = start_child(self, code, path, stdin=subprocess.PIPE)
        self.assertEqual(second.stdout.readline().strip(), "True")
        self.assertTrue(linuxsys.linux_single_instance(path))
        first.send_signal(signal.SIGKILL)  # however the first one ends, the lock ends with it
        first.wait(10)
        self.assertFalse(linuxsys.linux_single_instance(path))
        self.assertFalse(linuxsys.linux_single_instance(path))  # asked twice by the one that holds it
        third = start_child(self, code, path, stdin=subprocess.PIPE)
        self.assertEqual(third.stdout.readline().strip(), "True")

    def test_a_lock_file_deleted_by_the_agent_that_held_it_is_taken_anew(self):
        # /forget-pc deletes the file as the agent closes. Whoever starts next must hold the file that
        # is under the name then, not the deleted one.
        self.addCleanup(self.drop_instance_lock)
        path = helpers.temp_dir(self) / "ghostagent.lock"
        self.assertFalse(linuxsys.linux_single_instance(path))
        self.assertEqual(linuxsys.linux_single_instance_holder(path), "this")
        os.unlink(path)
        self.assertIsNone(linuxsys.linux_single_instance_holder(path))  # no file, nobody
        code = "print(L.linux_single_instance(sys.argv[2]), flush=True); sys.stdin.read()\n"
        second = start_child(self, code, path, stdin=subprocess.PIPE)
        self.assertEqual(second.stdout.readline().strip(), "False")
        self.assertTrue(path.is_file())
        self.assertEqual(linuxsys.linux_single_instance_holder(path), "other")
        third = start_child(self, code, path, stdin=subprocess.PIPE)
        self.assertEqual(third.stdout.readline().strip(), "True")
        second.stdin.close()
        second.wait(10)
        self.assertIsNone(linuxsys.linux_single_instance_holder(path))  # a leftover now
        self.assertTrue(path.is_file())

    def test_the_lock_file_is_in_the_runtime_folder(self):
        self.addCleanup(self.drop_instance_lock)
        runtime = helpers.temp_dir(self)
        with mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": str(runtime)}), \
                mock.patch.object(winproc, "IS_LINUX", True):
            self.assertFalse(winproc.already_running())
            self.assertTrue((runtime / "ghostagent.lock").is_file())
            self.assertEqual(stat.S_IMODE((runtime / "ghostagent.lock").stat().st_mode) & 0o077, 0)
            code = "print(L.linux_single_instance(), flush=True)\n"
            other = start_child(self, code)
            self.assertEqual(other.stdout.readline().strip(), "True")
        # A link someone else left under the name is not followed.
        self.drop_instance_lock()
        target = write(helpers.temp_dir(self) / "victim", "keep")
        link = helpers.temp_dir(self) / "ghostagent.lock"
        os.symlink(target, link)
        self.assertFalse(linuxsys.linux_single_instance(link))
        self.assertIsNone(linuxsys._LINUX_INSTANCE_FD)

    @staticmethod
    def drop_instance_lock():
        fd, linuxsys._LINUX_INSTANCE_FD = linuxsys._LINUX_INSTANCE_FD, None
        if fd is not None:
            os.close(fd)


@unittest.skipUnless(LINUX, "Linux only")
class ReaperTests(unittest.TestCase):
    # The "agent": starts the helper, then a child in its own session that it hands over, and waits.
    AGENT = ("assert L.linux_reaper_add(1234567) is False\n"  # no helper yet: nothing is watched
             "assert L.linux_reaper_start(grace=float(sys.argv[2])) and L.linux_reaper_start()\n"
             "quiet = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, start_new_session=True)\n"
             "children = [subprocess.Popen(cmd, **quiet) for cmd in (\n"
             "    ['sleep', '300'],\n"
             "    [sys.executable, '-I', '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
             "time.sleep(300)'],\n"
             "    ['sh', '-c', 'sleep 300 & sleep 300 & wait'])]\n"
             "assert all(L.linux_reaper_add(c.pid) for c in children)\n"
             "loose = subprocess.Popen(['sleep', '300'], **quiet)\n"  # never handed over
             "time.sleep(0.5)\n"
             "inner = subprocess.run(['pgrep', '-g', str(children[2].pid)], capture_output=True, text=True).stdout.split()\n"
             "print(L._LINUX_REAPER.pid, loose.pid, *[c.pid for c in children], *inner, flush=True)\n"
             "time.sleep(300)\n")

    def start_agent(self, grace):
        agent = start_child(self, self.AGENT, grace)
        pids = [int(p) for p in agent.stdout.readline().split()]
        self.assertGreaterEqual(len(pids), 7, "the agent's children did not start")
        for pid in pids:
            self.addCleanup(lambda pid=pid: gone(pid) or os.kill(pid, signal.SIGKILL))
        return agent, pids[0], pids[1], pids[2:]

    def test_children_end_when_the_agent_is_killed(self):
        agent, helper, loose, children = self.start_agent(1)
        self.assertFalse(any(gone(pid) for pid in [helper, loose] + children))
        self.assertEqual(os.getsid(helper), helper)  # its own session: Ctrl+C in the terminal does not reach it
        agent.send_signal(signal.SIGKILL)
        agent.wait(10)
        started = time.monotonic()
        self.assertTrue(helpers.wait_until(lambda: all(gone(pid) for pid in children), timeout=15),
                        [pid for pid in children if not gone(pid)])
        # The one that ignores SIGTERM was given the grace period first, then killed.
        self.assertGreaterEqual(time.monotonic() - started, 0.8)
        self.assertTrue(helpers.wait_until(lambda: gone(helper), timeout=10))
        self.assertFalse(gone(loose))  # what was never handed over is not the helper's business

    def test_children_end_when_the_agent_ends_by_itself(self):
        agent, helper, loose, children = self.start_agent(0.2)
        agent.terminate()
        agent.wait(10)
        self.assertTrue(helpers.wait_until(lambda: all(gone(pid) for pid in children + [helper]), timeout=15))

    def test_a_reused_process_id_is_left_alone(self):
        # The helper notes when each process started; one that ended and whose number went to someone
        # else is not touched. Here: the number is handed over, the process ends, and the helper's
        # record is checked against a stand-in with the same number and another start time.
        code = linuxsys._LINUX_REAPER_CODE
        self.assertIn("now != start", code)
        victim = subprocess.Popen(["sleep", "300"], start_new_session=True)
        self.addCleanup(lambda: (victim.kill(), victim.wait(10)))
        scope = {}
        setup = code.split("grace = float", 1)[0]  # the helper's functions, without its main part
        exec(setup, scope)
        start = scope["started"](victim.pid)
        self.assertIsNotNone(start)
        self.assertFalse(scope["send"](victim.pid, b"1", signal.SIGKILL))  # another start time: not ours
        self.assertFalse(scope["alive"](victim.pid, b"1"))
        time.sleep(0.2)
        self.assertIsNone(victim.poll())
        self.assertTrue(scope["alive"](victim.pid, start))
        self.assertTrue(scope["send"](victim.pid, start, signal.SIGKILL))
        self.assertEqual(victim.wait(10), -signal.SIGKILL)

    def test_a_later_child_with_the_number_of_an_earlier_one_is_ended(self):
        # Process numbers come round again (after 32768 on some systems): a child handed over under the
        # number of one that ended long ago is the agent's too.
        starts = [b"100", b"200"]  # when each child started, as the helper asks at each handing over
        sent = []

        def proc_stat(path, mode):
            self.assertEqual(path, "/proc/4242/stat")
            if sent:
                raise FileNotFoundError(path)
            start = starts.pop(0) if len(starts) > 1 else starts[0]
            return io.BytesIO(b"4242 (sleep) S " + b"0 " * 18 + start + b" 0")

        def killpg(pid, sig):
            if sent:
                raise ProcessLookupError(pid)
            sent.append((pid, sig))

        with mock.patch.object(sys, "argv", ["-c", "0.1"]), mock.patch.object(signal, "signal"), \
                mock.patch.object(sys, "stdin", mock.Mock(buffer=[b"4242\n", b"4242\n"])), \
                mock.patch.object(os, "chdir"), mock.patch.object(os, "killpg", killpg), mock.patch.object(os, "kill"):
            exec(linuxsys._LINUX_REAPER_CODE, {"open": proc_stat})
        self.assertEqual(sent, [(4242, signal.SIGTERM)])

    def test_bind_children_starts_the_helper(self):
        with mock.patch.object(winproc, "linux_reaper_start") as start:
            winproc.bind_children_to_this_process()
        start.assert_called_once_with()
        self.assertIsNone(linuxsys._LINUX_REAPER)  # this test process never started one
        self.assertFalse(linuxsys.linux_reaper_add(os.getpid()))


@unittest.skipUnless(LINUX, "Linux only")
class SleepTests(unittest.TestCase):
    def fake_tool(self, options="--what --who --why --mode --no-ask-password"):
        """A systemd-inhibit that notes how it was called and when it ended, and runs the command. Like
        the real one it lists its options with --help and refuses any other."""
        folder = helpers.temp_dir(self)
        tool = write(folder / "bin" / "systemd-inhibit",
                     f"#!/bin/sh\n[ \"$1\" = --help ] && {{ echo '{options}'; exit 0; }}\necho \"$@\" > '{folder}/called'\n"
                     f"while [ \"${{1#--}}\" != \"$1\" ]; do\n  case ' {options} ' in *\" ${{1%%=*}} \"*) shift;; "
                     f"*) echo refused > '{folder}/ended'; exit 1;; esac\ndone\n"
                     f"\"$@\"\necho ended > '{folder}/ended'\n")
        tool.chmod(0o755)
        return folder

    def test_sleep_is_held_off_for_the_block(self):
        folder = self.fake_tool()
        with mock.patch.dict(os.environ, {"PATH": f"{folder / 'bin'}{os.pathsep}{os.environ['PATH']}"}):
            with winproc.keep_pc_awake():
                self.assertTrue(helpers.wait_until(lambda: (folder / "called").is_file(), timeout=10))
                called = (folder / "called").read_text()
                self.assertIn("--what=sleep:idle", called)
                self.assertTrue(called.strip().endswith("cat"))
                time.sleep(0.2)
                self.assertFalse((folder / "ended").exists())
            self.assertTrue((folder / "ended").is_file())  # ended with the block, before it returned
            with self.assertRaises(KeyError), winproc.keep_pc_awake():
                raise KeyError("x")

    def test_no_question_for_a_password_where_that_can_be_said(self):
        # systemd 255 and older end with "unrecognized option '--no-ask-password'": sleep was not held off.
        for options, said in (("--what --who --why --mode --no-ask-password", True), ("--what --who --why --mode", False)):
            folder = self.fake_tool(options)
            with mock.patch.dict(os.environ, {"PATH": f"{folder / 'bin'}{os.pathsep}{os.environ['PATH']}"}):
                with linuxsys.linux_inhibit_sleep():
                    self.assertTrue(helpers.wait_until(lambda: (folder / "called").is_file(), timeout=10))
                    time.sleep(0.2)
                    self.assertFalse((folder / "ended").exists(), options)
                    self.assertEqual("--no-ask-password" in (folder / "called").read_text(), said)
                self.assertEqual((folder / "ended").read_text(), "ended\n")

    def test_it_ends_when_the_agent_is_killed(self):
        folder = self.fake_tool()
        env = dict(os.environ, PATH=f"{folder / 'bin'}{os.pathsep}{os.environ['PATH']}")
        agent = start_child(self, "with L.linux_inhibit_sleep():\n    print('in', flush=True)\n    time.sleep(300)\n", env=env)
        self.assertEqual(agent.stdout.readline().strip(), "in")
        self.assertTrue(helpers.wait_until(lambda: (folder / "called").is_file(), timeout=10))
        agent.send_signal(signal.SIGKILL)
        agent.wait(10)
        self.assertTrue(helpers.wait_until(lambda: (folder / "ended").is_file(), timeout=10))

    def test_without_systemd_nothing_happens(self):
        empty = helpers.temp_dir(self)
        with mock.patch.dict(os.environ, {"PATH": str(empty)}), \
                mock.patch.object(linuxsys.subprocess, "Popen", side_effect=AssertionError("started something")):
            with linuxsys.linux_inhibit_sleep():
                pass
        # One that cannot be started at all is the same as none.
        with mock.patch.object(linuxsys.subprocess, "Popen", side_effect=OSError(errno.EACCES, "no")):
            with winproc.keep_pc_awake():
                pass


@unittest.skipUnless(LINUX, "Linux only")
class DriveTests(unittest.TestCase):
    def fake_disk(self, where, removable, partition=True):
        """A /sys tree that puts the folder this test runs in on a disk hanging at `where`."""
        sysfs = helpers.temp_dir(self)
        here = helpers.temp_dir(self)
        disk = sysfs / "devices" / where / "block" / "sdx"
        write(disk / "removable", f"{removable}\n")
        folder = disk
        if partition:
            folder = disk / "sdx1"
            write(folder / "partition", "1\n")
        dev = os.stat(here).st_dev
        (sysfs / "dev" / "block").mkdir(parents=True)
        os.symlink(folder, sysfs / "dev" / "block" / f"{os.major(dev)}:{os.minor(dev)}")
        return here, sysfs

    def test_removable_drives(self):
        here, sysfs = self.fake_disk("pci0000:00/0000:00:17.0/ata1/host0", 0)
        self.assertFalse(linuxsys.linux_is_removable(here, sysfs))
        here, sysfs = self.fake_disk("pci0000:00/0000:00:17.0/ata1/host0", 1)  # a card reader's slot
        self.assertTrue(linuxsys.linux_is_removable(here, sysfs))
        self.assertTrue(linuxsys.linux_is_removable(here / "missing" / ".." / ".", sysfs) is False)  # no such path
        # A USB hard disk says it is not removable, yet it can be unplugged.
        here, sysfs = self.fake_disk("pci0000:00/0000:00:14.0/usb2/2-1/2-1:1.0/host4", 0)
        self.assertTrue(linuxsys.linux_is_removable(here, sysfs))
        here, sysfs = self.fake_disk("pci0000:00/0000:00:14.0/usb2/2-1/2-1:1.0/host4", 0, partition=False)
        self.assertTrue(linuxsys.linux_is_removable(here, sysfs))

    def test_an_encrypted_volume_is_followed_to_its_disk(self):
        here, sysfs = self.fake_disk("pci0000:00/0000:00:14.0/usb2/2-1/host4", 0)
        link = next((sysfs / "dev" / "block").iterdir())
        below = Path(os.readlink(link))
        mapper = sysfs / "devices" / "virtual" / "block" / "dm-0"
        (mapper / "slaves").mkdir(parents=True)
        os.symlink(below, mapper / "slaves" / "sdx1")
        write(mapper / "removable", "0\n")
        link.unlink()
        os.symlink(mapper, link)
        self.assertTrue(linuxsys.linux_is_removable(here, sysfs))

    def mounts(self, *lines):
        """A /proc/self/mountinfo with these mounts: (mount point, kind of file system, source)."""
        file = helpers.temp_dir(self) / "mountinfo"
        text = "".join(f"{n} 1 0:{n} / {str(point).replace(' ', chr(92) + '040')} rw,relatime shared:1 - {kind} {source} rw\n"
                       for n, (point, kind, source) in enumerate(lines, 30))
        file.write_text("garbage\n" + text, encoding="utf-8")
        return file

    def test_btrfs_subvolumes_are_one_disk(self):
        # Each subvolume gives its files a device number of its own, which /sys does not list; what they
        # are mounted from is the same partition.
        here = helpers.temp_dir(self)
        for name in ("home dir", "var", "other", "plain"):
            (here / name / "x").mkdir(parents=True)
        mountinfo = self.mounts(("/", "ext4", "/dev/sdx1"), (here / "home dir", "btrfs", "/dev/sdx2"),
                                (here / "var", "btrfs", "/dev/sdx2"), (here / "other", "btrfs", "/dev/sdy1"),
                                (here / "plain", "tmpfs", "tmpfs"))
        empty = helpers.temp_dir(self)  # a /sys that knows no device number at all, as for btrfs
        ids = {name: linuxsys.linux_disk_id(here / name / "x", empty, mountinfo)
               for name in ("home dir", "var", "other", "plain")}
        self.assertEqual(ids["home dir"], ("mounted from", "/dev/sdx2", "btrfs"))
        self.assertEqual(ids["home dir"], ids["var"])
        self.assertNotEqual(ids["home dir"], ids["other"])
        self.assertEqual(ids["plain"], ("device", os.stat(here).st_dev))  # nothing to go by but the number
        # A device number that /sys lists is what counts (an ordinary disk).
        dev = os.stat(here).st_dev
        (empty / "dev" / "block" / f"{os.major(dev)}:{os.minor(dev)}").mkdir(parents=True)
        self.assertEqual(linuxsys.linux_disk_id(here / "var", empty, mountinfo), ("device", dev))
        with self.assertRaises(OSError):
            linuxsys.linux_disk_id(here / "missing", empty, mountinfo)

    def test_network_drives_are_told_from_this_computers_disks(self):
        here = helpers.temp_dir(self)
        kinds = {"ext4": False, "btrfs": False, "vfat": False, "exfat": False, "fuseblk": False, "tmpfs": False,
                 "nfs4": True, "cifs": True, "9p": True, "fuse.sshfs": True, "fuse.rclone": True}
        for n, kind in enumerate(kinds):
            (here / str(n)).mkdir()
        mountinfo = self.mounts(*[(here / str(n), kind, "source") for n, kind in enumerate(kinds)])
        for n, (kind, shared) in enumerate(kinds.items()):
            self.assertIs(linuxsys.linux_shared_drive(here / str(n) / "profile", mountinfo), shared, kind)
        self.assertIsNone(linuxsys.linux_shared_drive(here, helpers.temp_dir(self) / "missing"))
        self.assertIsNone(linuxsys.linux_shared_drive(here, self.mounts()))  # no mount holds the path
        self.assertIn(linuxsys.linux_shared_drive(helpers.TMP), (True, False))  # the real answer

    def test_the_real_system_answers(self):
        self.assertFalse(linuxsys.linux_is_removable(helpers.temp_dir(self), helpers.temp_dir(self)))  # an empty /sys
        for path in (helpers.TMP, helpers.REPO, "/", "/proc", "/no/such/folder"):
            self.assertIn(linuxsys.linux_is_removable(path), (True, False))
        # The drive under a file system with device numbers of its own (btrfs) is found by its mount.
        dev = linuxsys._linux_mount_device("/")
        self.assertTrue(dev is None or isinstance(dev, int))

    def test_where_a_download_came_from(self):
        path = write(helpers.temp_dir(self) / "report.pdf", "x")
        url = "https://example.com/files/résumé.pdf?x=1"
        if linuxsys.linux_origin_xattr(path, url):
            self.assertEqual(os.getxattr(path, "user.xdg.origin.url").decode("utf-8"), url)
        else:
            # This folder's file system holds no such notes: then it must be that, not a failure of ours.
            with self.assertRaises(OSError):
                os.setxattr(path, "user.xdg.origin.url", b"x")
        self.assertFalse(linuxsys.linux_origin_xattr(path.parent / "missing", url))
        with mock.patch.object(linuxsys.os, "setxattr", side_effect=OSError(errno.ENOTSUP, "Operation not supported")):
            self.assertFalse(linuxsys.linux_origin_xattr(path, url))


@unittest.skipUnless(LINUX, "Linux only")
class ClipboardTests(unittest.TestCase):
    def tools(self, *names):
        """Stand-ins for the clipboard programs on PATH (and nothing else): the clipboard is a file."""
        folder = helpers.temp_dir(self)
        board = folder / "clipboard"
        scripts = {
            "wl-copy": f"cat > '{board}'; echo wl-copy >> '{folder}/used'",
            "wl-paste": f"echo \"wl-paste $@\" >> '{folder}/used'; [ -f '{board}' ] || exit 1; cat '{board}'",
            "xclip": f"echo \"xclip $@\" >> '{folder}/used'; case \"$*\" in *-o*) [ -f '{board}' ] || exit 1; "
                     f"cat '{board}';; *) cat > '{board}';; esac",
            "xsel": f"echo \"xsel $@\" >> '{folder}/used'; case \"$*\" in *--output*) cat '{board}';; "
                    f"*) cat > '{board}';; esac",
        }
        for name in names:
            write(folder / "bin" / name, f"#!/bin/sh\n{scripts[name]}\n").chmod(0o755)
        (folder / "bin").mkdir(exist_ok=True)
        for real in ("sh", "cat"):
            os.symlink(shutil.which(real), folder / "bin" / real)
        return folder

    def env(self, folder, **display):
        values = {"PATH": str(folder / "bin"), "WAYLAND_DISPLAY": "", "DISPLAY": ""}
        values.update(display)
        return mock.patch.dict(os.environ, values)

    def used(self, folder):
        return (folder / "used").read_text() if (folder / "used").exists() else ""

    def test_wayland(self):
        folder = self.tools("wl-copy", "wl-paste", "xclip")
        text = "café 日本語\nsecond line"
        with self.env(folder, WAYLAND_DISPLAY="wayland-1", DISPLAY=":0"):
            self.assertIsNone(linuxsys.linux_clipboard_get())  # nothing on it yet
            self.assertTrue(linuxsys.linux_clipboard_set(text))
            self.assertEqual(linuxsys.linux_clipboard_get(), text)
        self.assertNotIn("xclip", self.used(folder))
        self.assertIn("--no-newline", self.used(folder))

    def test_x11_with_xclip_then_xsel(self):
        folder = self.tools("wl-copy", "wl-paste", "xclip", "xsel")
        with self.env(folder, DISPLAY=":0"):  # no Wayland session: its programs are not asked
            self.assertTrue(linuxsys.linux_clipboard_set("one"))
            self.assertEqual(linuxsys.linux_clipboard_get(), "one")
        self.assertIn("xclip -selection clipboard", self.used(folder))
        self.assertNotIn("wl-", self.used(folder))
        self.assertNotIn("xsel", self.used(folder))
        folder = self.tools("xsel")
        with self.env(folder, DISPLAY=":0"):
            self.assertTrue(linuxsys.linux_clipboard_set("two"))
            self.assertEqual(linuxsys.linux_clipboard_get(), "two")
        self.assertIn("xsel --clipboard", self.used(folder))

    def test_the_program_that_keeps_the_text_is_out_of_the_terminals_reach(self):
        # wl-copy and xclip stay behind in the process group they were started in. In the agent's own,
        # Ctrl+C (which stops a task) and closing the terminal would end them and empty the clipboard.
        folder = self.tools("wl-paste")
        write(folder / "bin" / "wl-copy", f"#!/bin/sh\ncat > '{folder}/clipboard'\nread -r line < /proc/$$/stat\n"
                                          f"echo \"$line\" > '{folder}/holder'\n").chmod(0o755)
        with self.env(folder, WAYLAND_DISPLAY="wayland-1"):
            self.assertTrue(linuxsys.linux_clipboard_set("kept"))
            self.assertEqual(linuxsys.linux_clipboard_get(), "kept")
        state, parent, group, session = (folder / "holder").read_text().rsplit(")", 1)[1].split()[:4]
        self.assertNotEqual(int(group), os.getpgrp())
        self.assertNotEqual(int(session), os.getsid(0))
        self.assertEqual(int(parent), os.getpid())

    def test_no_program_or_no_display(self):
        folder = self.tools()
        with self.env(folder, WAYLAND_DISPLAY="wayland-1", DISPLAY=":0"):
            self.assertIsNone(linuxsys.linux_clipboard_get())
            self.assertFalse(linuxsys.linux_clipboard_set("x"))
        folder = self.tools("wl-copy", "wl-paste", "xclip", "xsel")
        with self.env(folder):
            self.assertIsNone(linuxsys.linux_clipboard_get())
            self.assertFalse(linuxsys.linux_clipboard_set("x"))
        self.assertEqual(self.used(folder), "")


@unittest.skipUnless(LINUX, "Linux only")
class KeysTests(unittest.TestCase):
    def setUp(self):
        import pty
        self.master, self.slave = pty.openpty()
        self.addCleanup(os.close, self.master)
        self.addCleanup(self.close_slave)
        self.keys = linuxsys.LinuxKeys(self.slave)

    def close_slave(self):
        if self.slave is not None:
            os.close(self.slave)
            self.slave = None

    def type(self, data):
        os.write(self.master, data if isinstance(data, bytes) else data.encode("utf-8"))

    def read(self, count, timeout=5):
        """The next `count` codes, each only once kbhit() says it is there."""
        out = []
        for _ in range(count):
            self.assertTrue(helpers.wait_until(self.keys.kbhit, timeout=timeout, interval=0.01), f"no key after {out!r}")
            out.append(self.keys.getwch())
        return out

    def test_keys_come_as_msvcrt_gives_them(self):
        with self.keys.raw():
            self.assertFalse(self.keys.kbhit())
            self.type("y")
            self.assertEqual(self.read(1), ["y"])  # no Enter needed
            self.type("ab\x7fc\r")
            self.assertEqual(self.read(5), ["a", "b", "\x08", "c", "\r"])  # Backspace and Enter as on Windows
            self.type("\n")
            self.assertEqual(self.read(1), ["\r"])
            self.type("é日\U0001f600z")  # characters of two, three and four bytes
            self.assertEqual(self.read(4), ["é", "日", "\U0001f600", "z"])
            self.assertFalse(self.keys.kbhit())

    def test_arrow_and_function_keys_are_two_codes_to_ignore(self):
        with self.keys.raw():
            for sequence in ("\x1b[A", "\x1b[1;5C", "\x1bOP", "\x1b[15~", "\x1b[200~", "\x1bx",
                             "\x1b[[A", "\x1b[[B"):  # F1 and F2 on the bare Linux console
                self.type(sequence + "k")
                first, second, after = self.read(3)
                self.assertEqual((first, after), ("\xe0", "k"), sequence)
                self.assertEqual(len(second), 1, sequence)
            self.assertFalse(self.keys.kbhit())

    def test_escape_alone_is_escape(self):
        with self.keys.raw():
            self.type("\x1b")
            started = time.monotonic()
            self.assertEqual(self.read(1), ["\x1b"])
            self.assertLess(time.monotonic() - started, 2)
            self.type("\x1b")
            self.assertEqual(self.read(1), ["\x1b"])
            self.type("[A")  # typed later: not part of the Escape
            self.assertEqual(self.read(2), ["[", "A"])

    def test_the_terminal_gets_its_settings_back(self):
        import termios
        before = termios.tcgetattr(self.slave)
        self.assertTrue(before[3] & termios.ICANON and before[3] & termios.ECHO)
        with self.keys.raw():
            inside = termios.tcgetattr(self.slave)
            self.assertFalse(inside[3] & (termios.ICANON | termios.ECHO))
            self.assertTrue(inside[3] & termios.ISIG)  # Ctrl+C is still the signal
            with self.keys.raw():  # a question inside a block that already reads keys
                pass
            self.assertFalse(termios.tcgetattr(self.slave)[3] & termios.ICANON)
        self.assertEqual(termios.tcgetattr(self.slave), before)
        with self.assertRaises(KeyError), self.keys.raw():
            raise KeyError("x")
        self.assertEqual(termios.tcgetattr(self.slave), before)

    def test_nothing_is_echoed_while_keys_are_read(self):
        with self.keys.raw():
            self.type("secret\r")
            self.read(7)
        import select
        self.assertFalse(select.select([self.master], [], [], 0.2)[0])

    def test_keys_typed_before_the_block_are_kept(self):
        self.type("early\n")
        time.sleep(0.1)
        with self.keys.raw():
            self.assertEqual("".join(self.read(6)), "early\r")
        # ... and what is typed inside it and not read is still there for input() afterwards.
        with self.keys.raw():
            self.type("late\n")
            time.sleep(0.1)
        self.assertTrue(self.keys.kbhit())
        self.assertEqual(os.read(self.slave, 100), b"late\n")

    def test_a_waiting_line_shows_without_the_block(self):
        # The Task> prompt reads lines with input(); kbhit() tells that a pasted next line is waiting.
        self.assertFalse(self.keys.kbhit())
        self.type("half a line")
        time.sleep(0.1)
        self.assertFalse(self.keys.kbhit())  # not a line yet
        self.type("\nnext line\n")
        self.assertTrue(helpers.wait_until(self.keys.kbhit, timeout=5))
        self.assertEqual(os.read(self.slave, 100), b"half a line\n")
        self.assertTrue(self.keys.kbhit())
        self.assertEqual(os.read(self.slave, 100), b"next line\n")
        self.assertFalse(self.keys.kbhit())

    def test_a_terminal_that_is_gone(self):
        with self.keys.raw():
            os.close(self.master)
            self.master = os.open(os.devnull, os.O_RDONLY)  # for the cleanup
            self.assertEqual(self.keys.getwch(), "\x1b")  # the answer to any question is then "cancelled"
            self.assertFalse(self.keys.kbhit())  # and nothing waits: a loop that drops keys ends
        self.assertFalse(self.keys.kbhit())

    def test_no_terminal_at_all(self):
        read_end, write_end = os.pipe()
        self.addCleanup(os.close, read_end)
        keys = linuxsys.LinuxKeys(read_end)
        with keys.raw():  # nothing to set: the block still runs
            self.assertFalse(keys.kbhit())
            os.write(write_end, b"ok")
            self.assertEqual(keys.getwch() + keys.getwch(), "ok")
            os.close(write_end)
            self.assertEqual(keys.getwch(), "\x1b")
        # Standard input by default. (Not the test runner's own: pytest puts an object without a file
        # number there.)
        with open(os.devnull) as stdin, mock.patch.object(sys, "stdin", stdin):
            self.assertEqual(linuxsys.LinuxKeys().fd, stdin.fileno())

    def test_the_agent_reads_an_answer_through_it(self):
        # questions.read_console_line, as the agent uses it, with these keys instead of msvcrt's.
        try:
            from agent_support import AGENT, quiet, reset_stop, scratch_paths
        except Exception as e:  # the rest of the agent is not importable right now
            self.skipTest(f"the agent could not be loaded: {e}")
        reset_stop(self)
        scratch_paths(self)
        self.type("stale\r")  # typed before the question: dropped
        time.sleep(0.1)
        # The user types once the question is there, which is after the agent has dropped the keys
        # that were waiting: the first time kbhit() finds nothing.
        answers = ["\x1b[Ayex\x7fs\r",  # an arrow key, a typo and its correction
                   "\x1b"]
        real_kbhit = self.keys.kbhit
        asked = []

        def kbhit():
            hit = real_kbhit()
            if not hit and asked:
                self.type(answers[asked.pop()])
            return hit

        self.keys.kbhit = kbhit
        with quiet(), self.keys.raw():
            asked.append(0)
            self.assertEqual(AGENT.read_console_line(self.keys, 10), ("yes", "answered"))
            asked.append(1)
            self.assertEqual(AGENT.read_console_line(self.keys, 10), (None, "cancelled"))
            self.assertEqual(AGENT.read_console_line(self.keys, 0.3), (None, "timeout"))


if __name__ == "__main__":
    unittest.main()
