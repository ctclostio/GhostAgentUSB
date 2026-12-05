"""Choosing the llama.cpp build and the GPU on Linux: what a build's --list-devices prints, which
devices count as integrated (Vulkan's kind, software renderers), a build that lacks a library or
needs a newer system, what is said about an NVIDIA card CUDA cannot use, and the caches kept in logs.

No llama.cpp program runs here: llama-server is a small shell script that prints what a real one
would, and the PC's GPUs come from stubs."""

import json
import os
import subprocess
import sys
import unittest
import unittest.mock as mock

from agent_support import AGENT, patch_agent, quiet, scratch_paths, settings

LINUX = sys.platform.startswith("linux")
NVIDIA = "NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU"
INTEL = "Intel(R) Graphics (ARL)"
LLVMPIPE = "llvmpipe (LLVM 21.1.6, 256 bits)"
VULKAN_DEVICES = [{"name": INTEL, "vendor": "0x8086", "device": "0x7d67", "kind": "integrated"},
                  {"name": NVIDIA, "vendor": "0x10de", "device": "0x2db8", "kind": "discrete"},
                  {"name": LLVMPIPE, "vendor": "0x10005", "device": "0x0000", "kind": "cpu"}]
VULKAN_LIST = f"""Available devices:
  Vulkan0: {NVIDIA} (8151 MiB, 7900 MiB free)
  Vulkan1: {INTEL} (31805 MiB, 31805 MiB free)
  Vulkan2: {LLVMPIPE} (63610 MiB, 63610 MiB free)
"""
CUDA_LIST = f"Available devices:\n  CUDA0: {NVIDIA} (8151 MiB, 7900 MiB free)\n"
NO_GLIBC = ("./llama-server: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.38' not found "
            "(required by ./libllama-server-impl.so)")
NO_LIBRARY = ("./llama-server: error while loading shared libraries: libgomp.so.1: cannot open shared "
              "object file: No such file or directory")
PCI_NVIDIA = {"slot": "0000:01:00.0", "vendor": "0x10de", "device": "0x2db8", "class": "0x030000", "driver": "nvidia"}
PCI_INTEL = {"slot": "0000:00:02.0", "vendor": "0x8086", "device": "0x7d67", "class": "0x030000", "driver": "i915"}
HELP = """----- common params -----

-h,    --help, --usage                  print usage and exit
-m,    --model FNAME                    model path to load
--port PORT                             port to listen
--no-webui                              disable the Web UI
"""


def fake_server(folder, stdout="", stderr="", code=0, executable=True):
    """A llama-server that prints the given text and ends with `code`, whatever it is asked. Each run
    adds its arguments and its working folder to runs.txt beside it."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "out.txt").write_text(stdout, encoding="utf-8")
    (folder / "err.txt").write_text(stderr, encoding="utf-8")
    exe = folder / "llama-server"
    exe.write_text('#!/bin/sh\necho "$* in $(pwd)" >> "$0.runs.txt"\ncat out.txt\ncat err.txt >&2\n'
                   f"exit {code}\n", encoding="utf-8")
    exe.chmod(0o755 if executable else 0o644)
    return exe


def runs(exe):
    try:
        return exe.with_name(exe.name + ".runs.txt").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []


class LinuxCase(unittest.TestCase):
    """Scratch logs, an empty bin folder, and this PC's GPUs replaced by stubs."""

    def setUp(self):
        self.folder = scratch_paths(self)
        self.bin = self.folder / "linux" / "bin"
        self.vulkan = [dict(d) for d in VULKAN_DEVICES]
        self.pci = [dict(PCI_INTEL), dict(PCI_NVIDIA)]
        self.mismatch = None
        for name, value in (("BIN", self.bin), ("linux_vulkan_devices", lambda refresh=False: [dict(d) for d in self.vulkan]),
                            ("linux_pci_gpus", lambda sysfs="/sys": [dict(g) for g in self.pci]),
                            ("linux_nvidia_mismatch", lambda sysfs="/sys", lib_dirs=None: self.mismatch),
                            ("nvidia_smi_gpus", lambda: [])):
            patcher = patch_agent(name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        AGENT._BUILD_LACKS.clear()
        self.addCleanup(AGENT._BUILD_LACKS.clear)

    def devices(self, exe):
        with quiet() as out:
            found = AGENT.list_devices(exe)
        return found, out.getvalue()

    def pick(self, after=None, **over):
        with quiet() as out:
            backend, exe, device = AGENT.pick_backend(settings(**over), after=after)
        return backend, exe, device, out.getvalue()


@unittest.skipUnless(LINUX, "Linux only")
class ListDevicesTests(LinuxCase):
    def test_devices_are_read_and_only_the_discrete_card_is_usable(self):
        exe = fake_server(self.bin / "vulkan", VULKAN_LIST)
        found, out = self.devices(exe)
        self.assertEqual([(d["id"], d["name"], d["total"], d["free"], d["integrated"]) for d in found],
                         [("Vulkan0", NVIDIA, 8151, 7900, False), ("Vulkan1", INTEL, 31805, 31805, True),
                          ("Vulkan2", LLVMPIPE, 63610, 63610, True)])
        self.assertEqual(out, "")
        # Started as a plain child (no Windows-only arguments), in the build's own folder.
        self.assertEqual(runs(exe), [f"--list-devices in {exe.parent}"])

    def test_the_kind_vulkan_reports_decides_not_the_memory(self):
        dev = {"id": "Vulkan0", "name": NVIDIA, "total": 8151, "free": 8151}  # nothing on it yet: all free
        self.assertFalse(AGENT.is_integrated(dev))
        self.assertTrue(AGENT.is_integrated(dict(dev, name=INTEL, free=1000)))
        self.vulkan.append({"name": "Virtio-GPU Venus (NVIDIA RTX 4090)", "vendor": "0x1af4", "device": "0x1050",
                            "kind": "virtual"})
        self.assertTrue(AGENT.is_integrated(dict(dev, name="Virtio-GPU Venus (NVIDIA RTX 4090)", free=1000)))
        self.assertFalse(AGENT.is_integrated(dict(dev, id="CUDA0", name=INTEL)))  # CUDA lists NVIDIA cards only

    def test_a_software_renderer_is_never_a_gpu(self):
        dev = {"id": "Vulkan0", "name": LLVMPIPE, "total": 63610, "free": 1000}
        self.assertTrue(AGENT.is_integrated(dev))
        self.vulkan = []  # Vulkan could not be asked: the name alone is enough
        self.assertTrue(AGENT.is_integrated(dev))
        self.assertTrue(AGENT.is_integrated(dict(dev, name="lavapipe (LLVM 17.0.6, 256 bits)")))
        self.assertTrue(AGENT.is_integrated(dict(dev, name="SwiftShader Device (Subzero)")))

    def test_a_device_vulkan_does_not_list_falls_back_to_its_memory(self):
        self.vulkan = []
        dev = {"id": "Vulkan0", "name": "Some GPU", "total": 8000, "free": 8000}
        self.assertTrue(AGENT.is_integrated(dev))
        self.assertFalse(AGENT.is_integrated(dict(dev, free=7000)))
        # The adapters a caller hands over are still used as on Windows.
        adapters = [{"name": INTEL, "vendor": 0x8086, "dedicated_mib": 128}]
        self.vulkan = [dict(VULKAN_DEVICES[0], kind="discrete")]
        self.assertTrue(AGENT.is_integrated(dict(dev, name=INTEL, free=1000), adapters))

    def test_a_build_for_a_newer_system_is_named_and_sees_no_gpu(self):
        exe = fake_server(self.bin / "cuda13", stderr=NO_GLIBC, code=1)
        found, out = self.devices(exe)
        self.assertEqual(found, [])
        self.assertIn("  the cuda13 build cannot run on this PC: it needs a newer Linux system than this one "
                      "(GLIBC_2.38)", out)
        self.assertEqual(len(out.splitlines()), 1)
        self.assertEqual(dict(AGENT._BUILD_LACKS), {"cuda13": "GLIBC_2.38"})

    def test_a_missing_library_is_named_and_sees_no_gpu(self):
        exe = fake_server(self.bin / "cpu", stderr=NO_LIBRARY, code=127)
        found, out = self.devices(exe)
        self.assertEqual(found, [])
        self.assertIn("the cpu build cannot run on this PC: the library libgomp.so.1 is not installed", out)
        cuda = fake_server(self.bin / "cuda12", stderr=NO_LIBRARY.replace("libgomp.so.1", "libcuda.so.1"), code=127)
        self.assertIn("the NVIDIA driver's library libcuda.so.1 is not installed", self.devices(cuda)[1])
        # Once the build runs again, nothing is remembered about it.
        fake_server(self.bin / "cuda12", CUDA_LIST)
        found, out = self.devices(cuda)
        self.assertEqual(([d["id"] for d in found], out), (["CUDA0"], ""))
        self.assertEqual(dict(AGENT._BUILD_LACKS), {"cpu": "libgomp.so.1"})

    def test_a_complaint_beside_a_device_list_does_not_hide_the_devices(self):
        exe = fake_server(self.bin / "vulkan", VULKAN_LIST,
                          stderr="load_backend: libggml-rpc.so: cannot open shared object file: No such file")
        found, out = self.devices(exe)
        self.assertEqual(([d["id"] for d in found], out), (["Vulkan0", "Vulkan1", "Vulkan2"], ""))
        self.assertEqual(dict(AGENT._BUILD_LACKS), {})

    def test_a_build_without_gpu_says_nothing(self):
        exe = fake_server(self.bin / "cuda13", "Available devices:\n")
        self.assertEqual(self.devices(exe), ([], ""))

    def test_a_program_linux_refuses_to_run_stops_with_a_plain_message(self):
        exe = fake_server(self.bin / "cuda13", CUDA_LIST, executable=False)
        with self.assertRaises(SystemExit) as cm:
            AGENT.list_devices(exe)
        self.assertIn("no execute permission", str(cm.exception))
        self.assertIn("llama-server,", str(cm.exception))
        self.assertNotIn(".exe", str(cm.exception))
        with self.assertRaises(SystemExit) as cm:
            AGENT.server_flags(exe)
        self.assertIn("no execute permission", str(cm.exception))
        # A program that is simply not there is no refusal.
        self.assertEqual(AGENT.list_devices(self.bin / "missing" / "llama-server"), [])


@unittest.skipUnless(LINUX, "Linux only")
class NvidiaTests(LinuxCase):
    def test_the_pci_bus_tells_that_an_nvidia_card_is_there(self):
        self.assertTrue(AGENT.nvidia_gpu_present())
        self.pci = [dict(PCI_NVIDIA, driver="")]  # no driver at all: the card is still there
        self.assertTrue(AGENT.nvidia_gpu_present())
        self.pci = [dict(PCI_INTEL)]
        self.assertFalse(AGENT.nvidia_gpu_present())
        self.pci = []
        self.assertFalse(AGENT.nvidia_gpu_present())


@unittest.skipUnless(LINUX, "Linux only")
class NvidiaSmiTests(unittest.TestCase):
    def test_nvidia_smi_is_asked_as_a_plain_child(self):
        tool = scratch_paths(self) / "tools" / "nvidia-smi"
        tool.parent.mkdir()
        tool.write_text(f'#!/bin/sh\necho "{NVIDIA}, 12.0, 620.85.02"\n', encoding="utf-8")
        tool.chmod(0o755)
        seen = {}
        real_run = subprocess.run

        def run(*args, **kwargs):
            seen.update(kwargs)
            return real_run(*args, **kwargs)
        with patch_agent("_NVIDIA_SMI_CACHE", None), mock.patch.dict(os.environ, {"PATH": str(tool.parent) + ":/usr/bin:/bin"}), \
                mock.patch.object(AGENT.subprocess, "run", run):
            gpus = AGENT.nvidia_smi_gpus()
        self.assertEqual(gpus, [{"name": NVIDIA, "compute_cap": 12.0, "driver": "620.85.02", "driver_major": 620}])
        self.assertNotIn("creationflags", seen)
        self.assertIsNone(AGENT.cuda13_unsuitable(gpus))


@unittest.skipUnless(LINUX, "Linux only")
class PickBackendTests(LinuxCase):
    def install(self, **builds):
        """install(cuda13=CUDA_LIST, cpu=""): a build per name, printing that device list."""
        for name, text in builds.items():
            if isinstance(text, tuple):
                fake_server(self.bin / name, stderr=text[0], code=text[1])
            else:
                fake_server(self.bin / name, text)

    def test_the_first_build_that_sees_the_card(self):
        self.install(cuda13=CUDA_LIST, cuda12=CUDA_LIST, vulkan=VULKAN_LIST, cpu="")
        backend, exe, device, out = self.pick()
        self.assertEqual((backend, exe, device["id"]), ("cuda13", self.bin / "cuda13" / "llama-server", "CUDA0"))
        self.assertEqual(AGENT.installed_backends(), list(AGENT.BACKENDS))
        self.assertEqual(runs(self.bin / "cuda12" / "llama-server"), [])
        self.assertEqual(self.pick(after="cuda13")[0], "cuda12")
        backend, exe, device, out = self.pick(after="cuda12")
        self.assertEqual((backend, device["name"]), ("vulkan", NVIDIA))  # not the Intel one with more memory
        backend, exe, device, out = self.pick(after="vulkan")
        self.assertEqual((backend, exe, device), ("cpu", self.bin / "cpu" / "llama-server", None))

    def test_an_older_system_falls_through_to_vulkan_with_one_line_per_build(self):
        self.install(cuda13=(NO_GLIBC, 1), cuda12=(NO_GLIBC, 1), vulkan=VULKAN_LIST, cpu="")
        backend, exe, device, out = self.pick()
        self.assertEqual((backend, device["id"], device["name"]), ("vulkan", "Vulkan0", NVIDIA))
        self.assertEqual(out.count("needs a newer Linux system than this one (GLIBC_2.38)"), 2)
        self.assertIn("the cuda12 build cannot run on this PC", out)
        self.assertNotIn("NVIDIA driver", out)

    def test_builds_that_cannot_start_are_not_blamed_on_the_driver(self):
        self.install(cuda13=(NO_GLIBC, 1), cuda12=(NO_GLIBC, 1), cpu="")
        backend, exe, device, out = self.pick()
        self.assertEqual((backend, device), ("cpu", None))
        self.assertNotIn("NVIDIA", out)
        # One build that starts and sees nothing: then the driver is the likely reason.
        self.install(cuda12="Available devices:\n")
        backend, exe, device, out = self.pick()
        self.assertEqual((backend, device), ("cpu", None))
        self.assertIn("Update the NVIDIA driver", out)

    def test_only_integrated_and_software_devices_means_the_cpu(self):
        self.pci = [dict(PCI_INTEL)]
        self.install(vulkan=VULKAN_LIST.replace(f"  Vulkan0: {NVIDIA} (8151 MiB, 7900 MiB free)\n", ""), cpu="")
        backend, exe, device, out = self.pick()
        self.assertEqual((backend, device), ("cpu", None))
        self.assertNotIn("NVIDIA", out)
        backend, exe, device, out = self.pick(backend="vulkan")
        self.assertEqual((backend, device), ("vulkan", None))
        self.assertIn("found no usable GPU", out)

    def test_a_driver_updated_without_a_restart_is_said_so(self):
        self.install(cuda13="Available devices:\n", cuda12="", vulkan="Available devices:\n", cpu="")
        self.mismatch = ("620.73.04", "620.85.02")
        backend, exe, device, out = self.pick()
        self.assertEqual((backend, device), ("cpu", None))
        self.assertIn("This PC has an NVIDIA graphics card, but llama.cpp's CUDA builds cannot use it: the NVIDIA "
                      "driver was updated (module 620.73.04, libraries 620.85.02) and this PC has not been restarted "
                      "since. Restart it.", " ".join(out.split()))
        self.assertNotIn("Update the NVIDIA driver", out)
        self.assertEqual(out.count("NVIDIA graphics card"), 1)

    def test_an_nvidia_card_without_nvidias_driver(self):
        self.install(cuda13="", cuda12="", cpu="")
        self.pci = [dict(PCI_INTEL), dict(PCI_NVIDIA, driver="nouveau")]
        out = " ".join(self.pick()[3].split())
        self.assertIn("NVIDIA's own driver is not in use on this PC (the card runs on the nouveau driver). "
                      "CUDA needs NVIDIA's driver.", out)
        self.pci = [dict(PCI_NVIDIA, driver="")]
        out = " ".join(self.pick()[3].split())
        self.assertIn("NVIDIA's own driver is not in use on this PC. CUDA needs NVIDIA's driver.", out)

    def test_an_old_driver_names_the_versions_of_the_linux_builds(self):
        self.install(cuda13="", cuda12="", cpu="")
        out = " ".join(self.pick()[3].split())
        self.assertIn("Update the NVIDIA driver: the cuda13 build needs version 580 or newer, the cuda12 build "
                      "needs version 570 or newer.", out)
        (self.bin / "cuda12" / "llama-server").unlink()  # only the builds on this drive are named
        out = " ".join(self.pick()[3].split())
        self.assertIn("Update the NVIDIA driver: the cuda13 build needs version 580 or newer.", out)
        self.pci = [dict(PCI_INTEL)]
        self.assertNotIn("NVIDIA", self.pick()[3])
        # A forced build is the user's choice: no advice.
        self.pci = [dict(PCI_NVIDIA)]
        self.assertNotIn("Update", self.pick(backend="cuda13")[3])

    def test_known_bad_builds_are_kept_apart_from_the_windows_ones(self):
        self.install(cuda13=CUDA_LIST, cuda12=CUDA_LIST, cpu="")
        self.assertEqual(AGENT.backend_cache_file().name, "backend-cache-linux.json")
        windows = self.folder / "logs" / "backend-cache.json"
        windows.parent.mkdir(parents=True, exist_ok=True)
        windows.write_text(json.dumps({"bad": {NVIDIA: ["cuda13", "cuda12"]}}), encoding="utf-8")
        self.assertEqual(self.pick()[0], "cuda13")  # what failed on Windows is not held against Linux
        AGENT.remember_bad_backend(AGENT.gpu_key({"name": NVIDIA}), "cuda13")
        doc = json.loads((self.folder / "logs" / "backend-cache-linux.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["bad"], {NVIDIA: ["cuda13"]})
        self.assertEqual(json.loads(windows.read_text(encoding="utf-8"))["bad"], {NVIDIA: ["cuda13", "cuda12"]})
        backend, exe, device, out = self.pick()
        self.assertEqual(backend, "cuda12")
        self.assertIn("(delete logs/backend-cache-linux.json to try it again)", out)

    def test_no_build_names_the_linux_build_script(self):
        (self.bin / "cpu").mkdir(parents=True)
        (self.bin / "cpu" / "llama-server.exe").write_bytes(b"MZ")  # a Windows build is no build here
        with self.assertRaises(SystemExit) as cm:
            self.pick()
        self.assertIn(f"No llama.cpp build was found in {self.bin} (no llama-server). Run build-ghostagent.sh again.",
                      str(cm.exception))

    def test_cpu_only_without_a_cpu_build(self):
        self.install(vulkan=VULKAN_LIST)
        backend, exe, device, out = self.pick(backend="cpu")
        self.assertEqual((backend, exe, device), ("vulkan", self.bin / "vulkan" / "llama-server", None))
        self.assertEqual(runs(exe), [])


@unittest.skipUnless(LINUX, "Linux only")
class LinuxFlagTests(LinuxCase):
    def build(self):
        exe = fake_server(self.bin / "cpu", HELP)
        (exe.parent / "libllama-server-impl.so").write_bytes(b"\x7fELF impl")
        (exe.parent / "libllama-common.so.0").write_bytes(b"\x7fELF common")
        (exe.parent / "libggml-base.so.0").write_bytes(b"\x7fELF ggml")
        return exe

    def test_the_fingerprint_covers_the_libraries_that_hold_the_code(self):
        exe = self.build()
        names = [part.split(":")[0] for part in AGENT.build_fingerprint(exe).split("|")]
        self.assertEqual(names, ["llama-server", "libllama-server-impl.so", "libllama-common.so.0"])
        before = AGENT.build_fingerprint(exe)
        (exe.parent / "libllama-common.so.0").write_bytes(b"\x7fELF another common")
        self.assertNotEqual(AGENT.build_fingerprint(exe), before)
        # Whatever version the library's name carries, and none at all.
        (exe.parent / "libllama-common.so.0").rename(exe.parent / "libllama-common.so")
        self.assertIn("libllama-common.so:", AGENT.build_fingerprint(exe))
        self.assertEqual(AGENT.build_fingerprint(self.bin / "missing" / "llama-server"), "")

    def test_help_runs_once_per_build_and_is_kept_under_a_linux_name(self):
        exe = self.build()
        flags = AGENT.server_flags(exe)
        self.assertEqual(flags, {"-h", "--help", "--usage", "-m", "--model", "--port", "--no-webui"})
        self.assertEqual(runs(exe), [f"--help in {exe.parent}"])
        cache_file = self.folder / "logs" / "server-flags-cache.json"
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
        self.assertEqual(list(cache), ["linux-cpu"])
        self.assertEqual(cache["linux-cpu"]["fingerprint"], AGENT.build_fingerprint(exe))
        self.assertEqual(AGENT.server_flags(exe), flags)
        self.assertEqual(len(runs(exe)), 1)
        (exe.parent / "libllama-server-impl.so").write_bytes(b"\x7fELF a newer impl")
        self.assertEqual(AGENT.server_flags(exe), flags)
        self.assertEqual(len(runs(exe)), 2)

    def test_the_windows_build_of_the_same_name_keeps_its_own_entry(self):
        exe = self.build()
        cache_file = self.folder / "logs" / "server-flags-cache.json"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        windows = {"fingerprint": AGENT.build_fingerprint(exe), "flags": ["-m", "--port", "--windows-only"]}
        cache_file.write_text(json.dumps({"cpu": windows}), encoding="utf-8")
        self.assertNotIn("--windows-only", AGENT.server_flags(exe))
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
        self.assertEqual(cache["cpu"], windows)
        self.assertEqual(sorted(cache), ["cpu", "linux-cpu"])


class EveryOsTests(unittest.TestCase):
    def test_the_builds_are_looked_for_under_this_systems_program_name(self):
        folder = scratch_paths(self)
        for name, exe in (("cuda13", "llama-server.exe"), ("vulkan", "llama-server"), ("cpu", AGENT.LLAMA_SERVER_EXE)):
            (folder / "bin" / name).mkdir(parents=True)
            (folder / "bin" / name / exe).write_bytes(b"x")
        with patch_agent("BIN", folder / "bin"):
            found = AGENT.installed_backends()
        self.assertEqual(found, ["cuda13", "cpu"] if os.name == "nt" else ["vulkan", "cpu"])

    def test_the_reason_a_build_lacks_something(self):
        self.assertIn("newer Linux system", AGENT.missing_library_reason("GLIBCXX_3.4.32"))
        self.assertIn("newer Linux system", AGENT.missing_library_reason("CXXABI_1.3.13"))
        self.assertIn("NVIDIA driver's library libnvidia-ml.so.1", AGENT.missing_library_reason("libnvidia-ml.so.1"))
        self.assertEqual(AGENT.missing_library_reason("libvulkan.so.1"), "the library libvulkan.so.1 is not installed")

    @unittest.skipIf(LINUX, "the other systems")
    def test_linux_wording_stays_on_linux(self):
        with quiet() as out:
            self.assertFalse(AGENT.linux_nvidia_warning(["cuda13"]))
        self.assertEqual(out.getvalue(), "")
        self.assertNotIn("linux", AGENT.backend_cache_file().name if os.name == "nt" else "")


if __name__ == "__main__":
    unittest.main()
