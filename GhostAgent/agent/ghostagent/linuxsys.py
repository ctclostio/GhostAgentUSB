"""Linux: what the agent asks the system for there, in place of the Windows calls in winproc and the
other modules. One agent at a time, child processes that die with the agent, sleep, /proc and /sys
(a process's progress, the CPU's cores, memory, GPUs, drives), file locks, the clipboard, and keys
typed in a terminal. Standard library only, and nothing here runs when the module is imported, so it
loads on Windows too; every name starts with linux_ or Linux."""

import atexit
import contextlib
import errno
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import threading
from pathlib import Path

IS_LINUX = sys.platform.startswith("linux")


def _linux_read(path):
    """The text of a small /proc or /sys file, stripped, or None."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------------------------
# One agent at a time, and child processes that die with the agent
# --------------------------------------------------------------------------------------------

_LINUX_INSTANCE_FD = None


def linux_single_instance_file():
    """The lock file that keeps a second agent from starting: $XDG_RUNTIME_DIR/ghostagent.lock, else
    /tmp/ghostagent-<uid>.lock."""
    runtime = os.environ.get("XDG_RUNTIME_DIR") or ""
    if os.path.isabs(runtime) and os.path.isdir(runtime):
        return os.path.join(runtime, "ghostagent.lock")
    return f"/tmp/ghostagent-{os.getuid()}.lock"


def _linux_same_file(fd, path):
    """True when the open file `fd` is still the one under the name `path`."""
    try:
        return os.path.samestat(os.fstat(fd), os.stat(path, follow_symlinks=False))
    except OSError:
        return False


def linux_single_instance(path=None):
    """True if another copy of the agent holds the lock file (linux_single_instance_file; `path` is
    for tests). Otherwise this process takes the lock and keeps it until it ends, however it ends:
    the kernel drops the lock with the process."""
    global _LINUX_INSTANCE_FD
    if _LINUX_INSTANCE_FD is not None:
        return False  # this process holds it already
    try:
        import fcntl
    except ImportError:
        return False
    if path is None:
        path = linux_single_instance_file()
    for _ in range(3):
        try:
            # /tmp is shared with other users: never follow a link someone left under this name.
            fd = os.open(str(path), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        except OSError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return True
        except OSError:
            os.close(fd)
            return False
        # An agent that was asked to forget this PC deletes the file as it closes. A lock on a file
        # that is no longer under this name would keep nobody out: take the one that is there now.
        if _linux_same_file(fd, str(path)):
            _LINUX_INSTANCE_FD = fd
            return False
        os.close(fd)
    return False


def linux_single_instance_holder(path=None):
    """Who holds the lock file right now: "this" process, "other" (another agent that is running), or
    None (nobody: the file, if there is one, is what an earlier run left)."""
    path = str(path or linux_single_instance_file())
    if _LINUX_INSTANCE_FD is not None and _linux_same_file(_LINUX_INSTANCE_FD, path):
        return "this"
    try:
        import fcntl
        fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
    except (ImportError, OSError):
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # dropped again when the file is closed below
        return None
    except BlockingIOError:
        return "other"
    except OSError:
        return None
    finally:
        os.close(fd)


# The helper process behind linux_reaper_start. It reads process IDs from its standard input, one per
# line, and waits for the input to end, which is when the agent is gone (even killed with SIGKILL: the
# kernel closes the agent's end of the pipe). Then it ends what is still running: SIGTERM to each
# process group, SIGKILL after the grace period. A process ID that now belongs to another process (its
# start time differs) is left alone.
_LINUX_REAPER_CODE = r"""
import os, signal, sys, time

def started(pid):
    try:
        with open("/proc/%d/stat" % pid, "rb") as f:
            return f.read().rsplit(b")", 1)[1].split()[19]
    except Exception:
        return None

def send(pid, start, sig):
    now = started(pid)
    if now is not None and now != start:
        return False
    try:
        os.killpg(pid, sig)
        return True
    except ProcessLookupError:
        pass
    except OSError:
        return False
    if now is None:
        return False
    try:
        os.kill(pid, sig)
        return True
    except OSError:
        return False

def alive(pid, start):
    now = started(pid)
    if now is not None and now != start:
        return False
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return now is not None
    except OSError:
        return True

grace = float(sys.argv[1])
for sig in (signal.SIGINT, signal.SIGHUP):
    signal.signal(sig, signal.SIG_IGN)
os.chdir("/")
pids = {}
for line in sys.stdin.buffer:
    try:
        pid = int(line)
    except ValueError:
        continue
    if pid > 1:
        pids[pid] = started(pid)  # a number handed over again: Linux gave it to a later child
left = [(pid, start) for pid, start in pids.items() if send(pid, start, signal.SIGTERM)]
end = time.monotonic() + grace
while left and time.monotonic() < end:
    time.sleep(0.1)
    left = [(pid, start) for pid, start in left if alive(pid, start)]
for pid, start in left:
    send(pid, start, signal.SIGKILL)
"""

_LINUX_REAPER = None


def linux_reaper_start(grace=10):
    """Start the helper that ends the agent's child processes when the agent is gone, however it went
    (the job object's part on Windows). One per agent; True when it runs. Children are handed to it
    with linux_reaper_add. `grace`: seconds between SIGTERM and SIGKILL."""
    global _LINUX_REAPER
    if _LINUX_REAPER is not None and _LINUX_REAPER.poll() is None:
        return True
    if not IS_LINUX or not sys.executable:
        return False
    try:
        # Its own session: Ctrl+C in the terminal and a closing terminal do not reach it. The agent's
        # end of the pipe is not inherited by anything else the agent starts (Python's default), so
        # the pipe ends exactly when the agent does.
        _LINUX_REAPER = subprocess.Popen(
            [sys.executable, "-I", "-c", _LINUX_REAPER_CODE, str(float(grace))], stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except (OSError, ValueError):
        _LINUX_REAPER = None
        return False
    return True


def linux_reaper_add(pid):
    """Hand a child process (started in its own session, so its ID is its process group's) to the
    helper of linux_reaper_start. False when no helper runs: then nothing is watched."""
    reaper = _LINUX_REAPER
    if reaper is None or reaper.stdin is None or reaper.poll() is not None:
        return False
    try:
        os.write(reaper.stdin.fileno(), b"%d\n" % int(pid))
    except (OSError, ValueError, TypeError):
        return False
    return True


# --------------------------------------------------------------------------------------------
# Sleep
# --------------------------------------------------------------------------------------------

def _linux_inhibit_quietly(tool):
    """["--no-ask-password"] when this systemd-inhibit knows it, else []. Older versions (255, on Ubuntu
    24.04, for one) end with an error over an option they do not know, and they never ask anyway."""
    try:
        run = subprocess.run([tool, "--help"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, timeout=5, start_new_session=True)
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    return ["--no-ask-password"] if b"--no-ask-password" in run.stdout else []


@contextlib.contextmanager
def linux_inhibit_sleep():
    """Keep the PC from going to sleep for the length of the block (systemd-inhibit); nothing where
    systemd is not used. The program it waits on reads a pipe from the agent, so the request also
    ends if the agent is killed in the middle."""
    proc = None
    tool = shutil.which("systemd-inhibit") if IS_LINUX else None
    if tool:
        try:
            proc = subprocess.Popen(
                [tool, "--what=sleep:idle", "--who=GhostAgent", "--why=A task is running", "--mode=block",
                 *_linux_inhibit_quietly(tool), "cat"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True)
        except (OSError, ValueError):
            proc = None
    try:
        yield
    finally:
        if proc is not None:
            try:
                proc.stdin.close()  # cat sees the end of its input and leaves, and systemd-inhibit with it
            except OSError:
                pass
            try:
                proc.wait(2)
            except Exception:
                try:
                    os.killpg(proc.pid, 9)
                    proc.wait(2)
                except Exception:
                    pass


# --------------------------------------------------------------------------------------------
# /proc: how a process is doing, and memory
# --------------------------------------------------------------------------------------------

def linux_proc_read_bytes(pid):
    """Bytes a process has read so far (rchar in /proc/<pid>/io: every read() it made, from the disk or
    from the file cache), or None."""
    text = _linux_read(f"/proc/{pid}/io") if isinstance(pid, int) and pid > 0 else None
    for line in (text or "").splitlines():
        name, _, value = line.partition(":")
        if name.strip() == "rchar":
            try:
                return int(value)
            except ValueError:
                return None
    return None


def linux_proc_cpu_seconds(pid):
    """CPU time a process has used (user + system, from /proc/<pid>/stat), or None."""
    text = _linux_read(f"/proc/{pid}/stat") if isinstance(pid, int) and pid > 0 else None
    if not text or ")" not in text:
        return None
    # The program's name (field 2, in brackets) may hold spaces and brackets: count from after it.
    fields = text.rsplit(")", 1)[1].split()
    try:
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")  # fields 14 and 15: utime, stime
    except (IndexError, ValueError, OSError):
        return None


def linux_memory_status(meminfo="/proc/meminfo"):
    """{'total', 'avail', 'commit_avail'} in bytes, or None: installed RAM, RAM that programs can still
    get without swapping (MemAvailable), and that plus the free swap space."""
    values = {}
    for line in (_linux_read(meminfo) or "").splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            values[name.strip()] = int(parts[0]) * 1024  # the file counts in kB
    if "MemTotal" not in values or "MemAvailable" not in values:
        return None
    avail = values["MemAvailable"]
    return {"total": values["MemTotal"], "avail": avail, "commit_avail": avail + values.get("SwapFree", 0)}


# --------------------------------------------------------------------------------------------
# The CPU's cores
# --------------------------------------------------------------------------------------------

def _linux_cpu_list(text):
    """The CPU numbers in a list such as "0-5,8,10-11"."""
    cpus = set()
    for part in (text or "").replace("\n", ",").split(","):
        first, _, last = part.strip().partition("-")
        if first.isdigit() and (not last or last.isdigit()):
            cpus.update(range(int(first), int(last or first) + 1))
    return cpus


# A CPU counts among the fastest when its top frequency is at least this share of the highest one.
# Cores of one kind differ by a few percent on some CPUs (Intel's and AMD's "preferred" cores), while
# efficiency cores are slower by much more.
_LINUX_SAME_SPEED = 0.9


def linux_performance_cores(sysfs="/sys", usable=None):
    """Physical performance cores (P-cores) on a CPU that mixes core types, or None when all cores are
    alike or Linux cannot say. Intel's hybrid CPUs list their P-cores in /sys/devices/cpu_core/cpus;
    elsewhere the fastest cores are the ones with the highest cpu_capacity, or the highest top frequency.
    usable (CPU numbers): count only the P-cores among these, the CPUs a process may run on under
    taskset or in a container; None when none of them is a P-core (what is left is then all alike)."""
    try:
        base = Path(sysfs) / "devices" / "system" / "cpu"
        every = {int(p.name[3:]) for p in base.glob("cpu[0-9]*") if p.name[3:].isdigit()}
        if not every:
            return None
        fast = _linux_cpu_list(_linux_read(Path(sysfs) / "devices" / "cpu_core" / "cpus")) & every
        if not fast:
            for name, near in (("cpu_capacity", 1.0), ("cpufreq/cpuinfo_max_freq", _LINUX_SAME_SPEED)):
                values = {n: _linux_read(base / f"cpu{n}" / name) for n in every}
                if all(v and v.isdigit() for v in values.values()):
                    top = max(int(v) for v in values.values())
                    fast = {n for n, v in values.items() if int(v) >= top * near}
                    break
        if not fast or fast == every:
            return None
        if usable is not None:
            fast &= set(usable)
        cores = set()
        for n in fast:
            topology = base / f"cpu{n}" / "topology"
            core = _linux_read(topology / "core_id")
            # Two threads of one core share its core_id; a CPU that does not say counts as its own core.
            cores.add((_linux_read(topology / "physical_package_id"), core) if core is not None else ("cpu", n))
        return len(cores) or None
    except Exception:
        return None


def linux_usable_cpu_numbers():
    """The numbers of the logical CPUs this process may run on (fewer than the PC has under taskset or
    in a container), or None when Linux cannot say."""
    try:
        return set(os.sched_getaffinity(0)) or None
    except (AttributeError, OSError):
        return None


def linux_usable_cpus():
    """Logical CPUs this process may run on (fewer than the PC has under taskset or in a container)."""
    return len(linux_usable_cpu_numbers() or ()) or (os.cpu_count() or 1)


def linux_set_affinity(pid, mask):
    """Keep a process on the logical CPUs in `mask` (bit 0 = CPU 0). CPUs the agent itself may not use
    are dropped. Returns the mask applied, or None (none of them usable, or Linux refused)."""
    try:
        mask = int(mask)
        usable = {n for n in os.sched_getaffinity(0) if mask >> n & 1} if mask > 0 else set()
        if not usable:
            return None
        os.sched_setaffinity(int(pid), usable)
    except (AttributeError, OSError, ValueError, TypeError, OverflowError):
        return None
    return sum(1 << n for n in usable)


# --------------------------------------------------------------------------------------------
# Programs Linux refuses to run, and libraries a program lacks
# --------------------------------------------------------------------------------------------

def linux_exec_problem(e, what):
    """A plain sentence when Linux refused to run something (a drive mounted noexec, a file without
    execute permission, SELinux or AppArmor, a program for another kind of computer), else None.
    `what` names it. Never a hint on getting around a rule: that is for whoever manages the PC."""
    code = getattr(e, "errno", None)
    path = getattr(e, "filename", None) or getattr(e, "path", None)
    if code is None:
        # A blocked library inside an import arrives as an ImportError that carries the loader's wording.
        text = str(e).lower()
        if "failed to map segment from shared object" in text or "permission denied" in text:
            code = errno.EACCES
    is_file = False
    try:
        is_file = bool(path) and os.path.isfile(path)
    except (OSError, TypeError, ValueError):
        pass
    if code in (errno.EACCES, errno.EPERM):
        if is_file:
            try:
                if os.statvfs(path).f_flag & os.ST_NOEXEC:
                    return (f"Linux refused to start {what}: the drive it is on is mounted so that programs "
                            "on it cannot run (noexec).")
                if not os.stat(path).st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH):
                    return f"Linux refused to start {what}: the file is not marked as a program (it has no execute permission)."
            except (OSError, AttributeError):
                pass
        return f"Linux refused to start {what} (a security rule on this PC, such as SELinux or AppArmor, may block it)."
    if code == errno.ENOEXEC:
        return f"Linux cannot run {what}: the file is not a program for this kind of PC, or it is damaged."
    if code == errno.ENOENT and is_file:
        # The file is there, yet "not found": what is missing is the loader the program was built for.
        return f"Linux cannot run {what}: it was built for a different kind of Linux system (its program loader is missing)."
    return None


_LINUX_MISSING_LIBRARY = re.compile(r"(\S+?): cannot open shared object file")
_LINUX_MISSING_VERSION = re.compile(r"version [`']([A-Za-z_]+[0-9][0-9.]*)' not found")


def linux_missing_library(text):
    """What a program that would not start lacks, from what it printed: a library ("libgomp.so.1", from
    "error while loading shared libraries: ...") or a version of the system's C or C++ library that
    this PC's is older than ("GLIBC_2.38", from "version `GLIBC_2.38' not found"). None when the text
    names neither."""
    text = str(text or "")
    m = _LINUX_MISSING_VERSION.search(text)
    if m:
        return m.group(1)
    m = _LINUX_MISSING_LIBRARY.search(text)
    if m:
        return m.group(1).rsplit("/", 1)[-1]
    return None


# --------------------------------------------------------------------------------------------
# GPUs
# --------------------------------------------------------------------------------------------

_LINUX_VULKAN_KINDS = {0: "other", 1: "integrated", 2: "discrete", 3: "virtual", 4: "cpu"}
_LINUX_VULKAN_MARK = "ghostagent-vulkan-devices "
_LINUX_VULKAN_CACHE = None

# What the helper process of linux_vulkan_devices runs: this file, loaded by its path.
_LINUX_VULKAN_CODE = (
    "import importlib.util, json, sys\n"
    "spec = importlib.util.spec_from_file_location('linuxsys', sys.argv[1])\n"
    "mod = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(mod)\n"
    "print(sys.argv[2] + json.dumps(mod._linux_vulkan_probe()), flush=True)\n")


def _linux_vulkan_probe():
    """linux_vulkan_devices() inside this process. It loads every Vulkan driver on the PC, and a broken
    driver can crash the process that loads it, so linux_vulkan_devices runs this in a helper."""
    import ctypes

    class AppInfo(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("pApplicationName", ctypes.c_char_p),
                    ("applicationVersion", ctypes.c_uint32), ("pEngineName", ctypes.c_char_p),
                    ("engineVersion", ctypes.c_uint32), ("apiVersion", ctypes.c_uint32)]

    class CreateInfo(ctypes.Structure):
        _fields_ = [("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                    ("pApplicationInfo", ctypes.POINTER(AppInfo)), ("enabledLayerCount", ctypes.c_uint32),
                    ("ppEnabledLayerNames", ctypes.c_void_p), ("enabledExtensionCount", ctypes.c_uint32),
                    ("ppEnabledExtensionNames", ctypes.c_void_p)]

    vk = ctypes.CDLL("libvulkan.so.1")
    vk.vkCreateInstance.argtypes = [ctypes.POINTER(CreateInfo), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    vk.vkCreateInstance.restype = ctypes.c_int
    vk.vkEnumeratePhysicalDevices.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
    vk.vkEnumeratePhysicalDevices.restype = ctypes.c_int
    vk.vkGetPhysicalDeviceProperties.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    vk.vkGetPhysicalDeviceProperties.restype = None
    vk.vkDestroyInstance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    vk.vkDestroyInstance.restype = None

    app = AppInfo(sType=0, pApplicationName=b"GhostAgent", apiVersion=1 << 22)  # Vulkan 1.0
    info = CreateInfo(sType=1, pApplicationInfo=ctypes.pointer(app))
    instance = ctypes.c_void_p()
    if vk.vkCreateInstance(ctypes.byref(info), None, ctypes.byref(instance)) != 0 or not instance.value:
        return []
    devices = []
    try:
        count = ctypes.c_uint32(0)
        if vk.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None) not in (0, 5) or not count.value:
            return []
        handles = (ctypes.c_void_p * count.value)()
        if vk.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), handles) not in (0, 5):  # 5 = more exist
            return []
        for handle in handles[:count.value]:
            # VkPhysicalDeviceProperties: five 32-bit numbers, then the name in 256 bytes, then limits
            # nobody here reads (the whole structure is 824 bytes).
            props = ctypes.create_string_buffer(4096)
            vk.vkGetPhysicalDeviceProperties(handle, props)
            _api, _driver, vendor, device, kind = struct.unpack_from("<5I", props.raw, 0)
            name = props.raw[20:276].split(b"\0", 1)[0].decode("utf-8", "replace")
            devices.append({"name": name, "vendor": f"{vendor:#06x}", "device": f"{device:#06x}",
                            "kind": _LINUX_VULKAN_KINDS.get(kind, "other")})
    finally:
        vk.vkDestroyInstance(instance, None)
    return devices


def linux_vulkan_devices(refresh=False):
    """The GPUs Vulkan offers: [{'name', 'vendor', 'device', 'kind'}], vendor and device as in
    linux_pci_gpus ("0x10de"), kind one of "discrete", "integrated", "virtual", "cpu" (a software
    renderer such as llvmpipe) or "other". [] when Vulkan is not installed or the question failed.
    Asked once per run, in a helper process (see _linux_vulkan_probe)."""
    global _LINUX_VULKAN_CACHE
    if _LINUX_VULKAN_CACHE is not None and not refresh:
        return [dict(d) for d in _LINUX_VULKAN_CACHE]
    found = []
    if IS_LINUX and sys.executable:
        try:
            # -B: no __pycache__ folder on the drive.
            run = subprocess.run([sys.executable, "-I", "-B", "-c", _LINUX_VULKAN_CODE, str(Path(__file__).resolve()),
                                  _LINUX_VULKAN_MARK], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, timeout=20, start_new_session=True)
            for line in run.stdout.decode("utf-8", "replace").splitlines():
                if line.startswith(_LINUX_VULKAN_MARK):  # a Vulkan layer may print lines of its own
                    data = json.loads(line[len(_LINUX_VULKAN_MARK):])
                    found = [d for d in data if isinstance(d, dict) and "name" in d and "kind" in d]
        except Exception:
            found = []
    _LINUX_VULKAN_CACHE = found
    return [dict(d) for d in found]


def linux_pci_gpus(sysfs="/sys"):
    """The graphics adapters on the PCI bus: [{'slot', 'vendor', 'device', 'class', 'driver'}], for
    example {'slot': '0000:01:00.0', 'vendor': '0x10de', 'device': '0x2db8', 'class': '0x030000',
    'driver': 'nvidia'} (driver '' when none is bound). It needs no driver to work, so it also tells
    that a card is there when its driver is not."""
    gpus = []
    try:
        for dev in sorted((Path(sysfs) / "bus" / "pci" / "devices").iterdir()):
            kind = (_linux_read(dev / "class") or "").lower()
            if not kind.startswith("0x03"):  # display controllers: VGA, 3D, other
                continue
            driver = ""
            try:
                driver = os.path.basename(os.readlink(dev / "driver"))
            except OSError:
                pass
            gpus.append({"slot": dev.name, "vendor": (_linux_read(dev / "vendor") or "").lower(),
                         "device": (_linux_read(dev / "device") or "").lower(), "class": kind, "driver": driver})
    except OSError:
        pass
    return gpus


_LINUX_LIBRARY_FOLDERS = ("/usr/lib", "/usr/lib64", "/lib", "/lib64", "/usr/lib/x86_64-linux-gnu",
                          "/usr/lib/aarch64-linux-gnu", "/usr/lib/nvidia", "/usr/lib64/nvidia",
                          "/usr/local/lib", "/usr/local/lib64")


def linux_nvidia_mismatch(sysfs="/sys", lib_dirs=None):
    """(module, userspace), for example ("620.73.04", "620.85.02"), when the NVIDIA kernel module that
    is loaded is another version than the NVIDIA libraries installed (libnvidia-ml.so.<version>), else
    None. That is how a PC stands after a driver update and before its next restart: nothing can use
    the card until then."""
    module = _linux_read(Path(sysfs) / "module" / "nvidia" / "version")
    if not module:
        return None
    versions = []
    for folder in (lib_dirs if lib_dirs is not None else _LINUX_LIBRARY_FOLDERS):
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        for name in sorted(names):
            # libnvidia-ml.so and libnvidia-ml.so.1 are links to the file that carries the version.
            m = re.fullmatch(r"libnvidia-ml\.so\.(\d+\.\d+(?:\.\d+)*)", name)
            if m and m.group(1) not in versions:
                versions.append(m.group(1))
    if not versions or module in versions:
        return None
    return module, versions[0]


# --------------------------------------------------------------------------------------------
# Drives and files
# --------------------------------------------------------------------------------------------

def _linux_mount(path, mountinfo="/proc/self/mountinfo"):
    """(source, kind of file system) of the mount `path` is on, from /proc/self/mountinfo, or None.
    For btrfs the source is the same partition for every subvolume of it."""
    try:
        path = os.path.realpath(path)
        best, found = "", None
        with open(mountinfo, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                left, _, right = line.partition(" - ")
                fields, after = left.split(), right.split()
                if len(fields) < 5 or len(after) < 2:
                    continue
                # Spaces and the like in a mount point are written as \040.
                mount = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[4])
                if (path == mount or path.startswith(mount.rstrip("/") + "/")) and len(mount) >= len(best):
                    best, found = mount, (after[1], after[0])
        return found
    except (OSError, ValueError):
        return None


def _linux_mount_device(path):
    """The device number behind the mount `path` is on, from /proc/self/mountinfo, or None. For file
    systems whose files carry a device number of their own (btrfs) that /sys does not know."""
    try:
        source = (_linux_mount(path) or ("", ""))[0]
        if not source or not source.startswith("/"):
            return None
        st = os.stat(source)
        return st.st_rdev if stat.S_ISBLK(st.st_mode) else None
    except (OSError, ValueError):
        return None


def linux_disk_id(path, sysfs="/sys", mountinfo="/proc/self/mountinfo"):
    """What tells one disk (strictly: one file system) from another for `path`, which must exist: two
    paths with the same value are on the same one. It is the device number of the files there,
    except where every part of one file system has a number of its own that /sys does not list
    (btrfs gives each subvolume one, so /home and /var would look like two drives): then it is the
    device the file system is mounted from. Raises OSError when `path` cannot be read."""
    dev = os.stat(path).st_dev
    if os.path.exists(os.path.join(sysfs, "dev", "block", f"{os.major(dev)}:{os.minor(dev)}")):
        return ("device", dev)
    mount = _linux_mount(path, mountinfo)
    if mount and mount[0].startswith("/"):
        return ("mounted from", mount[0], mount[1])
    return ("device", dev)


# File systems that several computers can have open at once.
_LINUX_SHARED_FILE_SYSTEMS = frozenset((
    "nfs", "nfs4", "cifs", "smb3", "smbfs", "9p", "virtiofs", "ceph", "glusterfs", "lustre", "afs", "coda",
    "ncpfs", "beegfs", "gfs2", "ocfs2", "davfs", "orangefs"))


def linux_shared_drive(path, mountinfo="/proc/self/mountinfo"):
    """True when `path` is on a file system that another computer can have open at the same time (a
    network share; anything mounted through a helper program counts, since it may be one), False
    when it is on a disk of this computer, None when Linux cannot say."""
    mount = _linux_mount(path, mountinfo)
    if mount is None:
        return None
    return mount[1] in _LINUX_SHARED_FILE_SYSTEMS or mount[1].startswith("fuse.")


def _linux_disk_folder(path, sysfs="/sys"):
    """The /sys folder of the disk (not the partition) that holds `path`, or None."""
    try:
        dev = os.stat(path).st_dev
        folder = Path(sysfs) / "dev" / "block" / f"{os.major(dev)}:{os.minor(dev)}"
        if not folder.exists():
            dev = _linux_mount_device(path)
            if dev is None:
                return None
            folder = Path(sysfs) / "dev" / "block" / f"{os.major(dev)}:{os.minor(dev)}"
        folder = Path(os.path.realpath(folder))
        for _ in range(8):  # an encrypted or LVM volume sits on another device: follow it down
            below = sorted((folder / "slaves").iterdir()) if (folder / "slaves").is_dir() else []
            if not below:
                break
            folder = Path(os.path.realpath(below[0]))
        if (folder / "partition").exists():
            folder = folder.parent
        return folder if folder.is_dir() else None
    except (OSError, ValueError):
        return None


def linux_is_removable(path, sysfs="/sys"):
    """True when `path` is on a drive that can be unplugged: the disk says it is removable, or it hangs
    on USB (a USB hard disk says it is fixed). False when Linux cannot say."""
    folder = _linux_disk_folder(path, sysfs)
    if folder is None:
        return False
    return _linux_read(folder / "removable") == "1" or "/usb" in str(folder)


def linux_lock_file(f):
    """Lock an open file (or file descriptor) for this process without waiting. True when it is locked
    now, False when someone else holds the lock, another open of the same file in this process
    included. It is flock, not lockf: lockf does not conflict inside one process, and it drops the
    lock as soon as any handle to the file is closed. The lock ends with linux_unlock_file, when the
    file is closed, or with the process."""
    try:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (ImportError, OSError, ValueError):
        return False
    return True


def linux_unlock_file(f):
    try:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_UN)
    except (ImportError, OSError, ValueError):
        pass


def linux_origin_xattr(path, url):
    """Note on a downloaded file where it came from (the user.xdg.origin.url attribute that file
    managers and browsers use). False when the drive cannot hold such notes (FAT, exFAT) or the
    address is too long for one."""
    try:
        os.setxattr(str(path), "user.xdg.origin.url", str(url).encode("utf-8", "replace"))
    except (AttributeError, OSError, ValueError):
        return False
    return True


# --------------------------------------------------------------------------------------------
# The clipboard
# --------------------------------------------------------------------------------------------

def _linux_clipboard_tools():
    """The clipboard programs to try, in order: [(name, read arguments, write arguments)]. Linux has
    no clipboard call of its own: Wayland and X11 each need a small program that may not be installed."""
    tools = []
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-paste") and shutil.which("wl-copy"):
        tools.append(("wl", ["wl-paste", "--no-newline"], ["wl-copy"]))
    if os.environ.get("DISPLAY"):
        if shutil.which("xclip"):
            tools.append(("xclip", ["xclip", "-selection", "clipboard", "-o"], ["xclip", "-selection", "clipboard", "-i"]))
        if shutil.which("xsel"):
            tools.append(("xsel", ["xsel", "--clipboard", "--output"], ["xsel", "--clipboard", "--input"]))
    return tools


def linux_clipboard_get():
    """The text on the clipboard, or None (no text on it, it could not be read, or none of wl-paste,
    xclip and xsel is installed)."""
    for _name, read, _write in _linux_clipboard_tools():
        try:
            run = subprocess.run(read, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 timeout=5)
        except (OSError, subprocess.SubprocessError):
            continue
        if run.returncode == 0:
            return run.stdout.decode("utf-8", "replace")
        return None  # the program works and says there is no text
    return None


def linux_clipboard_set(text):
    """Put text on the clipboard (any language). True when it worked; False also when none of wl-copy,
    xclip and xsel is installed."""
    for _name, _read, write in _linux_clipboard_tools():
        try:
            # These programs stay behind to hand the text out, so they must not hold a pipe of ours.
            # And they stay in whatever process group they were started in (wl-copy and xclip only
            # fork): in the agent's own, the next Ctrl+C in the terminal, which stops a task, would
            # end them too and empty the clipboard, and so would closing the terminal. Hence a
            # session of their own.
            run = subprocess.run(write, input=str(text).encode("utf-8", "replace"), stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, timeout=5, start_new_session=True)
        except (OSError, subprocess.SubprocessError):
            continue
        if run.returncode == 0:
            return True
    return False


# --------------------------------------------------------------------------------------------
# Keys typed in a terminal
# --------------------------------------------------------------------------------------------

class LinuxKeys:
    """The terminal's keys, with the two calls the agent uses of Windows' msvcrt: kbhit() and getwch().

    getwch() gives the codes msvcrt gives: Enter is "\\r", Backspace is "\\x08", Escape alone is
    "\\x1b", and an arrow or function key (an escape sequence here) is "\\xe0" followed by one more
    code, both to be ignored. A terminal hands keys over only line by line unless it is told otherwise,
    so reading single keys belongs inside `with keys.raw():`. Outside it kbhit() still tells that a
    whole line is waiting, which is all the Task> prompt needs to see a paste of several lines."""

    ESCAPE_WAIT = 0.05  # seconds: the rest of an arrow key's sequence follows its Escape faster than this

    def __init__(self, fd=None):
        self.fd = sys.stdin.fileno() if fd is None else fd
        self._pending = []  # codes for the next getwch() calls
        self._closed = False  # the terminal is gone: nothing more will come
        self._depth = 0
        self._saved = None
        self._at_exit = False

    def _waiting(self, timeout=0):
        import select
        try:
            return bool(select.select([self.fd], [], [], timeout)[0])
        except (OSError, ValueError):
            return False

    def _byte(self):
        try:
            data = os.read(self.fd, 1)
        except InterruptedError:
            return b""
        except OSError:
            data = b""
            self._closed = True
        if not data:
            self._closed = True
        return data

    def kbhit(self):
        """True when getwch() would return at once."""
        return bool(self._pending) or (not self._closed and self._waiting())

    def getwch(self):
        """The next key, waiting for one if need be. Escape once the terminal is gone."""
        if self._pending:
            return self._pending.pop(0)
        data = self._byte()
        if not data:
            return "\x1b"
        if data == b"\x1b":
            return self._escape()
        if data[0] >= 0xC0:  # the first byte of a character in several bytes (UTF-8)
            more = 3 if data[0] >= 0xF0 else 2 if data[0] >= 0xE0 else 1
            while more and self._waiting(self.ESCAPE_WAIT):
                data += self._byte()
                more -= 1
        ch = data.decode("utf-8", "replace")[:1] or "�"
        return {"\n": "\r", "\x7f": "\x08"}.get(ch, ch)

    def _escape(self):
        """After an Escape byte: Escape itself when nothing follows, else the whole sequence of an
        arrow or function key (or Alt with a key), given as msvcrt's two codes."""
        if not self._waiting(self.ESCAPE_WAIT):
            return "\x1b"
        last = self._byte()
        if last == b"[":  # CSI: parameters, then one byte from @ to ~ ends it
            for n in range(64):
                if not self._waiting(self.ESCAPE_WAIT):
                    break
                last = self._byte()
                if n == 0 and last == b"[":
                    continue  # F1 to F5 on the bare Linux console: ESC [ [ and a letter from A to E
                if not last or 0x40 <= last[0] <= 0x7E:
                    break
        elif last == b"O" and self._waiting(self.ESCAPE_WAIT):  # SS3: one more byte (F1 to F4, keypad)
            last = self._byte()
        self._pending.append(last.decode("latin-1") or "\x00")
        return "\xe0"

    def _restore(self):
        saved, self._saved = self._saved, None
        if saved is not None:
            try:
                import termios
                termios.tcsetattr(self.fd, termios.TCSADRAIN, saved)
            except Exception:
                pass

    @contextlib.contextmanager
    def raw(self):
        """Key-by-key reading for the length of the block: no waiting for Enter and no echo (the agent
        prints what is typed itself). Ctrl+C stays a signal. The terminal gets its settings back when
        the block ends, however it ends, and at the latest when the agent does. Keys already typed
        are kept. Without a terminal this changes nothing."""
        self._depth += 1
        if self._depth == 1:
            self._closed = False
            try:
                import termios
                saved = termios.tcgetattr(self.fd)
                new = termios.tcgetattr(self.fd)
                new[3] &= ~(termios.ICANON | termios.ECHO)  # ISIG stays: Ctrl+C is still the signal
                new[6][termios.VMIN], new[6][termios.VTIME] = 1, 0
                termios.tcsetattr(self.fd, termios.TCSADRAIN, new)
                self._saved = saved
                if not self._at_exit:
                    self._at_exit = True
                    atexit.register(self._restore)
            except Exception:
                self._saved = None  # not a terminal
        try:
            yield self
        finally:
            self._depth -= 1
            if self._depth == 0:
                self._restore()


# --------------------------------------------------------------------------------------------
# What the terminal tools run on: the shell, and the name of the system (the model is told both)
# --------------------------------------------------------------------------------------------

LINUX_SHELLS = ("/bin/bash", "/usr/bin/bash")
LINUX_OS_RELEASE_FILES = ("/etc/os-release", "/usr/lib/os-release")
_LINUX_NAME_UNSAFE_RE = re.compile(r"[^A-Za-z0-9 ._+/()-]+")


def linux_shell(shells=None):
    """The shell that runs the terminal tools' commands: bash (the first of `shells` that can be run,
    else one on the PATH), else /bin/sh. Never the user's own $SHELL: its language could differ from
    what the model writes and from what the rules can read."""
    for path in LINUX_SHELLS if shells is None else shells:
        if os.access(path, os.X_OK):
            return path
    return shutil.which("bash") or "/bin/sh"


def linux_distribution(paths=None):
    """The distribution's name and version as os-release gives them (PRETTY_NAME, else NAME, with
    VERSION_ID or VERSION when the name does not hold it), or "" when no such file can be read.
    Only letters, digits, spaces and . _ + / ( ) - are kept, and at most 60 characters: the text goes
    into the model's prompt. Nothing about the user or the PC's name is read."""
    for path in LINUX_OS_RELEASE_FILES if paths is None else paths:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read(65536)
        except OSError:
            continue
        found = {}
        for line in text.splitlines():
            key, eq, value = line.strip().partition("=")
            if not eq or key not in ("PRETTY_NAME", "NAME", "VERSION_ID", "VERSION"):
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            value = re.sub(r"\\(.)", r"\1", value)  # os-release escapes " $ ` and \ with a backslash
            found[key] = " ".join(_LINUX_NAME_UNSAFE_RE.sub(" ", value).split())
        name = found.get("PRETTY_NAME") or found.get("NAME") or ""
        version = found.get("VERSION_ID") or found.get("VERSION") or ""
        if name and version and version not in name:
            name += " " + version
        return name[:60].strip()
    return ""


# --------------------------------------------------------------------------------------------
# An NVIDIA GPU stuck in a low-power state. Seen after suspend and resume: the card stays at 180 MHz
# of 3090 MHz under full load and the model writes 7 tokens a second instead of 37. The driver's
# "software power cap" bit is set then, but it is set on an idle card too, so it is not used. What
# counts is the clock while the card is busy, so nvidia-smi is asked while the model is working,
# and only after a step that was slow.
# --------------------------------------------------------------------------------------------

LINUX_GPU_SLOW_TOKENS_PER_SECOND = 12.0   # a step that wrote slower than this is worth a look at the GPU
LINUX_GPU_SLOW_MIN_TOKENS = 16            # ... when it wrote at least this much (a few tokens give no speed)
LINUX_GPU_BUSY_PERCENT = 50               # the GPU counts as busy from this utilisation on
LINUX_GPU_LOW_CLOCK_SHARE = 0.25          # ... and as held down when its clock is below this share of its highest
LINUX_GPU_LOOK_AFTER_SECONDS = 2.0        # how far into a request the GPU is looked at
LINUX_GPU_LOOKS = 3                       # looks at a busy GPU that find nothing wrong before the watch gives up
LINUX_GPU_QUERY = "clocks.current.graphics,clocks.max.graphics,utilization.gpu"


def linux_nvidia_clocks(text):
    """[(graphics clock in MHz, its highest in MHz, utilisation in percent)] from the output of
    nvidia-smi --query-gpu=LINUX_GPU_QUERY --format=csv,noheader,nounits: one entry per GPU whose
    three values are numbers. A GPU that reports [N/A] for any of them is left out."""
    found = []
    for line in str(text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            clock, highest, busy = (float(re.sub(r"\s*(MHz|%)$", "", p)) for p in parts)
        except ValueError:
            continue
        if clock >= 0 and highest > 0 and 0 <= busy <= 100:
            found.append((clock, highest, busy))
    return found


def linux_nvidia_held_down(clocks):
    """The (clock, highest, utilisation) of a GPU that is busy and yet runs far below its highest
    clock, or None."""
    for clock, highest, busy in clocks:
        if busy >= LINUX_GPU_BUSY_PERCENT and clock < highest * LINUX_GPU_LOW_CLOCK_SHARE:
            return clock, highest, busy
    return None


def linux_nvidia_query():
    """What nvidia-smi says about the GPUs' clocks right now, as text, or "" (no nvidia-smi, an
    error, no answer within 10 seconds). Only reads what the driver reports."""
    exe = shutil.which("nvidia-smi") if IS_LINUX else None
    if not exe:
        return ""
    try:
        out = subprocess.run([exe, "--query-gpu=" + LINUX_GPU_QUERY, "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
                             stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""
    return out.stdout or "" if out.returncode == 0 else ""


class LinuxGpuWatch:
    """Notices an NVIDIA GPU that is stuck in a low-power state, once per run and never as an error.
    The agent tells it how fast each step wrote (step_done); after a slow one it looks at the GPU
    during the next request (request_begins, request_ends), when the card is busy, and step_done then
    returns the warning. Off Linux, without nvidia-smi and with values that are not numbers it never
    says anything.

    query: returns nvidia-smi's text (tests put their own in); delay: seconds into a request."""

    def __init__(self, query=None, delay=None):
        self._query = query or linux_nvidia_query
        self._delay = LINUX_GPU_LOOK_AFTER_SECONDS if delay is None else delay
        self.active = IS_LINUX and (query is not None or shutil.which("nvidia-smi") is not None)
        self.slow = None        # the speed of the slow step that made the watch look
        self.looks = 0          # looks that found a busy GPU at a normal clock
        self.found = None       # (clock, highest, utilisation) of a GPU that is held down
        self.warned = False
        self._cancel = self._looking = self._thread = None

    def _look(self, cancel, looking):
        if cancel.wait(self._delay):
            return  # the request ended first: an idle GPU says nothing
        looking.set()
        try:
            clocks = linux_nvidia_clocks(self._query())
        except Exception:
            clocks = []
        if cancel.is_set():
            return
        held = linux_nvidia_held_down(clocks)
        if held:
            self.found = held
        elif any(busy >= LINUX_GPU_BUSY_PERCENT for _, _, busy in clocks):
            self.looks += 1

    def request_begins(self):
        """The model starts on a request: after a slow step, look at the GPU a little later."""
        if not self.active or self.warned or self.slow is None or self.found or self.looks >= LINUX_GPU_LOOKS:
            return
        self._cancel, self._looking = threading.Event(), threading.Event()
        self._thread = threading.Thread(target=self._look, args=(self._cancel, self._looking), daemon=True)
        self._thread.start()

    def request_ends(self):
        """The request is over: a look that has not begun is dropped (the GPU is idle again), one that
        is under way is waited for (nvidia-smi answers within a fraction of a second)."""
        thread, cancel, looking = self._thread, self._cancel, self._looking
        self._thread = self._cancel = self._looking = None
        if thread is None:
            return
        if looking.is_set():
            thread.join(12)
        cancel.set()

    def step_done(self, tokens_per_second, tokens):
        """Called with the speed of a step that just ended. Returns the warning to show, once, or None."""
        if not self.active or self.warned:
            return None
        try:
            speed, count = float(tokens_per_second or 0), int(tokens or 0)
        except (TypeError, ValueError):
            return None
        if self.found and self.slow is not None:
            self.warned = True
            clock, highest, _ = self.found
            return (f"The NVIDIA GPU seems to be stuck in a low-power state: it runs at {clock:.0f} MHz of {highest:.0f} "
                    f"MHz while it is busy, and the model wrote only {self.slow:.0f} tokens per second. This often "
                    "happens after the PC was asleep; restarting the PC usually fixes it.")
        if self.slow is None and 0 < speed < LINUX_GPU_SLOW_TOKENS_PER_SECOND and count >= LINUX_GPU_SLOW_MIN_TOKENS:
            self.slow = speed
        return None
