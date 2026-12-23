"""Fills GhostAgent/ with everything the agent needs on Linux: the Holo4 model, llama.cpp, portable
Python with Playwright, and a portable Chromium. Run it through build-ghostagent.sh (or through
update-ghostagent.sh to bring an existing copy up to date). It is the Linux counterpart of
tools\\Build-GhostAgent.ps1 and does the same things in the same order.

Every part comes from its official source at a pinned version and is checked against a pinned
SHA-256 sum before it is used:
  - the llama.cpp release archives (see --llama-tag), tools/pins-linux.conf
  - python-build-standalone and pip, tools/pins-linux.conf
  - the Playwright and greenlet wheels (tools/requirements-linux.lock, installed with --require-hashes)
  - the Chrome for Testing archive that the pinned Playwright expects, tools/pins-linux.conf
  - the model files (tools/profiles.json, each pinned to a Hugging Face revision)

The Linux programs go to GhostAgent/linux (bin, python, browsers), next to the Windows ones, so one
stick can hold both; the model, the settings and the agent itself are shared. Nothing in
GhostAgent/linux is a symbolic link, so the stick can be exFAT or NTFS.

It is safe to run again. Each installed part carries a stamp file (.component) that names the
pinned archives it came from: a part whose stamp matches is skipped, any other part is replaced
as a whole. Downloads resume where they stopped. A model file is hashed once; later runs only
compare its size and modification time with models/.verified.

Options (the same ones as the Windows build, in GNU form):
  --profile NAME       which model to set up: fast (the default in tools/profiles.json), fast-q8,
                       accurate (non-commercial license) or all
  --llama-tag TAG      the llama.cpp release to install: b12977 (the v1.1.1 nightly; the default on
                       Linux), b12359 (v1.0.0) or b11669 (the Windows build's default). Run the
                       build again with another tag to switch; only the llama.cpp folders are
                       replaced.
  --model-from DIR     a folder that already holds the model files. A file there is hard-linked
                       when it is on the same drive (instant), otherwise copied, then checked.
  --move-model         with --model-from on the same drive: move the files instead of linking them
  --skip-model         set up everything except the model
  --skip-chromium      do not install the portable Chromium (the "bundled" browser mode then does
                       not work; Chrome and Edge modes still do)
  --no-staging         download the model straight to the target drive instead of first to this
                       PC's disk
  --keep-downloads     keep the downloaded archives in ~/.cache/GhostAgent-build
  --proxy URL          a proxy for every download, for example http://proxy.example.com:8080.
                       Without it, the proxy in HTTPS_PROXY / HTTP_PROXY is used.
  --arch x64           which parts to list with --dry-run. Only x64 is supported on Linux so far.
  --dry-run            print what would be downloaded (URL, size, SHA-256, destination) and change
                       nothing
  --offer-cleanup      offer to delete model files in GhostAgent/models that no profile uses
  --update             fetch the newest GhostAgent files (git pull in a git clone, otherwise the
                       latest archive from GitHub) and copy them over this folder, keeping
                       settings.json, the browser profiles, downloads and logs. It does not build;
                       update-ghostagent.sh runs the build afterwards.
  --update-from SRC    with --update: take the new files from this archive, folder or https:// URL

Only Python's standard library is used. Importing this file runs nothing (tests do that).
"""

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path, PurePosixPath

REPO = "ctclostio/GhostAgentUSB"
# The default on Linux only (the Windows build stays on b11669): measured here on 2026-12-07 with
# Holo4, 12 of 12 benchmark tasks on both, and 3.1 s instead of 3.9 s of prompt time per step.
DEFAULT_LLAMA_TAG = "b12977"
# The four folders under linux/bin, in the order the agent tries them (BACKENDS in the agent).
LLAMA_BACKENDS = ("cuda13", "cuda12", "vulkan", "cpu")
# Rough size of each unpacked backend (MB), for the free-space check.
LLAMA_INSTALL_MB = {"cuda13": 950, "cuda12": 1300, "vulkan": 120, "cpu": 80}
# What build-ghostagent.sh takes to mean "start me again with a Python from the cache": the build
# was started with the stick's own Python and has to replace that very Python.
EXIT_NEEDS_OTHER_PYTHON = 75

# Parts of python-build-standalone that GhostAgent never uses, left off the stick: headers, man
# pages and terminal descriptions, Tcl/Tk and IDLE, the bundled pip (the build runs the pinned pip
# from its wheel), and a second copy of the interpreter as a library (bin/python3.14 holds its own).
# Paths are relative to the Python folder and may use * and ?.
PYTHON_PRUNE = ("include", "share", "lib/pkgconfig", "lib/itcl*", "lib/tcl*", "lib/tk*", "lib/thread*",
                "lib/libtcl*", "lib/libpython3*", "lib/python3.*/idlelib", "lib/python3.*/tkinter",
                "lib/python3.*/turtledemo", "lib/python3.*/ensurepip", "lib/python3.*/test",
                "lib/python3.*/lib-dynload/_tkinter*", "lib/python3.*/site-packages/*",
                "bin/idle*", "bin/pip*", "bin/pydoc*", "bin/python*-config")

# Set by set_root(): the folder that holds build-ghostagent.sh, and what hangs off it.
ROOT = GHOST = LINUX = TOOLS = CACHE = PINS_FILE = LOCK = None
# Set by main(): the command-line options.
OPTIONS = None
CURL = "curl"
CURL_PROXY_ARGS = []
# curl is only allowed to talk https, redirects included. (A test that serves files itself widens it.)
DOWNLOAD_PROTOCOLS = "=https"
RETRY_WAIT = 5
COLOR = False
_AWAKE_HELPER = None
_MODEL_FROM_DIR = None


class BuildError(Exception):
    """Something the user has to know about; its text is printed as it is and the build stops."""


def cache_dir():
    """Where downloads go while the build runs: ~/.cache/GhostAgent-build (or under XDG_CACHE_HOME).
    build-ghostagent.sh uses the same rule for the Python it fetches to run this script."""
    base = os.environ.get("XDG_CACHE_HOME", "")
    if not os.path.isabs(base):  # the XDG rule: a relative value is ignored
        base = os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "GhostAgent-build"


def pc_data_dir():
    """~/.local/share/GhostAgent (or under XDG_DATA_HOME): what the agent keeps on this PC rather
    than on the stick. The same folder as pc_data_dir() in the agent."""
    base = os.environ.get("XDG_DATA_HOME", "")
    if not os.path.isabs(base):
        base = os.path.join(os.path.expanduser("~"), ".local", "share")
    return Path(base) / "GhostAgent"


def set_root(root):
    """Point the build at a GhostAgent folder tree (the one this file is in, or a test's copy)."""
    global ROOT, GHOST, LINUX, TOOLS, CACHE, PINS_FILE, LOCK
    ROOT = Path(root)
    GHOST = ROOT / "GhostAgent"
    LINUX = GHOST / "linux"
    TOOLS = ROOT / "tools"
    CACHE = cache_dir()
    PINS_FILE = TOOLS / "pins-linux.conf"
    LOCK = TOOLS / "requirements-linux.lock"


set_root(Path(__file__).resolve().parent.parent)


# --- helpers ----------------------------------------------------------------------------------

def _say(text, code):
    print(f"\x1b[{code}m{text}\x1b[0m" if COLOR and code else text, flush=True)


def step(msg):
    print()
    _say(f"== {msg}", "36")


def note(msg):
    _say(f"   {msg}", "90")


def warn(msg):
    _say(f"   {msg}", "33")


def format_size(n):
    """Sizes in decimal GB/MB, the unit drives are sold in."""
    b = float(n)
    if b >= 1e9:
        return f"{b / 1e9:,.1f} GB"
    if b >= 1e6:
        return f"{b / 1e6:,.0f} MB"
    kb = int(b / 1e3)
    if kb < 1 and b > 0:
        kb = 1
    return f"{kb:,} KB"


def shown(path):
    """A path under GhostAgent as messages name it: linux/bin/cuda13."""
    try:
        return Path(path).relative_to(GHOST).as_posix()
    except ValueError:
        return str(path)


def read_pins(path=None):
    """tools/pins-linux.conf as a list of download items:
    {kind, key, name, size, sha256, urls}, in the file's order."""
    pins = []
    for n, line in enumerate(Path(path or PINS_FILE).read_text(encoding="ascii").splitlines(), 1):
        f = line.split()
        if not f or f[0].startswith("#"):
            continue
        if len(f) < 5 or not f[3].isdigit() or not re.fullmatch(r"[0-9a-fA-F]{64}", f[4]):
            raise BuildError(f"{path or PINS_FILE}, line {n}: expected 'kind key name size sha256 url...'.")
        pins.append({"kind": f[0], "key": f[1], "name": f[2], "size": int(f[3]), "sha256": f[4].lower(), "urls": f[5:]})
    return pins


def find_pins(pins, kind, key_pattern):
    """The pins of one kind whose key matches (fnmatch), in the file's order."""
    return [p for p in pins if p["kind"] == kind and fnmatch.fnmatchcase(p["key"], key_pattern)]


def llama_tags(pins):
    tags = []
    for p in pins:
        if p["kind"] == "llama" and p["key"].split("/")[0] not in tags:
            tags.append(p["key"].split("/")[0])
    return tags


def ghost_version():
    try:
        v = (ROOT / "VERSION").read_text(encoding="utf-8-sig").splitlines()[0].strip()
    except (OSError, IndexError):
        v = ""
    return v or "unknown"


def run_captured(args, env=None, timeout=300):
    """Runs a program and returns (exit code, output lines of stdout and stderr, why it could not
    be started or None). A program a signal killed has a negative exit code."""
    try:
        r = subprocess.run([str(a) for a in args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return -1, [], f"it did not finish within {timeout} seconds"
    except OSError as e:
        return -1, [], exec_problem(e, args[0])
    return r.returncode, r.stdout.decode("utf-8", "replace").splitlines(), None


def exec_problem(e, exe):
    """Plain words for why Linux did not start a program."""
    import errno
    if e.errno in (errno.EACCES, errno.EPERM):
        if mounted_noexec(exe):
            return "the drive is mounted with the noexec option, so no program on it may run"
        if not os.access(exe, os.X_OK):
            return "the file is not marked as a program (its drive may not keep that mark)"
        return "this system's security policy (SELinux or AppArmor) did not allow it"
    if e.errno == errno.ENOEXEC:
        return "it is built for another kind of processor, or damaged"
    if e.errno == errno.ENOENT:
        return "the file, or the system's program loader for it, is missing"
    return e.strerror or str(e)


def mounted_noexec(path):
    """True when the drive that holds path (or its nearest existing folder) forbids running programs."""
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return bool(os.statvfs(p).f_flag & os.ST_NOEXEC)
    except (OSError, AttributeError):
        return False


def remove_dir(path):
    """Deletes a folder (or a file or link of that name). A symbolic link is removed itself, never
    followed into its target."""
    p = Path(path)
    if not os.path.lexists(p):
        return
    if p.is_symlink() or not p.is_dir():
        p.unlink()
    else:
        def writable(func, target, _exc):
            # A read-only folder in an unpacked archive: make it writable and try once more.
            os.chmod(os.path.dirname(target), 0o700)
            os.chmod(target, 0o700)
            func(target)
        try:
            shutil.rmtree(p, onexc=writable)
        except OSError:
            pass
    if os.path.lexists(p):
        raise BuildError(f"Could not delete {p}. Close GhostAgent (and anything else using files in it), then run the build again.")


def sha256_file(path, label=None):
    """SHA-256 of a file, in 16 MB chunks, with progress for a big one."""
    size = os.path.getsize(path)
    label = label or os.path.basename(path)
    show = size >= 256 * 1024 * 1024 and sys.stdout.isatty()
    h = hashlib.sha256()
    done = 0
    t0 = time.monotonic()
    if size >= 256 * 1024 * 1024 and not show:
        note(f"checking {label} ({format_size(size)})")
    with open(path, "rb") as f:
        while True:
            buf = f.read(16 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
            done += len(buf)
            if show:
                sec = time.monotonic() - t0
                rate = done / 1e6 / sec if sec > 0 else 0
                print(f"\r   checking {label}: {int(100 * done / size):3d}%  ({rate:,.0f} MB/s) ", end="", flush=True)
    if show:
        print()
    return h.hexdigest()


def _unescape_mount(text):
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), text)


def volume_info(path, mountinfo="/proc/self/mountinfo"):
    """The drive that holds path: where it is mounted, its file system, free bytes and an id to
    compare drives. Works for a path that does not exist yet (its nearest existing folder counts).
    Returns None when that cannot be told."""
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        full = os.path.realpath(p)
        st = os.stat(full)
        vfs = os.statvfs(full)
    except OSError:
        return None
    root, fs, source = "", "", ""
    try:
        with open(mountinfo, encoding="utf-8", errors="replace") as f:
            for line in f:
                left, _, right = line.partition(" - ")
                fields = left.split()
                if len(fields) < 5 or not right:
                    continue
                point = _unescape_mount(fields[4])
                inside = full == point or full.startswith(point.rstrip("/") + "/")
                # The longest mount point wins; of two mounts on one point, the later one is on top.
                if inside and len(point) >= len(root):
                    root, fs = point, right.split()[0]
                    source = (right.split() + [""])[1]
    except OSError:
        pass
    return {"root": root or full, "fs": fs, "free": vfs.f_bavail * vfs.f_frsize, "id": st.st_dev, "source": source}


def same_volume(a, b):
    """True when a file can be hard-linked from one path to the other."""
    va, vb = volume_info(a), volume_info(b)
    return bool(va and vb and va["id"] == vb["id"])


def same_disk(a, b, mountinfo="/proc/self/mountinfo"):
    """True when two paths are on the same disk. That is more than same_volume: every subvolume of a
    btrfs file system gives its files a device number of its own (/home and /var on Fedora or
    openSUSE), so they are two volumes for a hard link, but one disk when the question is whether
    a copy on "this PC's disk" would be a second copy on the very disk the target is on."""
    va, vb = volume_info(a, mountinfo), volume_info(b, mountinfo)
    if not (va and vb):
        return False
    if va["id"] == vb["id"]:
        return True
    return bool(va["source"].startswith("/") and va["source"] == vb["source"] and va["fs"] == vb["fs"])


def assert_large_file_support(volume, largest_file, what):
    """FAT and FAT32 cannot hold a file of 4 GB or more, and every model file is far larger. This
    runs before anything is downloaded, so the build does not fail at 4 GB (and again on every rerun)."""
    if not volume or not volume.get("fs"):
        return
    fs = volume["fs"].lower()
    if fs not in ("vfat", "msdos", "fat"):
        return
    raise BuildError(f"{volume['root']} is formatted FAT ({fs}), which cannot hold files larger than 4 GB. {what} is "
                     f"{format_size(largest_file)}. Back up the stick, reformat it as exFAT (or NTFS, or ext4), and run "
                     "again. Formatting erases everything on it. (--skip-model sets up everything except the model on this drive.)")


def proxy_env():
    """The name of the environment variable that sets a proxy, or None. Linux tools read the
    lower-case names too."""
    for n in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        if os.environ.get(n):
            return n
    return None


def initialize_proxy():
    """Proxy for every download (the build and the update): --proxy, else the environment (curl and
    pip read it themselves). Linux has no one proxy setting to look up beyond that. Sets curl's
    arguments; returns the proxy given to pip, or None."""
    global CURL_PROXY_ARGS
    CURL_PROXY_ARGS = []
    proxy = OPTIONS.proxy if OPTIONS else None
    if proxy:
        note(f"using the proxy {proxy}")
        CURL_PROXY_ARGS = ["--proxy", proxy]
        # For pip and for Playwright's own downloader (the Chromium fallback).
        os.environ["HTTPS_PROXY"] = proxy
        os.environ["HTTP_PROXY"] = proxy
    elif proxy_env():
        note(f"using the proxy from the {proxy_env()} environment variable")
    return proxy or None


def _size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _unlink(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def resumable_download(urls, part, size, label):
    """Downloads urls (mirrors, tried in order) to part, resuming whatever is already in part. curl's
    own --retry is not used: it does not cover a dropped connection, and after a stall it throws away
    everything that try had fetched. This loop restarts curl itself up to 30 times with a growing
    pause instead; each try resumes (-C -) from the bytes on disk. A connection slower than 100 KB/s
    for a minute is dropped and resumed."""
    max_tries = 30
    wait = RETRY_WAIT
    mirror = 0
    for attempt in range(1, max_tries + 1):
        have = _size(part)
        if size > 0 and have > size:
            _unlink(part)
            have = 0
        if size > 0 and have == size:
            return
        url = urls[mirror]
        if have > 0:
            note(f"resuming {label} at {format_size(have)} (try {attempt} of {max_tries})")
        elif attempt > 1:
            note(f"downloading {label} again (try {attempt} of {max_tries})")
        args = [CURL, "-q", "-L", "--fail", "--proto", DOWNLOAD_PROTOCOLS, "--proto-redir", DOWNLOAD_PROTOCOLS, "-C", "-",
                "--speed-limit", "102400", "--speed-time", "60", "--connect-timeout", "30",
                "-w", "%{http_code}", "-o", str(part)] + CURL_PROXY_ARGS + [url]
        if not sys.stderr.isatty():
            args[2:2] = ["-sS"]  # no progress meter into a log file or a pipe; errors still show
        try:
            r = subprocess.run(args, stdout=subprocess.PIPE)
        except OSError as e:
            raise BuildError(f"Could not run curl ({e.strerror or e}). Install curl, then run the build again.")
        rc = r.returncode
        # A curl that was stopped prints nothing at all, so the output can be empty.
        http = (r.stdout.decode("ascii", "replace").split() or [""])[-1]
        if rc == 0:
            if size <= 0:
                return
            have = _size(part)
            if have == size:
                return
            if have > size:
                _unlink(part)
            note(f"{label} is incomplete ({format_size(have)} of {format_size(size)})")
        elif rc == 23:
            raise BuildError(f"Could not write {part}. The drive may be full, or unable to hold a file this large.")
        elif rc == 22 and http == "416":
            # The server cannot continue from this point: the partial file does not belong to it.
            _unlink(part)
            continue
        elif rc == 33:
            note("the server cannot resume downloads; starting this file from the beginning")
            _unlink(part)
            continue
        elif rc == 22 and http in ("400", "401", "403", "404", "410", "451"):
            if mirror + 1 < len(urls):
                mirror += 1
                note(f"HTTP {http} from {url}; trying {urls[mirror]}")
                continue
            raise BuildError(f"Downloading {label} failed: the server answered HTTP {http} ({url}).")
        elif rc == 1:
            raise BuildError(f"Downloading {label} failed: {url} is not an https address.")
        if attempt < max_tries:
            # A curl that was cut off leaves its progress line unfinished; start on a fresh line.
            print()
            note(f"the download stopped (curl exit code {rc}); trying again in {wait} s")
            time.sleep(wait)
            wait = min(wait * 2, 60)
    raise BuildError(f"Downloading {label} did not finish after {max_tries} tries. Check the internet connection and "
                     "run the build again: it continues where it stopped.")


def get_download(item, dest):
    """Downloads one pinned archive into the cache (resuming) and checks it. A cached file that does
    not match is replaced. A fresh download that does not match is deleted and the build stops:
    fetching the same file again would not help."""
    name = item["name"]
    dest = Path(dest)
    if dest.exists():
        if _size(dest) == item["size"] and sha256_file(dest, name) == item["sha256"]:
            note(f"{name}: already downloaded")
            return
        dest.unlink()
    part = Path(str(dest) + ".part")
    note(f"downloading {name} ({format_size(item['size'])})")
    resumable_download(item["urls"], part, item["size"], name)
    got = sha256_file(part, name)
    if got != item["sha256"]:
        _unlink(part)
        raise BuildError(f"The server's file differs from the pinned version: {name}\n"
                         f"  expected SHA-256 {item['sha256']}\n  received SHA-256 {got}\n"
                         "Nothing from it was installed. If this happens again, the pinned version needs updating.")
    os.replace(part, dest)


# --- unpacking --------------------------------------------------------------------------------
# The archives are unpacked by this script rather than by tar and unzip, for two reasons. The target
# can be a stick formatted exFAT or NTFS, which cannot hold symbolic links, so links are never
# created (see materialise_links). And Python's zipfile drops the "this is a program" mark of a
# file, which Chromium needs, so it is put back from the archive's own record.

def _member_path(name, strip, archive):
    """A member's path inside the target folder, without its first `strip` folders. None for the
    stripped folders themselves. A path that would leave the target folder stops the build."""
    parts = [p for p in PurePosixPath(name).parts if p not in (".", "")]
    if name.startswith("/") or ".." in parts:
        raise BuildError(f"{archive} holds a file outside its own folder ({name}); it was not unpacked.")
    if len(parts) <= strip:
        return None
    return PurePosixPath(*parts[strip:])


def _set_mode(path, mode):
    """The archive's permissions for a file, without the right of the group and of everybody to write
    to it: archives are packed with such marks (python-build-standalone marks every file writable
    by the group), and on a stick they would let another account on any PC change the programs."""
    try:
        os.chmod(path, (mode & 0o755) | 0o600)
    except OSError:
        pass  # exFAT and NTFS keep no such marks; the way the drive is mounted decides


def unpack_tar(archive, dest, strip=0):
    """Unpacks a .tar.gz into dest and returns its symbolic links as {path: target}, which are not
    created. strip=1 leaves out the one top folder such archives have."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    links, hard = {}, {}
    try:
        with tarfile.open(archive) as tar:
            for m in tar:
                rel = _member_path(m.name, strip, archive)
                if rel is None:
                    if m.isdir():
                        continue
                    raise BuildError(f"{archive} does not have the folder layout the build expects ({m.name}).")
                target = dest / rel
                if m.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif m.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(m) as src, open(target, "wb") as out:
                        shutil.copyfileobj(src, out, 1024 * 1024)
                    _set_mode(target, m.mode)
                elif m.issym():
                    links[rel.as_posix()] = m.linkname
                elif m.islnk():
                    hard[rel] = _member_path(m.linkname, strip, archive)
            for rel, source in hard.items():
                if source is not None and (dest / source).is_file():
                    (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dest / source, dest / rel)
    except (tarfile.TarError, EOFError) as e:
        raise BuildError(f"Could not unpack {archive} ({e}).")
    return links


def unpack_zip(archive, dest, strip=0):
    """Unpacks a .zip into dest, giving each file the permissions the archive records for it (so a
    program stays a program). Returns its symbolic links as {path: target}, which are not created."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    links = {}
    try:
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                rel = _member_path(info.filename, strip, archive)
                if rel is None:
                    continue
                target = dest / rel
                mode = info.external_attr >> 16
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                elif stat.S_ISLNK(mode):
                    links[rel.as_posix()] = z.read(info).decode("utf-8", "replace")
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, open(target, "wb") as out:
                        shutil.copyfileobj(src, out, 1024 * 1024)
                    if mode & 0o777:
                        _set_mode(target, mode)
    except (zipfile.BadZipFile, EOFError) as e:
        raise BuildError(f"Could not unpack {archive} ({e}).")
    return links


def expand_to(archive, dest, strip=0):
    if str(archive).lower().endswith((".zip", ".whl")) or zipfile.is_zipfile(archive):
        return unpack_zip(archive, dest, strip)
    return unpack_tar(archive, dest, strip)


def materialise_links(folder, links):
    """llama.cpp's Linux archives hold each versioned library three times over: the file
    libllama.so.0.7.0 and the links libllama.so.0 and libllama.so pointing at it. Programs ask for
    the middle name. The stick may not be able to hold links, so the file is renamed to the name of
    the link that points straight at it, and the other links are simply not created. Returns the
    names that now exist."""
    folder = Path(folder)
    made = []
    names = {os.path.normpath(folder / rel) for rel in links}
    # Longest name first: of two links to one file, the more specific one is the name programs use.
    for rel in sorted(links, key=lambda r: (-len(r), r)):
        link = folder / rel
        real = Path(os.path.normpath(link.parent / links[rel]))
        if str(real) in names or folder not in real.parents or not real.is_file() or real.is_symlink():
            continue  # a link to another link, or to a file that was not kept
        if real.name.startswith(link.name + ".") and not os.path.lexists(link):
            os.replace(real, link)
            made.append(rel)
    return made


def remove_unused_tools(folder):
    """llama-server needs only itself, its -impl.so and the shared libraries. The other tools
    (llama-cli, bench, quantize, rpc-server and so on) are about 25 programs per backend that
    GhostAgent never runs, so they are not put on the stick. All libggml-*.so stay: the right CPU
    variant is picked when llama-server starts."""
    for f in sorted(Path(folder).iterdir()):
        if not f.is_file():
            continue
        n = f.name
        if ".so" in n:
            drop = n.startswith("libllama-") and n.endswith("-impl.so") and n != "libllama-server-impl.so"
        else:
            with open(f, "rb") as fh:
                drop = fh.read(4) == b"\x7fELF" and n != "llama-server"
        if drop:
            f.unlink()


def prune_python(folder):
    """Removes the parts of the Python archive that GhostAgent never uses (PYTHON_PRUNE)."""
    folder = Path(folder)
    for pattern in PYTHON_PRUNE:
        for p in sorted(folder.glob(pattern)):
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
            else:
                p.unlink()


# --- component stamps -------------------------------------------------------------------------
# Each installed part has a .component file naming the pinned archives (and their sums) it was
# unpacked from. It is written last, so a part interrupted halfway never looks finished.

def test_stamp(folder, text):
    try:
        have = (Path(folder) / ".component").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    if not have.strip():
        return False
    return have.replace("\r", "").strip() == text.replace("\r", "").strip()


def write_stamp(folder, text):
    (Path(folder) / ".component").write_text(text + "\n", encoding="ascii", newline="\n")


def clear_stamp(folder):
    """A part that turned out broken loses its stamp, so the next run installs it again. (A program
    that this system refuses to start keeps its stamp: downloading it again would not change that.)"""
    _unlink(Path(folder) / ".component")


def install_component(folder, items, stamp, after_unpack=None, strip=0):
    """Downloads the archives, unpacks them into <folder>.tmp, runs after_unpack(tmp, links) on it,
    stamps it, and only then swaps it in for <folder>. An interrupted run leaves either the old part
    or no part, never half."""
    folder = Path(folder)
    tmp = Path(str(folder) + ".tmp")
    old = Path(str(folder) + ".old")
    for item in items:
        get_download(item, CACHE / item["name"])
    remove_dir(tmp)
    remove_dir(old)
    folder.parent.mkdir(parents=True, exist_ok=True)
    links = {}
    for item in items:
        links.update(expand_to(CACHE / item["name"], tmp, strip))
    if after_unpack:
        after_unpack(tmp, links)
    write_stamp(tmp, stamp)
    if os.path.lexists(folder):
        try:
            os.rename(folder, old)
        except OSError:
            raise BuildError(f"Could not replace {folder} because it is in use. Close GhostAgent, then run the build again.")
    os.rename(tmp, folder)
    _unlink(old / ".component")
    try:
        remove_dir(old)
    except BuildError:
        note(f"could not delete {old} yet; the next run removes it")


# --- model files ------------------------------------------------------------------------------
# models/.verified records each model file that passed its SHA-256 check (name, size, modification
# time, sum). While size and time still match, the file is not hashed again: that is minutes per
# file on a USB stick. The Windows build and the agent read and write the same file.

def read_verified(folder):
    try:
        data = json.loads((Path(folder) / ".verified").read_text(encoding="utf-8-sig"))
        files = data.get("files") or {}
        return {k: v for k, v in files.items() if isinstance(v, dict)}
    except (OSError, ValueError, AttributeError):
        return {}


def test_verified(path, pin):
    path = Path(path)
    if not path.is_file():
        return False
    rec = read_verified(path.parent).get(path.name)
    if not rec:
        return False
    st = path.stat()
    try:
        return (int(rec.get("size", -1)) == st.st_size == pin["size"] and int(rec.get("mtime_ns", -1)) == st.st_mtime_ns
                and str(rec.get("sha256", "")).lower() == pin["sha256"])
    except (TypeError, ValueError):
        return False


def write_verified(path, pin):
    path = Path(path)
    folder = path.parent
    files = {name: rec for name, rec in read_verified(folder).items() if (folder / name).exists()}
    st = path.stat()
    files[path.name] = {"name": path.name, "size": st.st_size, "mtime": st.st_mtime_ns / 1e9,
                        "mtime_ns": st.st_mtime_ns, "sha256": pin["sha256"]}
    doc = {"note": "Files that passed their SHA-256 check (written by the GhostAgent build and by GhostAgent). "
                   "While size and mtime_ns (nanoseconds since 1970, UTC) still match, a file is not hashed again.",
           "files": files}
    (folder / ".verified").write_text(json.dumps(doc, indent=2), encoding="ascii")


def copy_file(src, dest_dir):
    """Copies one file into dest_dir, showing progress for a big one, and keeps its modification time."""
    src = Path(src)
    dest = Path(dest_dir) / src.name
    size = src.stat().st_size
    show = size >= 256 * 1024 * 1024 and sys.stdout.isatty()
    done = 0
    t0 = time.monotonic()
    try:
        with open(src, "rb") as fin, open(dest, "wb") as fout:
            while True:
                buf = fin.read(16 * 1024 * 1024)
                if not buf:
                    break
                fout.write(buf)
                done += len(buf)
                if show:
                    sec = time.monotonic() - t0
                    rate = done / 1e6 / sec if sec > 0 else 0
                    print(f"\r   copying {src.name}: {int(100 * done / size):3d}%  ({rate:,.0f} MB/s) ", end="", flush=True)
            fout.flush()
            os.fsync(fout.fileno())
    except OSError as e:
        if show:
            print()
        _unlink(dest)
        raise BuildError(f"Copying {src.name} to {dest_dir} failed ({e.strerror or e}).")
    if show:
        print()
    try:
        shutil.copystat(src, dest)
        _set_mode(dest, os.stat(dest).st_mode)
    except OSError:
        pass


def copy_model_from(src, dest, pin, explicit):
    """Takes a model file from a folder that already has it. Returns True when dest is in place and good."""
    src, dest = Path(src), Path(dest)
    name = pin["name"]
    origin = src.parent
    src_verified = test_verified(src, pin)
    how = "copied"
    if same_volume(src, dest.parent):
        try:
            # A symbolic link in that folder is followed: linking or moving it would put the link itself
            # on the stick. The file it names is only linked, never moved from where it lives.
            if explicit and OPTIONS.move_model and not src.is_symlink():
                os.rename(src, dest)
                how = "moved"
            else:
                os.link(os.path.realpath(src), dest)
                how = "linked"
        except OSError as e:
            note(f"could not link {name} ({e.strerror or e}); copying it instead")
    if how == "copied":
        note(f"copying {name} from {origin}")
        copy_file(src, dest.parent)
    elif how == "linked":
        note(f"{name}: hard-linked from {origin} (same drive, nothing copied)")
    else:
        note(f"{name}: moved from {origin}")
    if how != "copied" and src_verified:
        write_verified(dest, pin)
        note(f"{name}: OK (checked earlier in {origin})")
        return True
    if sha256_file(dest, name) == pin["sha256"]:
        write_verified(dest, pin)
        note(f"{name}: OK")
        return True
    if how == "moved":
        os.rename(dest, src)
    else:
        dest.unlink()
    if explicit:
        raise BuildError(f"{name} in {origin} does not match its pinned SHA-256 (it is damaged or a different version).")
    warn(f"{name} in {origin} does not match its pinned SHA-256; not using it")
    return False


def stage_dir(models, need, name):
    """Where a downloaded model is checked before it goes to the stick: this PC's disk, which is much
    faster to write and hash than a USB stick and does not depend on the stick staying plugged in.
    The same folder is the agent's copy_model_to_pc cache, so the agent starts fast on this PC."""
    if OPTIONS.no_staging:
        return None
    stage = pc_data_dir() / "models"
    try:
        stage.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    if same_disk(stage, models):
        return None
    # Free space changes as files are staged (with --profile all, one after another), so read it fresh.
    vol = volume_info(stage)
    if not vol or vol["fs"].lower() in ("vfat", "msdos", "fat"):
        return None
    # A whole copy staged by an earlier build (for another stick, say) needs no room at all; bytes an
    # unfinished one already has count as space this file has.
    full = stage / name
    if full.is_file() and full.stat().st_size == need:
        return stage
    need -= _size(str(full) + ".part")
    if vol["free"] < need + 2e9:
        note(f"not enough free space on {vol['root']} to stage the download there; downloading straight to the target drive")
        return None
    return stage


def model_dest_note(models):
    """Where --dry-run says a model goes: staged on this PC's disk first only when that is another
    drive than the target (see stage_dir, which a dry run must not call: it creates the folder)."""
    if OPTIONS.no_staging:
        return "models (downloaded straight to the target drive)"
    if same_disk(pc_data_dir() / "models", models):
        return "models (downloaded straight to the target drive, which is this PC's own disk)"
    return f"models (staged in {pc_data_dir() / 'models'} when this PC has room)"


def _differs(name, expected, got):
    return BuildError(f"The server's file differs from the pinned version: {name}\n  expected SHA-256 {expected}\n"
                      f"  received SHA-256 {got}\nThe download was deleted. tools/profiles.json pins this file; it needs "
                      "updating if the model was changed on purpose. Run the build again only if you think the download "
                      "was damaged on the way.")


def install_model_file(pin, models, candidates):
    models = Path(models)
    name = pin["name"]
    dest = models / name
    if test_verified(dest, pin):
        note(f"{name}: checked earlier, unchanged")
        return
    if dest.exists():
        have = dest.stat().st_size
        if have == pin["size"]:
            if sha256_file(dest, name) == pin["sha256"]:
                write_verified(dest, pin)
                note(f"{name}: OK")
                return
            warn(f"{name} here does not match its pinned SHA-256 (a damaged copy); replacing it")
        else:
            warn(f"{name} here has the wrong size ({format_size(have)}, expected {format_size(pin['size'])}); replacing it")
        dest.unlink()

    # A folder that already has the file: --model-from.
    for i, folder in enumerate(candidates):
        src = Path(folder) / name
        explicit = i == 0 and bool(_MODEL_FROM_DIR)
        if not src.is_file():
            if explicit:
                note(f"{name} is not in {folder}; downloading it")
            continue
        if src.stat().st_size != pin["size"]:
            note(f"{src} has a different size; not using it")
            continue
        if copy_model_from(src, dest, pin, explicit):
            # What an earlier, interrupted download left on the target drive is no longer needed.
            _unlink(str(dest) + ".part")
            return

    part = Path(str(dest) + ".part")
    stage = stage_dir(models, pin["size"], name)
    if stage and part.exists():
        # An earlier run was downloading straight to the target drive. Continue that download unless
        # this PC's disk already holds more of the file, rather than start again from zero.
        staged = stage / name
        staged_have = _size(staged) if staged.exists() else _size(str(staged) + ".part")
        if _size(part) > staged_have:
            note(f"continuing the earlier download of {name} on the target drive")
            stage = None
    if stage:
        staged = stage / name
        if not test_verified(staged, pin):
            if staged.is_file() and staged.stat().st_size == pin["size"] and sha256_file(staged, name) == pin["sha256"]:
                write_verified(staged, pin)
            else:
                _unlink(staged)
                staged_part = Path(str(staged) + ".part")
                note(f"downloading {name} ({format_size(pin['size'])}) to {stage} first")
                resumable_download(pin["urls"], staged_part, pin["size"], name)
                got = sha256_file(staged_part, name)
                if got != pin["sha256"]:
                    _unlink(staged_part)
                    raise _differs(name, pin["sha256"], got)
                os.replace(staged_part, staged)
                write_verified(staged, pin)
        # A partial download on the stick from an earlier, unstaged run is no longer needed.
        _unlink(part)
        note(f"copying {name} to {models}")
        copy_file(staged, models)
        if sha256_file(dest, f"{name} (copy)") != pin["sha256"]:
            _unlink(dest)
            raise BuildError(f"The copy of {name} on the target drive does not match the checked file on this PC ({staged}). "
                             "The drive may be failing, or it was unplugged while copying. Run the build again to copy it once more.")
        write_verified(dest, pin)
        note(f"{name}: OK")
        return

    note(f"downloading {name} ({format_size(pin['size'])})")
    resumable_download(pin["urls"], part, pin["size"], name)
    got = sha256_file(part, name)
    if got != pin["sha256"]:
        _unlink(part)
        raise _differs(name, pin["sha256"], got)
    os.replace(part, dest)
    write_verified(dest, pin)
    note(f"{name}: OK")


def stale_model_files(folder, listed):
    """Model files in folder that no profile lists. An unfinished download (.part) of a file a
    profile does list is not one of them: a later build with that profile continues it."""
    out = []
    try:
        entries = sorted(Path(folder).iterdir())
    except OSError:
        return out
    for f in entries:
        if f.is_file() and (f.name.endswith(".gguf") or f.name.endswith(".gguf.part")):
            if re.sub(r"\.part$", "", f.name) not in listed:
                out.append(f)
    return out


# --- keep the PC awake ------------------------------------------------------------------------
# A long download stops when a laptop goes to sleep. systemd-inhibit holds off sleep for as long as
# a small helper runs, and the helper ends by itself as soon as this script's process exits (it
# reads a pipe that only this process holds open).

def start_keep_awake():
    global _AWAKE_HELPER
    exe = shutil.which("systemd-inhibit")
    if not exe or _AWAKE_HELPER:
        return
    try:
        _AWAKE_HELPER = subprocess.Popen(
            [exe, "--what=sleep:idle", "--who=GhostAgent build", "--why=Downloading and checking files", "--mode=block",
             sys.executable, "-I", "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.3)
        if _AWAKE_HELPER.poll() is None:
            note("keeping this PC awake while the build runs")
        else:
            _AWAKE_HELPER = None  # no login manager to ask (a container, say); the build goes on
    except OSError as e:
        note(f"could not start the keep-awake helper ({e.strerror or e})")


def stop_keep_awake():
    global _AWAKE_HELPER
    helper, _AWAKE_HELPER = _AWAKE_HELPER, None
    if helper:
        try:
            helper.stdin.close()
            helper.terminate()
            helper.wait(5)
        except (OSError, subprocess.SubprocessError):
            pass


# --- update -----------------------------------------------------------------------------------

# Never overwritten by an update: the user's settings, the browser profiles (sign-ins), downloads
# and logs. The same list as the Windows update.
UPDATE_SKIP_FILES = ("settings.json",)
UPDATE_SKIP_DIRS = ("browser-profile*", "downloads", "logs", ".git")
AGENT_PACKAGE = Path("GhostAgent") / "agent" / "ghostagent"


def find_source_root(folder):
    folder = Path(folder)
    marker = Path("tools") / "build_ghostagent.py"
    if (folder / marker).is_file():
        return folder
    for d in sorted(p for p in folder.iterdir() if p.is_dir()):
        if (d / marker).is_file():
            return d
    for d in [folder] + sorted(p for p in folder.iterdir() if p.is_dir()):
        if (d / "tools" / "Build-GhostAgent.ps1").is_file():
            raise BuildError("The update is a GhostAgent version without the Linux files (it has no tools/build_ghostagent.py). "
                             "Nothing was changed.")
    raise BuildError("The update does not look like GhostAgent: it has no tools/build_ghostagent.py.")


def latest_archive_url():
    out = CACHE / "update" / "release.json"
    r = subprocess.run([CURL, "-q", "-s", "-L", "--proto", "=https", "--connect-timeout", "30", "-o", str(out),
                        "-w", "%{http_code}"] + CURL_PROXY_ARGS + [f"https://api.github.com/repos/{REPO}/releases/latest"],
                       stdout=subprocess.PIPE)
    if r.returncode == 0 and r.stdout.decode("ascii", "replace").strip() == "200":
        try:
            rel = json.loads(out.read_text(encoding="utf-8"))
            if rel.get("tarball_url"):
                note(f"latest release: {rel.get('tag_name')}")
                return str(rel["tarball_url"])
        except (OSError, ValueError, AttributeError):
            pass
    note("no published release found; using the newest files on the main branch")
    return f"https://github.com/{REPO}/archive/refs/heads/main.tar.gz"


def get_update_source():
    work = CACHE / "update"
    remove_dir(work)
    work.mkdir(parents=True)
    archive = work / "GhostAgent-update.archive"
    source = OPTIONS.update_from
    if source and source.startswith("https://"):
        resumable_download([source], archive, 0, "the update")
    elif source:
        full = Path(source).expanduser()
        if not full.exists():
            raise BuildError(f"--update-from: not found: {source}")
        full = full.resolve()
        if full.is_dir():
            return find_source_root(full)
        archive = full
    else:
        url = latest_archive_url()
        note(f"downloading {url}")
        resumable_download([url], archive, 0, "the latest GhostAgent")
    files = work / "files"
    expand_to(archive, files)
    return find_source_root(files)


def update_with_git(git, settings):
    note("this folder is a git clone: running git pull")
    backup = None
    if settings.is_file():
        backup = CACHE / "settings.json.before-update"
        shutil.copy2(settings, backup)
        # Local edits to a tracked settings.json make git pull refuse to run. Put the tracked
        # version back for the pull; the user's copy is restored below whatever happens.
        quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        if subprocess.run([git, "-C", str(ROOT), "ls-files", "--error-unmatch", "--", "GhostAgent/settings.json"], **quiet).returncode == 0:
            subprocess.run([git, "-C", str(ROOT), "checkout", "--", "GhostAgent/settings.json"], **quiet)
    try:
        rc = subprocess.run([git, "-C", str(ROOT), "pull", "--ff-only"]).returncode
    finally:
        if backup:
            shutil.copy2(backup, settings)
    if rc != 0:
        raise BuildError(f"git pull failed (exit code {rc}, see above). Nothing else was changed, and settings.json is as it was.")


def _replace_file(src, dest):
    """Copies src over dest by way of a new file that then takes dest's name. A script that is
    running (build-ghostagent.sh, update-ghostagent.sh) keeps reading its old text to the end."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".ghostagent-update")
    shutil.copy2(src, tmp)
    _set_mode(tmp, os.stat(tmp).st_mode)  # as the source has it, but writable by its owner only
    os.replace(tmp, dest)


def copy_update_files(src, settings):
    src = Path(src)
    if not (src / "GhostAgent" / "agent" / "ghost_agent.py").is_file():
        raise BuildError(f"The update in {src} does not look like GhostAgent: it has no GhostAgent/agent/ghost_agent.py.")
    src = src.resolve()
    if src == ROOT.resolve():
        raise BuildError("--update-from points at this folder itself.")
    note(f"copying the new files from {src}")
    # Nothing is deleted (model files and downloaded parts stay); only the agent's own package is
    # mirrored (below).
    for folder, dirs, files in os.walk(src):
        dirs[:] = sorted(d for d in dirs if not any(fnmatch.fnmatchcase(d, pat) for pat in UPDATE_SKIP_DIRS)
                         and not os.path.islink(os.path.join(folder, d)))
        rel = Path(folder).relative_to(src)
        for name in sorted(files):
            source = Path(folder) / name
            if name in UPDATE_SKIP_FILES or source.is_symlink():
                continue
            try:
                _replace_file(source, ROOT / rel / name)
            except OSError as e:
                raise BuildError(f"Copying the new files failed at {rel / name} ({e.strerror or e}).")
    # The agent's package (GhostAgent/agent/ghostagent) is mirrored, so a module the new version no
    # longer has does not stay behind next to the new ones.
    new_pkg, pkg = src / AGENT_PACKAGE, ROOT / AGENT_PACKAGE
    if new_pkg.is_dir() and pkg.is_dir():
        for folder, dirs, files in os.walk(pkg, topdown=False):
            rel = Path(folder).relative_to(pkg)
            for name in files:
                if not (new_pkg / rel / name).is_file():
                    _unlink(Path(folder) / name)
            for name in dirs:
                if not (new_pkg / rel / name).is_dir():
                    shutil.rmtree(Path(folder) / name, ignore_errors=True)
    new_settings = src / "GhostAgent" / "settings.json"
    if not settings.exists() and new_settings.is_file():
        shutil.copy2(new_settings, settings)


def invoke_update():
    old = ghost_version()
    _say(f"GhostAgent update ({ROOT}, version {old})", "1")
    CACHE.mkdir(parents=True, exist_ok=True)
    settings = GHOST / "settings.json"
    initialize_proxy()
    git = shutil.which("git")
    if not OPTIONS.update_from and git and (ROOT / ".git").exists():
        update_with_git(git, settings)
    else:
        copy_update_files(get_update_source(), settings)
        if not OPTIONS.keep_downloads:
            remove_dir(CACHE / "update")
    print()
    _say(f"GhostAgent files updated: version {old} -> {ghost_version()}. Your settings.json and browser profiles were kept.", "32")
    return 0


# --- smoke test -------------------------------------------------------------------------------

def help_flags(lines):
    """Flags in the option column of llama-server --help (lines that start with a dash).
    Flags are case-sensitive: -c is the context size, -C a CPU mask."""
    flags = []
    for line in lines:
        if line.startswith("-"):
            flags += re.findall(r"(?<![\w-])(--?[A-Za-z0-9][A-Za-z0-9_-]*)", line)
    return flags


def missing_library(lines):
    """What a program that could not be loaded says it lacks: a library's name, or the version of
    the system's C or C++ library it was built for (such as GLIBC_2.38). None when it said neither."""
    text = "\n".join(lines)
    m = re.search(r"error while loading shared libraries: ([^:\s]+):", text)
    if m:
        return m.group(1)
    m = re.search(r"version [`']([A-Z_]+[0-9.]+)' not found", text)
    return m.group(1) if m else None


def exit_hint(code):
    """Plain words for the ways a program that cannot start ends on Linux."""
    return {127: " (a library it needs is missing)", 126: " (this system did not allow it to run)",
            -4: " (this processor lacks an instruction the program uses)", -11: " (it crashed)",
            -6: " (it stopped itself after an error)"}.get(code, "")


def optional_flag_notes(where, missing, lockdown):
    """What the smoke test says about optional flags a build lacks (tools/server-flags.json). The
    agent leaves such a flag out with a notice, so it is only a note; a lock-down flag gets a warning,
    since the model server is then locked down less tightly (its key still protects it)."""
    out = []
    plain = [f for f in missing if f not in lockdown]
    weaker = [f for f in missing if f in lockdown]
    if plain:
        out.append(("note", f"{where}: llama-server does not accept {' '.join(plain)}; optional, GhostAgent runs "
                            f"without {'it' if len(plain) == 1 else 'them'}"))
    if weaker:
        out.append(("warn", f"{where}: llama-server does not accept {' '.join(weaker)}; GhostAgent runs without "
                            f"{'it' if len(weaker) == 1 else 'them'}, but its model server is then locked down less tightly"))
    return out


def glibc_version():
    """(2, 39) for glibc 2.39; None on a system whose C library is not glibc (Alpine's musl, say)."""
    try:
        name, _, ver = os.confstr("CS_GNU_LIBC_VERSION").partition(" ")
        if name == "glibc":
            return tuple(int(x) for x in ver.split(".")[:2])
    except (OSError, ValueError, AttributeError):
        pass
    return None


def nvidia_mismatch(sysfs="/sys", lib_dirs=("/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu")):
    """(kernel module version, library versions) when the loaded NVIDIA kernel module and the NVIDIA
    libraries on disk are of different versions, which is how things stand after a driver update
    until the PC is restarted. None when they agree or there is no NVIDIA driver."""
    try:
        module = (Path(sysfs) / "module" / "nvidia" / "version").read_text(encoding="ascii").strip()
    except OSError:
        return None
    libs = set()
    for d in lib_dirs:
        for f in Path(d).glob("libnvidia-ml.so.*.*"):
            libs.add(f.name[len("libnvidia-ml.so."):])
    if not module or not libs or module in libs:
        return None
    return module, ", ".join(sorted(libs))


def listed_devices(lines):
    """The devices llama-server --list-devices prints after its "Available devices:" line."""
    out, seen = [], False
    for line in lines:
        if seen and line.strip():
            out.append(line.strip())
        elif line.strip().lower().startswith("available devices"):
            seen = True
    return out


SMOKE_SCRIPT = """\
import sys, importlib.metadata
import playwright.sync_api
print("playwright", importlib.metadata.version("playwright"))
if "--browser" in sys.argv:
    from playwright.sync_api import sync_playwright
    try:
        with sync_playwright() as p:
            try:
                b = p.chromium.launch(channel="chromium", headless=True, chromium_sandbox=True)
                sandbox = "on"
            except Exception as e:
                print("sandboxed launch failed:", str(e).strip().splitlines()[0])
                b = p.chromium.launch(channel="chromium", headless=True)
                sandbox = "off"
            page = b.new_page()
            page.goto("about:blank")
            print("chromium", b.version, "sandbox", sandbox)
            b.close()
    except Exception as e:
        print("chromium failed:", " ".join(str(e).split())[:300])
        sys.exit(3)
"""


def python_exe():
    return LINUX / "python" / "bin" / "python3.14"


def smoke_env(crashes):
    """The environment the smoke test's browser starts in. Left alone, Chromium makes a folder for
    crash reports among the account's settings (~/.config/google-chrome-for-testing), which would
    stay on the PC that built the stick; it is told to use the folder `crashes` instead."""
    return dict(os.environ, PLAYWRIGHT_BROWSERS_PATH=str(LINUX / "browsers"), BREAKPAD_DUMP_LOCATION=str(crashes))


def chromium_missing_libraries(browser_dir):
    """System libraries the bundled Chromium needs and this system lacks, by asking ldd."""
    rc, lines, failed = run_captured(["ldd", Path(browser_dir) / "chrome-linux64" / "chrome"], timeout=60)
    if failed or rc != 0:
        return []
    return sorted({line.split()[0] for line in lines if "not found" in line and line.split()})


def smoke_test(backends, with_browser, tag, python_version, browser_dir):
    """Runs every installed part once, so a broken unpack, a missing library or a program that this
    system does not allow to run shows up now instead of at the first start. Returns the failures."""
    step("Smoke test")
    fail = []
    flags = json.loads((TOOLS / "server-flags.json").read_text(encoding="utf-8"))
    build = tag[1:]
    root_user = os.geteuid() == 0
    for b in backends:
        folder = LINUX / "bin" / b
        where = f"linux/bin/{b}"
        exe = folder / "llama-server"
        if not exe.is_file():
            fail.append(f"{where}/llama-server is missing")
            clear_stamp(folder)
            continue
        rc, out, failed = run_captured([exe, "--version"])
        if failed:
            fail.append(f"{where}: this system did not run llama-server: {failed}")
            continue
        ver_line = next((line for line in out if "version" in line), None)
        lacks = missing_library(out)
        if rc != 0 and lacks:
            # The stamp stays: installing llama.cpp again would not add what the system lacks. A GPU
            # build that cannot load is not a failure: the agent goes on to the next build.
            if lacks.startswith(("GLIBC", "GLIBCXX", "CXXABI")):
                text = f"{where}: llama-server needs a newer system than this one (it asks for {lacks})"
            else:
                text = f"{where}: llama-server cannot start: this system lacks the library {lacks}"
            if b == "cpu":
                fail.append(text + ". The agent cannot run a model without the CPU build.")
            else:
                warn(text + "; the agent will not use this build here")
            continue
        if rc != 0 or not ver_line:
            fail.append(f"{where}: llama-server --version failed (exit code {rc}{exit_hint(rc)}). {' '.join(out[-3:])}".rstrip())
            clear_stamp(folder)
            continue
        if not re.search(rf"\b{re.escape(build)}\b", ver_line):
            fail.append(f"{where}: expected llama.cpp build {build}, found: {ver_line}")
            clear_stamp(folder)
        _, help_out, _ = run_captured([exe, "--help"])
        known = help_flags(help_out)
        miss_req = [f for f in flags["required"] if f not in known]
        miss_opt = [f for f in flags["optional"] if f not in known]
        if miss_req:
            fail.append(f"{where}: llama-server does not accept flags GhostAgent always passes: {' '.join(miss_req)}. "
                        "This llama.cpp version and tools/server-flags.json disagree; running the build again does not change that.")
        for kind, text in optional_flag_notes(where, miss_opt, flags.get("lockdown", [])):
            (warn if kind == "warn" else note)(text)
        total = len(flags["required"]) + len(flags["optional"])
        if not miss_req:
            accepted = f"{total - len(miss_opt)} of {total}" if miss_opt else f"all {total}"
            note(f"{where}: {ver_line.strip()}; {accepted} GhostAgent flags accepted")
        if b != "cpu":
            # Only a note either way: which GPUs a build sees depends on this PC, not on the build.
            _, dev_out, dev_failed = run_captured([exe, "--list-devices"], timeout=120)
            devices = [] if dev_failed else listed_devices(dev_out)
            if devices:
                note(f"{where}: sees {'; '.join(devices)}")
            else:
                note(f"{where}: finds no GPU it can use on this PC")
    mismatch = nvidia_mismatch()
    if mismatch:
        warn(f"The NVIDIA driver was updated (kernel module {mismatch[0]}, libraries {mismatch[1]}) and this PC has not been "
             "restarted since. Until it is restarted the NVIDIA GPU cannot be used.")

    py = python_exe()
    smoke = CACHE / "smoke_test.py"
    smoke.write_text(SMOKE_SCRIPT, encoding="ascii")
    crashes = CACHE / "smoke-crash-reports"
    env = smoke_env(crashes)
    rc, out, failed = run_captured([py, "-I", "-B", smoke] + (["--browser"] if with_browser else []), env=env)
    shutil.rmtree(crashes, ignore_errors=True)
    for line in out:
        m = re.match(r"chromium (\S+) sandbox (\w+)", line)
        if line.startswith("playwright "):
            note(f"Python {python_version}, {line}")
        elif m:
            note(f"bundled Chromium {m.group(1)} starts (headless), renderer sandbox {m.group(2)}")
            if m.group(2) != "on" and root_user:
                note("the sandbox is off because the build runs as root, which Chromium's sandbox does not allow; "
                     "that is expected. Run GhostAgent as a normal user to have it.")
            elif m.group(2) != "on":
                warn("the bundled Chromium could not start with its sandbox on this system")
        elif line.startswith("sandboxed launch failed: ") and not root_user:
            warn(f"sandboxed Chromium launch failed: {line.partition(': ')[2]}")
    if failed:
        fail.append(f"This system did not run {shown(py)}: {failed}")
    elif rc == 3:
        why = next((line for line in out if line.startswith("chromium failed")), "").replace("chromium failed: ", "", 1)
        lacking = chromium_missing_libraries(browser_dir)
        if lacking:
            # The stamp stays: the download is fine, the system lacks what Chromium needs.
            fail.append("The bundled Chromium did not start: this system lacks libraries it needs "
                        f"({', '.join(lacking)}). Install them with the system's package manager.")
        else:
            fail.append(f"The bundled Chromium did not start: {why}")
            clear_stamp(browser_dir)
    elif rc != 0:
        fail.append(f"Python/Playwright check failed (exit code {rc}{exit_hint(rc)}): {' | '.join(out[-4:])}")
        # A Python that cannot even load is incomplete. Otherwise reinstall the packages.
        if rc in (126, 127) or rc < 0:
            clear_stamp(LINUX / "python")
        else:
            clear_stamp(site_packages())
    return fail


# --- the build --------------------------------------------------------------------------------

def host_arch():
    m = os.uname().machine.lower()
    if m in ("x86_64", "amd64"):
        return "x64"
    if m in ("aarch64", "arm64"):
        return "arm64"
    raise BuildError(f"GhostAgent needs a 64-bit x86 PC on Linux; this one is {m}.")


def site_packages():
    return LINUX / "python" / "lib" / "python3.14" / "site-packages"


def running_from(folder):
    """True when the Python running this script is inside folder."""
    try:
        return Path(folder).resolve() in Path(sys.executable).resolve().parents
    except OSError:
        return False


def clean_cache():
    """Deletes the downloads. The folder of the Python that is running this script stays until the
    script has ended; build-ghostagent.sh removes it then."""
    try:
        entries = list(CACHE.iterdir())
    except OSError:
        return
    for p in entries:
        if not running_from(p):
            try:
                remove_dir(p)
            except BuildError:
                pass
    try:
        CACHE.rmdir()
    except OSError:
        pass


def invoke_build():
    global _MODEL_FROM_DIR
    version = ghost_version()
    tag = OPTIONS.llama_tag
    arch = host_arch() if OPTIONS.arch == "auto" else OPTIONS.arch
    pins = read_pins()

    # Model profiles (tools/profiles.json, shared with the agent).
    doc = json.loads((TOOLS / "profiles.json").read_text(encoding="utf-8"))
    all_profiles = list(doc["profiles"])
    want = OPTIONS.profile or str(doc["default"])
    if want == "all":
        chosen = all_profiles
    elif want in all_profiles:
        chosen = [want]
    else:
        raise BuildError(f"Unknown profile '{want}'. Choose one of: {', '.join(all_profiles)}, all.")
    model_pins, seen = [], set()
    for p in chosen:
        for kind in ("model", "mmproj"):
            f = doc["profiles"][p][kind]
            if f["name"] not in seen:
                seen.add(f["name"])
                model_pins.append({"name": str(f["name"]), "size": int(f["size"]), "sha256": str(f["sha256"]).lower(), "urls": [str(f["url"])]})
    listed_models = {doc["profiles"][p][kind]["name"] for p in all_profiles for kind in ("model", "mmproj")}

    # Pinned parts for this architecture.
    if tag not in llama_tags(pins):
        raise BuildError(f"Unknown llama.cpp tag '{tag}'. Choose one of: {', '.join(llama_tags(pins))}.")
    builds = {}
    for b in LLAMA_BACKENDS:
        items = find_pins(pins, "llama", f"{tag}/{arch}/{b}")
        if items:
            builds[b] = items
    py_pins = find_pins(pins, "python", f"*/{arch}")
    cr_pins = find_pins(pins, "chromium", f"*/*/{arch}")
    pip_pins = find_pins(pins, "pip", "*")
    if not builds or not py_pins or not cr_pins or not pip_pins:
        if arch == "arm64":
            raise BuildError("GhostAgent does not support ARM64 Linux yet: there is no pinned Chromium build for it "
                             "(Chrome for Testing has none).")
        raise BuildError(f"tools/pins-linux.conf has no complete set of parts for {arch}.")
    py_pin, cr_pin, pip_pin = py_pins[0], cr_pins[0], pip_pins[0]
    python_version = py_pin["key"].split("/")[0]
    cr_version, cr_revision = cr_pin["key"].split("/")[:2]
    cr_files = find_pins(pins, "chromium-file", f"{cr_version}/{cr_revision}/{arch}")
    lock_lines = [line.strip() for line in LOCK.read_text(encoding="ascii").splitlines()
                  if line.strip() and not line.strip().startswith("#")]
    pw_version = next((m.group(1) for m in (re.match(r"playwright==([0-9.]+)", line) for line in lock_lines) if m), "")

    models = GHOST / "models"
    py = LINUX / "python"
    site = site_packages()
    browser_dir = LINUX / "browsers" / f"chromium-{cr_revision}"
    stamps = {
        "python": f"python {python_version} linux-{arch}\n{py_pin['name']} {py_pin['sha256']}\n"
                  f"links left out | pruned {' '.join(PYTHON_PRUNE)}",
        "packages": f"packages linux-{arch}\n" + "\n".join(lock_lines),
        "chromium": f"chromium {cr_version} revision {cr_revision} linux-{arch}\n{cr_pin['name']} {cr_pin['sha256']}\n"
                    "markers INSTALLATION_COMPLETE DEPENDENCIES_VALIDATED",
    }

    def llama_stamp(name):
        lines = [f"llama.cpp {tag} linux-{arch} {name}", "tools pruned | links replaced by files"]
        return "\n".join(lines + [f"{i['name']} {i['sha256']}" for i in builds[name]])

    # The build was started with the stick's own Python, and that Python has to be replaced: hand
    # back to build-ghostagent.sh, which starts again with a Python from the cache.
    if not OPTIONS.dry_run and running_from(py) and not test_stamp(py, stamps["python"]):
        return EXIT_NEEDS_OTHER_PYTHON

    _say(f"GhostAgent {version} build -> {GHOST}", "1")
    model_label = "none (--skip-model)" if OPTIONS.skip_model else ", ".join(chosen)
    note(f"llama.cpp {tag}, linux-{arch} parts, model profile: {model_label}")

    proxy = initialize_proxy()

    glibc = glibc_version()
    if glibc is None:
        warn("This system does not use glibc (it may be Alpine or another musl system). The pinned programs are built "
             "for glibc and will not start here.")
    elif glibc < (2, 34):
        warn(f"This system has glibc {glibc[0]}.{glibc[1]}. llama.cpp's Linux builds need 2.34 or newer (2.38 for the "
             "CUDA builds), so llama-server will not start on this system.")
    elif glibc < (2, 38):
        note(f"glibc {glibc[0]}.{glibc[1]}: the CUDA builds need 2.38 or newer and will not start on this system; "
             "the agent uses the Vulkan or CPU build here")
    if not OPTIONS.dry_run:
        if not shutil.which(CURL):
            raise BuildError("curl is missing. Install it with the system's package manager, then run the build again.")
        if mounted_noexec(GHOST):
            vol = volume_info(GHOST)
            raise BuildError(f"{vol['root'] if vol else GHOST} is mounted with the noexec option, so no program on it may "
                             "run and GhostAgent could not start from it. Mount the drive without noexec, or put the "
                             "GhostAgent folder on a drive that allows programs.")

    # --- free space and file system ---------------------------------------------------------
    _MODEL_FROM_DIR = None
    candidates = []
    if OPTIONS.model_from:
        if not Path(OPTIONS.model_from).expanduser().is_dir():
            raise BuildError(f"--model-from: folder not found: {OPTIONS.model_from}")
        _MODEL_FROM_DIR = Path(OPTIONS.model_from).expanduser().resolve()
        candidates.append(_MODEL_FROM_DIR)

    need_target = 0
    need_cache = 0
    to_fetch = []

    def cache_need(item):
        f = CACHE / item["name"]
        if f.is_file() and f.stat().st_size == item["size"]:
            return 0
        return max(item["size"] - _size(str(f) + ".part"), 0)

    for name, items in builds.items():
        if test_stamp(LINUX / "bin" / name, llama_stamp(name)):
            continue
        need_target += LLAMA_INSTALL_MB[name] * 1000000
        for i in items:
            need_cache += cache_need(i)
            to_fetch.append((i, f"linux/bin/{name}"))
    new_python = not test_stamp(py, stamps["python"])
    if new_python:
        need_target += 80e6
        need_cache += cache_need(py_pin)
        to_fetch.append((py_pin, "linux/python"))
    # The packages live inside the Python folder, so a new Python means installing them again.
    if new_python or not test_stamp(site, stamps["packages"]):
        need_target += 180e6
        need_cache += 50e6
        to_fetch.append((pip_pin, "pip (runs from the cache, not installed)"))
    if not OPTIONS.skip_chromium and not test_stamp(browser_dir, stamps["chromium"]):
        need_target += 480e6
        need_cache += cache_need(cr_pin)
        to_fetch.append((cr_pin, f"linux/browsers/chromium-{cr_revision}"))
    if not OPTIONS.skip_model:
        for m in model_pins:
            dest = models / m["name"]
            if test_verified(dest, m):
                continue
            if dest.is_file() and dest.stat().st_size == m["size"]:
                continue
            sources = [c / m["name"] for c in candidates
                       if (c / m["name"]).is_file() and (c / m["name"]).stat().st_size == m["size"]]
            if any(same_volume(s, GHOST) for s in sources):
                continue
            # A download continues in its .part file; a copy is written next to it.
            need_target += m["size"] - (0 if sources else _size(str(dest) + ".part"))
            to_fetch.append((m, model_dest_note(models)))

    target = volume_info(GHOST)
    if not OPTIONS.skip_model:
        largest = max(m["size"] for m in model_pins)
        assert_large_file_support(target, largest, "The largest model file" if len(model_pins) > 2 else "The model")

    if OPTIONS.dry_run:
        step("Dry run: nothing is downloaded or changed")
        if not to_fetch:
            note("everything is already in place")
        for item, dest in to_fetch:
            print(f"   {item['name']}  ({format_size(item['size'])})")
            note(f"url:    {'  or  '.join(item['urls'])}")
            note(f"sha256: {item['sha256']}")
            note(f"into:   {dest}")
        print(f"   playwright {pw_version} and its dependencies: pip installs tools/requirements-linux.lock (wheels pinned by SHA-256)")
        if target:
            note(f"target drive {target['root']} ({target['fs']}), free {format_size(target['free'])}")
        note(f"about {format_size(need_target)} to add on the target drive, {format_size(need_cache)} of archives to download into {CACHE}")
        return 0

    LINUX.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    target = volume_info(GHOST)
    cache_vol = volume_info(CACHE)
    if target:
        need = need_target
        if cache_vol and cache_vol["id"] == target["id"]:
            need += need_cache
        note(f"free space on {target['root']}: {format_size(target['free'])} (needs about {format_size(need)})")
        if target["free"] < need:
            raise BuildError(f"Not enough free space on {target['root']}: {format_size(target['free'])} free, about {format_size(need)} needed.")
    if cache_vol and (not target or cache_vol["id"] != target["id"]) and cache_vol["free"] < need_cache + 1e9:
        raise BuildError(f"Not enough free space on {cache_vol['root']} for the downloads ({CACHE}): {format_size(cache_vol['free'])} "
                         f"free, about {format_size(need_cache + 1e9)} needed. Free some space, or point XDG_CACHE_HOME at a "
                         "drive with more room.")

    # --- Python + Playwright ----------------------------------------------------------------
    step(f"Portable Python {python_version} with Playwright {pw_version}")
    py_exe = python_exe()
    if test_stamp(py, stamps["python"]):
        note("python: already in place")
    else:
        def finish_python(folder, links):
            # The archive's links (python3 -> python3.14 and the like) are conveniences nothing here
            # uses; they are left out rather than copied, so the stick needs no links.
            if not (folder / "bin" / "python3.14").is_file():
                raise BuildError("The Python archive has no bin/python3.14; its layout changed.")
            prune_python(folder)
        install_component(py, [py_pin], stamps["python"], finish_python, strip=1)
        note("python: ready")
    if test_stamp(site, stamps["packages"]):
        note(f"Playwright {pw_version}: already installed")
    else:
        # The portable Python has no pip. Run pip straight from its (pinned) wheel, without installing it.
        whl = CACHE / pip_pin["name"]
        get_download(pip_pin, whl)
        pip_dir = CACHE / "pip"
        remove_dir(pip_dir)
        expand_to(whl, pip_dir)
        # A clean folder, so no package from an earlier version is left behind.
        remove_dir(site)
        site.mkdir(parents=True)
        run_pip = "import sys; sys.path.insert(0, sys.argv[1]); from pip._internal.cli.main import main; sys.exit(main(sys.argv[2:]))"
        # --isolated ignores pip settings and PIP_* variables on this PC, --require-hashes and --no-deps
        # install exactly the wheels in requirements-linux.lock, and --only-binary never builds from source.
        pip_args = [str(py_exe), "-I", "-B", "-c", run_pip, str(pip_dir), "--isolated", "install", "--disable-pip-version-check",
                    "--no-warn-script-location", "--root-user-action", "ignore", "--no-cache-dir", "--require-hashes", "--no-deps",
                    "--only-binary=:all:", "--upgrade", "--index-url", "https://pypi.org/simple",
                    "--target", str(site), "-r", str(LOCK)]
        if proxy:
            pip_args += ["--proxy", proxy]
        try:
            rc = subprocess.run(pip_args).returncode
        except OSError as e:
            raise BuildError(f"This system did not run {shown(py_exe)}: {exec_problem(e, py_exe)}.")
        if rc != 0:
            raise BuildError("Installing Playwright failed (see the pip messages above).")
        write_stamp(site, stamps["packages"])
        note(f"Playwright {pw_version}: installed")

    start_keep_awake()

    # --- llama.cpp --------------------------------------------------------------------------
    step(f"llama.cpp {tag} ({', '.join(builds)})")
    for name, items in builds.items():
        folder = LINUX / "bin" / name
        stamp = llama_stamp(name)
        if test_stamp(folder, stamp):
            note(f"linux/bin/{name}: already in place")
            continue
        if folder.exists():
            note(f"linux/bin/{name}: replacing it (different or unfinished version)")

        def finish_llama(tmp, links):
            remove_unused_tools(tmp)
            materialise_links(tmp, links)
            if not (tmp / "llama-server").is_file():
                raise BuildError("The llama.cpp archive has no llama-server; its layout changed.")
        # Both archives of a CUDA build have one top folder each; their files go side by side.
        install_component(folder, items, stamp, finish_llama, strip=1)
        note(f"linux/bin/{name}: ready")
    (LINUX / "bin" / "VERSION.txt").write_text(tag + "\n", encoding="ascii")

    # --- Chromium ---------------------------------------------------------------------------
    if OPTIONS.skip_chromium:
        step("Portable Chromium: skipped (--skip-chromium)")
        note('the "bundled" browser mode will not work; "chrome" and "edge" modes still do')
    else:
        step(f"Portable Chromium {cr_version} for Playwright")
        # The pinned Chromium must be the one this Playwright drives.
        browsers = json.loads((site / "playwright" / "driver" / "package" / "browsers.json").read_text(encoding="utf-8"))
        expected = next(b for b in browsers["browsers"] if b["name"] == "chromium")
        if str(expected["revision"]) != cr_revision or str(expected["browserVersion"]) != cr_version:
            raise BuildError(f"Playwright {pw_version} expects Chromium {expected['browserVersion']} (revision {expected['revision']}), "
                             f"but the build pins {cr_version} (revision {cr_revision}). Update the Chromium pin in tools/pins-linux.conf.")
        if test_stamp(browser_dir, stamps["chromium"]):
            note(f"chromium-{cr_revision}: already in place")
        else:
            def finish_chromium(folder, links):
                # The markers Playwright's installer leaves behind; without them it reinstalls.
                for marker in ("INSTALLATION_COMPLETE", "DEPENDENCIES_VALIDATED"):
                    (folder / marker).write_text("", encoding="ascii")
            try:
                install_component(browser_dir, [cr_pin], stamps["chromium"], finish_chromium)
            except BuildError as e:
                if "differs from the pinned version" in str(e):
                    raise
                warn(f"the direct Chromium download failed ({e}); trying Playwright's installer")
                env = dict(os.environ, PLAYWRIGHT_BROWSERS_PATH=str(LINUX / "browsers"))
                if subprocess.run([str(py_exe), "-I", "-B", "-m", "playwright", "install", "chromium", "--no-shell"], env=env).returncode != 0:
                    raise BuildError("Installing Chromium failed.")
                for f in cr_files:
                    got = browser_dir / f["name"]
                    if not got.is_file() or got.is_symlink() or sha256_file(got) != f["sha256"]:
                        remove_dir(browser_dir)
                        raise BuildError(f"The Chromium that Playwright installed does not match the pinned {f['name']}; it was removed.")
                if not cr_files:
                    remove_dir(browser_dir)
                    raise BuildError("tools/pins-linux.conf has no chromium-file line to check Playwright's own download against.")
                write_stamp(browser_dir, stamps["chromium"])
            note(f"chromium-{cr_revision}: ready")
        # Older Chromium revisions, and tools the agent never uses (ffmpeg records video).
        for d in sorted((LINUX / "browsers").iterdir()):
            if d.is_dir() and re.fullmatch(r"(chromium|chromium_headless_shell|ffmpeg|winldd)-\d+(\.tmp|\.old)?", d.name) and d != browser_dir:
                note(f"removing linux/browsers/{d.name} (not used by this version)")
                remove_dir(d)

    # --- model ------------------------------------------------------------------------------
    if OPTIONS.skip_model:
        step("Model: skipped (--skip-model)")
    else:
        step(f"Model: {', '.join(chosen)} ({format_size(sum(m['size'] for m in model_pins))})")
        models.mkdir(parents=True, exist_ok=True)
        for m in model_pins:
            install_model_file(m, models, candidates)
        if str(doc["default"]) not in chosen:
            note(f'To use it, set "model_profile": "{chosen[0]}" in GhostAgent/settings.json.')

    # Model files that no profile uses any more (for example after a model update).
    stale = stale_model_files(models, listed_models)
    if stale:
        step("Model files no profile uses")
        for s in stale:
            note(f"{s.name} ({format_size(s.stat().st_size)})")
        if OPTIONS.offer_cleanup:
            try:
                answer = input("   Delete them? [y/N] ")
            except EOFError:
                answer = ""
            if answer.strip().lower().startswith("y"):
                for s in stale:
                    s.unlink()
                note("deleted")
            else:
                note("kept")
        else:
            note("They can be deleted by hand, or run update-ghostagent.sh to be asked.")

    # --- smoke test and summary -------------------------------------------------------------
    failures = smoke_test(list(builds), not OPTIONS.skip_chromium and browser_dir.is_dir(), tag, python_version, browser_dir)

    stop_keep_awake()
    if not OPTIONS.keep_downloads:
        clean_cache()
    size = 0
    for folder, _dirs, files in os.walk(GHOST):
        for name in files:
            try:
                size += os.lstat(os.path.join(folder, name)).st_size
            except OSError:
                pass
    print()
    if failures:
        _say("Everything was downloaded, but the smoke test found problems:", "31")
        for f in failures:
            _say(f"  - {f}", "31")
        print("If this system did not allow a program to run (a noexec drive, SELinux or AppArmor), the agent cannot use it "
              "on this PC. Otherwise run the build again; it replaces only what is missing or different.")
        return 1
    _say(f"Done. GhostAgent {version} is {format_size(size)} (llama.cpp {tag}).", "32")
    if (pc_data_dir() / "models" / ".verified").is_file():
        note(f"A checked copy of the model stays in {pc_data_dir() / 'models'}, so the agent loads it fast on this PC "
             "(copy_model_to_pc). If you will not run the agent on this PC, delete that folder.")
    if os.geteuid() == 0:
        note("This build ran as root, so the files belong to root. Chromium's sandbox cannot start as root: run "
             "GhostAgent as a normal user (and build as that user, so that it can write its logs and settings).")
    print("Start the agent with ./start-ghostagent.sh. README.txt explains the first-time Chrome setting.")
    return 0


# --- main -------------------------------------------------------------------------------------

def parse_args(argv=None):
    try:
        tags = llama_tags(read_pins())
    except (OSError, BuildError):
        tags = []
    tags = tags or [DEFAULT_LLAMA_TAG]
    ap = argparse.ArgumentParser(prog="build-ghostagent.sh", allow_abbrev=False,
                                 description="Downloads everything GhostAgent needs on Linux into the GhostAgent folder: the "
                                             "Holo4 model, llama.cpp, portable Python with Playwright and a portable Chromium. "
                                             "Every part is pinned to a version and checked against its SHA-256 sum. Safe to "
                                             "run again: parts already in place are skipped and an interrupted download resumes.")
    ap.add_argument("--profile", metavar="NAME", help="which model: fast (default), fast-q8, accurate or all")
    ap.add_argument("--llama-tag", choices=tags, default=DEFAULT_LLAMA_TAG,
                    help=f"the llama.cpp release to install (default {DEFAULT_LLAMA_TAG}; run again to switch)")
    ap.add_argument("--model-from", metavar="DIR", help="take the model from this folder instead of downloading it")
    ap.add_argument("--move-model", action="store_true", help="with --model-from on the same drive: move instead of hard-link")
    ap.add_argument("--skip-model", action="store_true", help="everything except the model")
    ap.add_argument("--skip-chromium", action="store_true", help="no portable Chromium (bundled browser mode)")
    ap.add_argument("--no-staging", action="store_true", help="download the model straight to the target drive")
    ap.add_argument("--keep-downloads", action="store_true", help="keep the archives in ~/.cache/GhostAgent-build")
    ap.add_argument("--proxy", metavar="URL", help="download through this proxy, e.g. http://host:port")
    ap.add_argument("--arch", choices=("auto", "x64", "arm64"), default="auto", help="x64 (the only one supported on Linux so far)")
    ap.add_argument("--dry-run", action="store_true", help="only list what would be downloaded")
    ap.add_argument("--offer-cleanup", action="store_true", help="offer to delete model files no profile uses")
    ap.add_argument("--update", action="store_true", help="fetch the newest GhostAgent files; does not build")
    ap.add_argument("--update-from", metavar="SRC", help="with --update: an archive, folder or https:// URL to update from")
    return ap.parse_args(argv)


def main(argv=None):
    global OPTIONS, COLOR
    OPTIONS = parse_args(argv)
    try:
        sys.stdout.reconfigure(line_buffering=True)  # keeps these lines in step with curl's and pip's
    except (AttributeError, OSError):
        pass
    COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM", "") != "dumb"
    # What the build, pip and Playwright create is writable by its owner only, whatever this account's
    # umask is (002 on Debian and Ubuntu): see _set_mode.
    umask = os.umask(0o022)
    os.umask(umask | 0o022)
    # Only the pinned sources are used: no download-host overrides for Playwright and no pip settings
    # from this PC's environment.
    for n in list(os.environ):
        if n in ("PLAYWRIGHT_DOWNLOAD_HOST", "PLAYWRIGHT_CHROMIUM_DOWNLOAD_HOST", "PLAYWRIGHT_BROWSERS_PATH") or n.startswith("PIP_"):
            del os.environ[n]
    rc = 0
    try:
        rc = invoke_update() if OPTIONS.update else invoke_build()
    except BuildError as e:
        print()
        _say(str(e), "31")
        rc = 1
    except KeyboardInterrupt:
        print()
        _say("Stopped. Run the build again: it continues where it left off.", "31")
        rc = 130
    except Exception as e:  # anything unforeseen: say what and where, in one line each
        tb = e.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        print()
        _say(f"{type(e).__name__}: {e}", "31")
        note(f"(at line {tb.tb_lineno} of {os.path.basename(tb.tb_frame.f_code.co_filename)})")
        rc = 1
    finally:
        stop_keep_awake()
        os.umask(umask)
    return rc


if __name__ == "__main__":
    sys.exit(main())
