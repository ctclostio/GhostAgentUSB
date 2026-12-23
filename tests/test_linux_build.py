"""Tests for the Linux build (tools/build_ghostagent.py, tools/pins-linux.conf,
tools/requirements-linux.lock) and the four .sh launchers, that need no network beyond 127.0.0.1,
no GPU and no built stick.

The build script is imported, which defines its functions without running a build, and pointed at a
temporary folder tree. Downloads come from a small HTTP server in this process that serves made-up
archives. Nothing here runs llama.cpp or Chromium.

Meant to live in tests/ (it imports tests/helpers.py). Skipped on Windows, where
tests\\test_build_script.py covers the Windows build.
"""

import contextlib
import hashlib
import http.server
import importlib.util
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import unittest
import unittest.mock as mock
import zipfile
from pathlib import Path

from helpers import REPO, temp_dir

BUILD = REPO / "tools" / "build_ghostagent.py"
PINS = REPO / "tools" / "pins-linux.conf"
LOCK = REPO / "tools" / "requirements-linux.lock"
WINDOWS_LOCK = REPO / "tools" / "requirements.lock"
WINDOWS_BUILD = REPO / "tools" / "Build-GhostAgent.ps1"
LAUNCHERS = ("build-ghostagent.sh", "start-ghostagent.sh", "update-ghostagent.sh", "run-benchmark.sh")
NOT_WINDOWS = unittest.skipIf(os.name == "nt", "the Linux build; tests\\test_build_script.py covers Windows")


def load_build():
    """A fresh copy of the build script as a module (each test changes its folders and options)."""
    spec = importlib.util.spec_from_file_location("build_ghostagent_under_test", BUILD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def make_tar(path, members):
    """members: [(name, bytes or None for a folder, mode)] or (name, "->target") for a symbolic link."""
    with tarfile.open(path, "w:gz") as tar:
        for m in members:
            info = tarfile.TarInfo(m[0])
            if isinstance(m[1], str) and m[1].startswith("->"):
                info.type = tarfile.SYMTYPE
                info.linkname = m[1][2:]
                tar.addfile(info)
            elif m[1] is None:
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tar.addfile(info)
            else:
                info.size = len(m[1])
                info.mode = m[2]
                tar.addfile(info, io.BytesIO(m[1]))
    return Path(path).read_bytes()


class FileServer:
    """Serves {path: bytes} on 127.0.0.1 with Range support, and records each request."""

    def __init__(self, test, files, ranges=True):
        self.files = dict(files)
        self.requests = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                rng = self.headers.get("Range")
                outer.requests.append((self.path, rng))
                data = outer.files.get(self.path)
                if data is None:
                    self.send_error(404)
                    return
                start = 0
                m = re.match(r"bytes=(\d+)-$", rng or "")
                if m and ranges:
                    start = int(m.group(1))
                    if start >= len(data):
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(data)}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(data) - start))
                self.end_headers()
                self.wfile.write(data[start:])

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        test.addCleanup(self.httpd.server_close)
        test.addCleanup(self.httpd.shutdown)


class BuildCase(unittest.TestCase):
    """A build module pointed at an empty GhostAgent tree in a temporary folder, output captured."""

    def setUp(self):
        self.tmp = temp_dir(self)
        self.root = self.tmp / "stick"
        (self.root / "tools").mkdir(parents=True)
        (self.root / "GhostAgent").mkdir()
        self.b = load_build()
        self.b.set_root(self.root)
        self.b.CACHE = self.tmp / "cache"
        self.b.CACHE.mkdir()
        self.b.DOWNLOAD_PROTOCOLS = "=http,https"
        self.b.RETRY_WAIT = 0
        self.b.OPTIONS = self.b.parse_args([])
        self.lines = []
        self.b._say = lambda text, code=None: self.lines.append(text)

    def output(self):
        return "\n".join(self.lines)

    def pin(self, name, data, *urls):
        return {"name": name, "size": len(data), "sha256": sha256(data), "urls": list(urls)}


@NOT_WINDOWS
class PinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = load_build()
        cls.pins = cls.b.read_pins(PINS)

    def test_every_pin_has_size_sum_and_https_urls(self):
        self.assertGreater(len(self.pins), 20)
        for p in self.pins:
            self.assertGreater(p["size"], 0, p["name"])
            self.assertRegex(p["sha256"], r"^[0-9a-f]{64}$")
            for u in p["urls"]:
                self.assertTrue(u.startswith("https://"), u)
            if p["kind"] != "chromium-file":
                self.assertTrue(p["urls"], p["name"])

    def test_llama_default_tag_is_b12977_on_linux_and_windows_keeps_its_own(self):
        self.assertEqual(self.b.DEFAULT_LLAMA_TAG, "b12977")
        self.assertEqual(self.b.parse_args([]).llama_tag, "b12977")
        self.assertEqual(self.b.parse_args(["--llama-tag", "b11669"]).llama_tag, "b11669")  # still one option away
        self.assertEqual(self.b.llama_tags(self.pins), ["b11669", "b12359", "b12977"])
        # The Windows build is not touched by this: it stays on b11669 and does not know b12977.
        windows = WINDOWS_BUILD.read_text(encoding="ascii")
        self.assertIn("[string]$LlamaTag = 'b11669'", windows)
        self.assertNotIn("b12977", windows)

    def test_each_tag_has_the_four_backends(self):
        for tag in self.b.llama_tags(self.pins):
            for backend, count in (("cuda13", 2), ("cuda12", 2), ("vulkan", 1), ("cpu", 1)):
                items = self.b.find_pins(self.pins, "llama", f"{tag}/x64/{backend}")
                self.assertEqual(len(items), count, f"{tag} {backend}")
                for i in items:
                    self.assertIn(tag, i["name"])
                    self.assertTrue(i["urls"][0].endswith(f"/download/{tag}/{i['name']}"), i["urls"][0])
                if count == 2:
                    self.assertTrue(items[1]["name"].startswith("cudart-"))
        self.assertEqual(set(self.b.LLAMA_INSTALL_MB), set(self.b.LLAMA_BACKENDS))

    def test_python_pip_and_chromium_match_the_windows_build(self):
        ps1 = WINDOWS_BUILD.read_text(encoding="ascii")
        (py,) = self.b.find_pins(self.pins, "python", "*/x64")
        self.assertIn(f"$PythonVersion  = '{py['key'].split('/')[0]}'", ps1)
        self.assertIn(py["name"].replace("+", "%2B"), py["urls"][0])
        (pip,) = self.b.find_pins(self.pins, "pip", "*")
        self.assertIn(f"$PipWheel = '{pip['name']} {pip['size']} {pip['sha256']}'", ps1)
        self.assertIn(pip["urls"][0], ps1)
        (cr,) = self.b.find_pins(self.pins, "chromium", "*/*/x64")
        version, revision = cr["key"].split("/")[:2]
        self.assertIn(f"Revision  = '{revision}'", ps1)
        self.assertIn(f"Version   = '{version}'", ps1)
        self.assertEqual(len(cr["urls"]), 2)
        for u in cr["urls"]:
            self.assertIn(f"/{version}/linux64/chrome-linux64.zip", u)
        (chrome,) = self.b.find_pins(self.pins, "chromium-file", f"{version}/{revision}/x64")
        self.assertEqual(chrome["name"], "chrome-linux64/chrome")

    def test_chromium_pin_is_the_one_the_installed_playwright_expects(self):
        spec = importlib.util.find_spec("playwright")
        if spec is None:
            self.skipTest("no Playwright in this Python")
        bj = Path(spec.origin).parent / "driver" / "package" / "browsers.json"
        expected = next(x for x in json.loads(bj.read_text(encoding="utf-8"))["browsers"] if x["name"] == "chromium")
        (cr,) = self.b.find_pins(self.pins, "chromium", "*/*/x64")
        self.assertEqual(cr["key"].split("/")[:2], [str(expected["browserVersion"]), str(expected["revision"])])

    def test_linux_lock_is_fully_hashed_and_pins_the_windows_versions(self):
        def reqs(path):
            lines = path.read_text(encoding="ascii").splitlines()
            names = [l.split()[0] for l in lines if l and not l.startswith((" ", "#"))]
            hashes = [l.strip() for l in lines if l.strip().startswith("--hash=sha256:")]
            return names, hashes
        names, hashes = reqs(LOCK)
        self.assertEqual(names, reqs(WINDOWS_LOCK)[0])
        self.assertEqual(len(hashes), 2 * len(names))
        for h in hashes:
            self.assertRegex(h, r"^--hash=sha256:[0-9a-f]{64}( \\)?$")
        self.assertFalse(set(hashes) & set(reqs(WINDOWS_LOCK)[1]), "a Linux wheel cannot have a Windows wheel's hash")

    def test_a_malformed_pin_line_is_refused(self):
        bad = temp_dir(self) / "pins.conf"
        bad.write_text("llama b1/x64/cpu a.tar.gz notanumber abc https://x\n", encoding="ascii")
        with self.assertRaises(self.b.BuildError):
            self.b.read_pins(bad)


@NOT_WINDOWS
class DownloadTests(BuildCase):
    def test_download_resumes_from_the_bytes_on_disk(self):
        data = os.urandom(300000)
        srv = FileServer(self, {"/a.bin": data})
        item = self.pin("a.bin", data, srv.base + "/a.bin")
        dest = self.b.CACHE / "a.bin"
        Path(str(dest) + ".part").write_bytes(data[:100000])
        self.b.get_download(item, dest)
        self.assertEqual(dest.read_bytes(), data)
        self.assertFalse(Path(str(dest) + ".part").exists())
        self.assertEqual(srv.requests, [("/a.bin", "bytes=100000-")])
        self.assertIn("resuming a.bin", self.output())
        # A second call finds the checked file and asks the server nothing.
        self.b.get_download(item, dest)
        self.assertEqual(len(srv.requests), 1)
        self.assertIn("a.bin: already downloaded", self.output())

    def test_a_partial_file_from_elsewhere_is_started_again(self):
        data = b"x" * 5000
        srv = FileServer(self, {"/a.bin": data})
        dest = self.b.CACHE / "a.bin"
        Path(str(dest) + ".part").write_bytes(b"y" * 5000 + b"more")  # longer than the pinned file
        self.b.get_download(self.pin("a.bin", data, srv.base + "/a.bin"), dest)
        self.assertEqual(dest.read_bytes(), data)

    def test_a_file_that_differs_from_its_pin_is_deleted_and_stops_the_build(self):
        srv = FileServer(self, {"/a.bin": b"tampered"})
        item = self.pin("a.bin", b"original", srv.base + "/a.bin")
        dest = self.b.CACHE / "a.bin"
        with self.assertRaises(self.b.BuildError) as cm:
            self.b.get_download(item, dest)
        self.assertIn("differs from the pinned version", str(cm.exception))
        self.assertIn(sha256(b"tampered"), str(cm.exception))
        self.assertEqual(list(self.b.CACHE.iterdir()), [])

    def test_a_stalled_download_keeps_what_it_fetched(self):
        # curl's own --retry empties the file again after a stall and starts over, so 15 GB of a
        # model could be lost at once. The build's loop resumes from the bytes on disk instead.
        data = os.urandom(600000)
        released = threading.Event()
        self.addCleanup(released.set)

        srv = FileServer(self, {"/a.bin": data})
        plain = srv.httpd.RequestHandlerClass.do_GET

        def do_GET(handler):
            if handler.headers.get("Range"):
                return plain(handler)
            srv.requests.append((handler.path, None))
            handler.send_response(200)
            handler.send_header("Content-Length", str(len(data)))
            handler.end_headers()
            handler.wfile.write(data[:200000])
            handler.wfile.flush()
            released.wait(30)

        srv.httpd.RequestHandlerClass.do_GET = do_GET
        # The build's own curl arguments, with a stall noticed after 1 second instead of 60.
        curl = self.tmp / "curl"
        curl.write_text('#!/bin/sh\nfor a do shift; [ "$a" = 60 ] && a=1; set -- "$@" "$a"; done\n'
                        f'exec "{shutil.which("curl")}" "$@"\n', encoding="ascii")
        curl.chmod(0o755)
        self.b.CURL = str(curl)
        dest = self.b.CACHE / "a.bin"
        self.b.get_download(self.pin("a.bin", data, srv.base + "/a.bin"), dest)
        self.assertEqual(dest.read_bytes(), data)
        self.assertEqual(srv.requests, [("/a.bin", None), ("/a.bin", "bytes=200000-")])
        self.assertNotIn("'--retry'", WINDOWS_BUILD.read_text(encoding="ascii"))

    def test_second_mirror_is_tried_after_a_404(self):
        data = b"mirror data"
        srv = FileServer(self, {"/good/a.bin": data})
        dest = self.b.CACHE / "a.bin"
        self.b.get_download(self.pin("a.bin", data, srv.base + "/gone/a.bin", srv.base + "/good/a.bin"), dest)
        self.assertEqual(dest.read_bytes(), data)
        self.assertEqual([r[0] for r in srv.requests], ["/gone/a.bin", "/good/a.bin"])
        with self.assertRaises(self.b.BuildError) as cm:
            self.b.resumable_download([srv.base + "/gone/b.bin"], self.b.CACHE / "b.part", 5, "b.bin")
        self.assertIn("HTTP 404", str(cm.exception))

    def test_only_https_is_allowed_by_default(self):
        self.assertEqual(load_build().DOWNLOAD_PROTOCOLS, "=https")
        srv = FileServer(self, {"/a.bin": b"data"})
        self.b.DOWNLOAD_PROTOCOLS = "=https"
        with self.assertRaises(self.b.BuildError):
            self.b.resumable_download([srv.base + "/a.bin"], self.b.CACHE / "a.part", 4, "a.bin")
        self.assertEqual(srv.requests, [])


def llama_archive(path, tag="b1"):
    top = f"llama-{tag}/"
    elf = b"\x7fELF" + b"\0" * 60
    return make_tar(path, [
        (top, None),
        # Links come before their targets, as in the real archives.
        (top + "libllama.so", "->libllama.so.0"),
        (top + "libllama.so.0", "->libllama.so.0.7.0"),
        (top + "libllama.so.0.7.0", elf + b"llama", 0o755),
        (top + "libggml-cpu-haswell.so", elf + b"cpu", 0o755),
        (top + "libllama-server-impl.so", elf + b"impl", 0o755),
        (top + "libllama-bench-impl.so", elf + b"bench", 0o755),
        (top + "llama-server", elf + b"server", 0o755),
        (top + "llama-cli", elf + b"cli", 0o755),
        (top + "ggml-rpc-server", elf + b"rpc", 0o755),
        (top + "LICENSE", b"MIT", 0o644),
    ])


@NOT_WINDOWS
class UnpackTests(BuildCase):
    def test_tar_links_become_plain_files_under_the_name_programs_ask_for(self):
        archive = self.tmp / "llama.tar.gz"
        llama_archive(archive)
        out = self.tmp / "out"
        links = self.b.unpack_tar(archive, out, strip=1)
        self.assertEqual(links, {"libllama.so": "libllama.so.0", "libllama.so.0": "libllama.so.0.7.0"})
        self.b.remove_unused_tools(out)
        self.assertEqual(self.b.materialise_links(out, links), ["libllama.so.0"])
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["LICENSE", "libggml-cpu-haswell.so", "libllama-server-impl.so", "libllama.so.0", "llama-server"])
        self.assertTrue((out / "libllama.so.0").read_bytes().endswith(b"llama"))
        self.assertFalse([p for p in out.rglob("*") if p.is_symlink()])
        self.assertTrue(os.access(out / "llama-server", os.X_OK))
        self.assertFalse(os.access(out / "LICENSE", os.X_OK))

    def test_archive_without_the_expected_top_folder_is_refused(self):
        archive = self.tmp / "flat.tar.gz"
        make_tar(archive, [("llama-server", b"x", 0o755)])
        with self.assertRaises(self.b.BuildError) as cm:
            self.b.unpack_tar(archive, self.tmp / "out", strip=1)
        self.assertIn("folder layout", str(cm.exception))

    def test_a_path_that_leaves_the_folder_is_refused(self):
        archive = self.tmp / "evil.tar.gz"
        make_tar(archive, [("top/../../escape.txt", b"x", 0o644)])
        with self.assertRaises(self.b.BuildError):
            self.b.unpack_tar(archive, self.tmp / "out" / "deep", strip=0)
        self.assertFalse((self.tmp / "escape.txt").exists())
        z = self.tmp / "evil.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("../escape.txt", "x")
        with self.assertRaises(self.b.BuildError):
            self.b.unpack_zip(z, self.tmp / "out2")
        self.assertFalse((self.tmp / "escape.txt").exists())

    def test_zip_keeps_the_program_mark(self):
        z = self.tmp / "chrome.zip"
        with zipfile.ZipFile(z, "w") as zf:
            for name, mode in (("chrome-linux64/chrome", 0o755), ("chrome-linux64/icudtl.dat", 0o644), ("chrome-linux64/secret", 0o600)):
                info = zipfile.ZipInfo(name)
                info.external_attr = (stat.S_IFREG | mode) << 16
                zf.writestr(info, b"data")
            link = zipfile.ZipInfo("chrome-linux64/link")
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(link, "chrome")
        out = self.tmp / "out"
        links = self.b.expand_to(z, out)
        self.assertEqual(links, {"chrome-linux64/link": "chrome"})
        self.assertFalse(os.path.lexists(out / "chrome-linux64" / "link"))
        mode = lambda n: stat.S_IMODE((out / "chrome-linux64" / n).stat().st_mode)
        self.assertEqual(mode("chrome") & 0o111, 0o111 & ~_umask())
        self.assertEqual(mode("icudtl.dat") & 0o111, 0)
        self.assertEqual(mode("secret"), 0o600)

    def test_the_smoke_tests_browser_leaves_nothing_among_the_accounts_settings(self):
        # Chromium's crash-report folder, ~/.config/google-chrome-for-testing, would stay on the PC
        # that built the stick. The smoke test names another place for it and removes that.
        crashes = self.tmp / "crashes"
        env = self.b.smoke_env(crashes)
        self.assertEqual(env["BREAKPAD_DUMP_LOCATION"], str(crashes))
        self.assertEqual(env["PLAYWRIGHT_BROWSERS_PATH"], str(self.b.LINUX / "browsers"))
        py = REPO / "GhostAgent" / "linux" / "python" / "bin" / "python3.14"
        browsers = REPO / "GhostAgent" / "linux" / "browsers"
        if not os.access(py, os.X_OK) or not any(browsers.glob("chromium-*")):
            self.skipTest("the Linux build's Python and Chromium are not installed")
        home = self.tmp / "home"
        home.mkdir()
        smoke = self.tmp / "smoke_test.py"
        smoke.write_text(self.b.SMOKE_SCRIPT, encoding="ascii")
        env.update(HOME=str(home), XDG_CONFIG_HOME="", PLAYWRIGHT_BROWSERS_PATH=str(browsers))
        r = subprocess.run([str(py), "-I", "-B", str(smoke), "--browser"], env=env, capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertRegex(r.stdout, r"chromium \S+ sandbox (on|off)")
        self.assertFalse((home / ".config" / "google-chrome-for-testing").exists())
        self.assertTrue(crashes.is_dir())  # where the browser put it instead; smoke_test removes it

    def test_nothing_unpacked_or_copied_is_writable_by_others(self):
        # python-build-standalone packs every file writable by its group; on a stick that would let
        # another account on any PC change the programs. The program mark and the read marks stay.
        archive = self.tmp / "python.tar.gz"
        make_tar(archive, [("top/bin/python3.14", b"py", 0o775), ("top/lib/os.py", b"os", 0o664),
                           ("top/lib/open.py", b"x", 0o666), ("top/bin/tool", b"x", 0o777), ("top/private", b"x", 0o400)])
        z = self.tmp / "chrome.zip"
        with zipfile.ZipFile(z, "w") as zf:
            for name, mode in (("top/chrome", 0o775), ("top/icudtl.dat", 0o666)):
                info = zipfile.ZipInfo(name)
                info.external_attr = (stat.S_IFREG | mode) << 16
                zf.writestr(info, b"data")
        mode = lambda path: stat.S_IMODE(path.stat().st_mode)
        old = os.umask(0)
        try:
            self.b.unpack_tar(archive, self.tmp / "t", strip=1)
            self.b.unpack_zip(z, self.tmp / "z", strip=1)
            source = self.tmp / "new" / "start-ghostagent.sh"
            source.parent.mkdir()
            source.write_text("#!/bin/sh\n", encoding="ascii")
            os.chmod(source, 0o775)  # as in a git clone made with umask 002
            self.b._replace_file(source, self.tmp / "stick" / "start-ghostagent.sh")
        finally:
            os.umask(old)
        self.assertEqual({p.name: oct(mode(p)) for p in (self.tmp / "t").rglob("*") if p.is_file()},
                         {"python3.14": "0o755", "os.py": "0o644", "open.py": "0o644", "tool": "0o755", "private": "0o600"})
        self.assertEqual({p.name: oct(mode(p)) for p in (self.tmp / "z").iterdir()}, {"chrome": "0o755", "icudtl.dat": "0o644"})
        self.assertEqual(mode(self.tmp / "stick" / "start-ghostagent.sh"), 0o755)
        self.assertEqual(mode(source), 0o775)  # the source is left as it is

    def test_the_build_makes_nothing_writable_by_others_under_a_loose_umask(self):
        seen = []
        old = os.umask(0o002)
        try:
            with mock.patch.object(self.b, "invoke_build", lambda: seen.append(os.umask(0o077)) or 0):
                self.assertEqual(self.b.main(["--dry-run"]), 0)
            after = os.umask(old)
        finally:
            os.umask(old)
        self.assertEqual(seen, [0o022])
        self.assertEqual(after, 0o002)  # the caller's own is put back

    def test_python_is_pruned_and_its_links_left_out(self):
        archive = self.tmp / "python.tar.gz"
        top = "python/"
        make_tar(archive, [
            (top + "bin/python3.14", b"py", 0o755), (top + "bin/python3", "->python3.14"), (top + "bin/pip3", b"pip", 0o755),
            (top + "lib/libpython3.14.so.1.0", b"lib", 0o755), (top + "lib/libpython3.14.so", "->libpython3.14.so.1.0"),
            (top + "lib/python3.14/os.py", b"os", 0o644), (top + "lib/python3.14/idlelib/x.py", b"x", 0o644),
            (top + "lib/python3.14/site-packages/pip/__init__.py", b"x", 0o644),
            (top + "share/terminfo/a/ansi", b"x", 0o644), (top + "share/terminfo/a/alias", "->ansi"),
            (top + "include/python3.14/Python.h", b"x", 0o644),
        ])
        out = self.tmp / "python"
        self.b.unpack_tar(archive, out, strip=1)
        self.b.prune_python(out)
        left = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
        self.assertEqual(left, ["bin/python3.14", "lib/python3.14/os.py"])
        self.assertTrue((out / "lib" / "python3.14" / "site-packages").is_dir())
        self.assertFalse([p for p in out.rglob("*") if p.is_symlink()])


def _umask():
    mask = os.umask(0)
    os.umask(mask)
    return mask


@NOT_WINDOWS
class ComponentTests(BuildCase):
    def install(self, data, stamp, name="llama-b1-bin-ubuntu-x64.tar.gz"):
        srv = FileServer(self, {"/" + name: data})
        folder = self.b.LINUX / "bin" / "cpu"

        def finish(tmp, links):
            self.b.remove_unused_tools(tmp)
            self.b.materialise_links(tmp, links)
        self.b.install_component(folder, [self.pin(name, data, f"{srv.base}/{name}")], stamp, finish, strip=1)
        return folder

    def test_component_is_stamped_and_swapped_in_whole(self):
        data = llama_archive(self.tmp / "a.tar.gz")
        stamp = "llama.cpp b1 linux-x64 cpu\ntools pruned\na.tar.gz " + sha256(data)
        self.assertFalse(self.b.test_stamp(self.b.LINUX / "bin" / "cpu", stamp))
        folder = self.install(data, stamp)
        self.assertTrue(self.b.test_stamp(folder, stamp))
        self.assertEqual((folder / ".component").read_text(encoding="ascii").splitlines()[0], "llama.cpp b1 linux-x64 cpu")
        self.assertFalse(self.b.test_stamp(folder, stamp.replace("b1", "b2")))
        self.assertTrue((folder / "llama-server").is_file())
        # A file an older version left behind is gone after the next install, and nothing else stays.
        (folder / "leftover.so").write_bytes(b"old")
        self.install(data, stamp + "\nnewer")
        self.assertFalse((folder / "leftover.so").exists())
        self.assertEqual(sorted(p.name for p in folder.parent.iterdir()), ["cpu"])
        self.b.clear_stamp(folder)
        self.assertFalse(self.b.test_stamp(folder, stamp + "\nnewer"))

    def test_failed_install_leaves_the_old_component(self):
        data = llama_archive(self.tmp / "a.tar.gz")
        folder = self.install(data, "one")
        srv = FileServer(self, {"/bad.tar.gz": b"not an archive"})
        with self.assertRaises(self.b.BuildError):
            self.b.install_component(folder, [self.pin("bad.tar.gz", b"not an archive", srv.base + "/bad.tar.gz")], "two")
        self.assertTrue(self.b.test_stamp(folder, "one"))
        self.assertTrue((folder / "llama-server").is_file())


@NOT_WINDOWS
class ModelTests(BuildCase):
    def setUp(self):
        super().setUp()
        self.models = self.b.GHOST / "models"
        self.models.mkdir()
        self.b.OPTIONS = self.b.parse_args(["--no-staging"])

    def test_verified_record_is_the_one_the_agent_reads(self):
        try:
            from ghostagent import modelcopy
        except Exception as e:  # the agent is not importable in this tree
            self.skipTest(f"cannot import the agent's modelcopy: {e}")
        f = self.models / "m.gguf"
        f.write_bytes(b"model")
        pin = self.pin("m.gguf", b"model")
        self.b.write_verified(f, pin)
        rec = modelcopy.read_verified(self.models)["m.gguf"]
        st = f.stat()
        self.assertEqual(rec, {"name": "m.gguf", "size": 5, "mtime": st.st_mtime_ns / 1e9, "mtime_ns": st.st_mtime_ns,
                               "sha256": pin["sha256"]})
        self.assertTrue(self.b.test_verified(f, pin))
        # And the other way round: a record the agent wrote is accepted by the build.
        g = self.models / "g.gguf"
        g.write_bytes(b"other")
        modelcopy.write_verified(self.models, g, sha256(b"other"))
        self.assertTrue(self.b.test_verified(g, self.pin("g.gguf", b"other")))
        self.assertTrue(self.b.test_verified(f, pin), "the agent's write keeps the build's record")
        # A changed file is no longer trusted.
        f.write_bytes(b"MODEL")
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
        self.assertFalse(self.b.test_verified(f, pin))

    def test_model_is_downloaded_checked_and_then_left_alone(self):
        data = os.urandom(50000)
        srv = FileServer(self, {"/m.gguf": data})
        pin = self.pin("m.gguf", data, srv.base + "/m.gguf")
        (self.models / "m.gguf.part").write_bytes(data[:20000])
        self.b.install_model_file(pin, self.models, [])
        self.assertEqual((self.models / "m.gguf").read_bytes(), data)
        self.assertEqual(srv.requests, [("/m.gguf", "bytes=20000-")])
        self.assertIn("m.gguf", self.b.read_verified(self.models))
        self.b.install_model_file(pin, self.models, [])
        self.assertEqual(len(srv.requests), 1)
        self.assertIn("m.gguf: checked earlier, unchanged", self.output())

    def test_model_from_is_hard_linked_on_the_same_drive(self):
        data = b"weights" * 100
        old = self.tmp / "old-models"
        old.mkdir()
        (old / "m.gguf").write_bytes(data)
        self.b._MODEL_FROM_DIR = old
        self.b.install_model_file(self.pin("m.gguf", data), self.models, [old])
        self.assertTrue(os.path.samefile(old / "m.gguf", self.models / "m.gguf"))
        self.assertIn("hard-linked", self.output())
        # A damaged copy named with --model-from stops the build and is not left on the stick.
        (old / "bad.gguf").write_bytes(b"x" * 7)
        with self.assertRaises(self.b.BuildError):
            self.b.install_model_file(self.pin("bad.gguf", b"y" * 7), self.models, [old])
        self.assertFalse((self.models / "bad.gguf").exists())
        self.assertTrue((old / "bad.gguf").exists())

    def test_model_from_follows_a_symbolic_link(self):
        data = b"weights" * 100
        store, old = self.tmp / "store", self.tmp / "old-models"
        store.mkdir()
        old.mkdir()
        (store / "m.bin").write_bytes(data)
        (old / "m.gguf").symlink_to("../store/m.bin")
        self.b._MODEL_FROM_DIR = old
        dest = self.models / "m.gguf"
        for options in ([], ["--move-model"]):
            with self.subTest(options=options):
                self.b.OPTIONS = self.b.parse_args(["--no-staging", *options])
                self.b.install_model_file(self.pin("m.gguf", data), self.models, [old])
                self.assertFalse(dest.is_symlink())
                self.assertEqual(dest.read_bytes(), data)
                self.assertEqual((old / "m.gguf").read_bytes(), data)
                dest.unlink()

    def test_model_from_takes_the_place_of_an_unfinished_download(self):
        data = b"weights" * 100
        old = self.tmp / "old-models"
        old.mkdir()
        (old / "m.gguf").write_bytes(data)
        part = self.models / "m.gguf.part"
        part.write_bytes(data[:300])
        self.b._MODEL_FROM_DIR = old
        with mock.patch.object(self.b, "same_volume", return_value=False):
            self.b.install_model_file(self.pin("m.gguf", data), self.models, [old])
        self.assertEqual((self.models / "m.gguf").read_bytes(), data)
        self.assertFalse(part.exists(), "nothing would ever continue or delete it")

    def test_a_copied_model_needs_its_whole_size_free(self):
        # The .part file of an earlier download only saves room when that download goes on.
        for name in ("profiles.json", "pins-linux.conf", "requirements-linux.lock"):
            shutil.copy(REPO / "tools" / name, self.root / "tools" / name)
        profile = json.loads((REPO / "tools" / "profiles.json").read_text(encoding="utf-8"))["profiles"]["fast"]
        old = self.tmp / "old-models"
        old.mkdir()
        for f in (profile["model"], profile["mmproj"]):
            with open(old / f["name"], "wb") as fh:
                fh.truncate(f["size"])  # sparse: it takes no room

        def to_add(*args):
            self.lines.clear()
            self.b.OPTIONS = self.b.parse_args(["--dry-run", "--arch", "x64", *args])
            with mock.patch.object(self.b, "same_volume", return_value=False), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self.b.invoke_build(), 0)
            return re.search(r"about (\S+ \S+) to add on the target drive", self.output()).group(1)

        download, copy = to_add(), to_add("--model-from", str(old))
        with open(self.models / (profile["model"]["name"] + ".part"), "wb") as fh:
            fh.truncate(10_000_000_000)
        self.assertNotEqual(to_add(), download)
        self.assertEqual(to_add("--model-from", str(old)), copy)

    def test_stale_model_files(self):
        for n in ("a.gguf", "a.gguf.part", "old.gguf", "old.gguf.part", "notes.txt"):
            (self.models / n).write_bytes(b"x")
        self.assertEqual([f.name for f in self.b.stale_model_files(self.models, {"a.gguf"})], ["old.gguf", "old.gguf.part"])

    def test_fat_is_refused_for_models(self):
        with self.assertRaises(self.b.BuildError) as cm:
            self.b.assert_large_file_support({"root": "/media/stick", "fs": "vfat"}, 21297870912, "The model")
        self.assertIn("/media/stick is formatted FAT", str(cm.exception))
        self.assertIn("21.3 GB", str(cm.exception))
        self.b.assert_large_file_support({"root": "/media/stick", "fs": "exfat"}, 21297870912, "The model")
        self.b.assert_large_file_support(None, 21297870912, "The model")


@NOT_WINDOWS
class SmallPartsTests(BuildCase):
    def test_sizes(self):
        self.assertEqual(self.b.format_size(300000), "300 KB")
        self.assertEqual(self.b.format_size(1), "1 KB")
        self.assertEqual(self.b.format_size(21297870912), "21.3 GB")

    def test_help_flags_are_case_sensitive(self):
        known = self.b.help_flags(["-C,    --cpu-mask M          CPU affinity mask", "-t,    --threads N           threads (default: -1)",
                                   "usage: llama-server -c 4096"])
        self.assertNotIn("-c", known)
        self.assertIn("-C", known)
        self.assertIn("-t", known)
        self.assertIn("--cpu-mask", known)

    def test_missing_library_and_system_version(self):
        self.assertEqual(self.b.missing_library(
            ["./llama-server: error while loading shared libraries: libgomp.so.1: cannot open shared object file: No such file or directory"]),
            "libgomp.so.1")
        self.assertEqual(self.b.missing_library(
            ["./llama-server: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.38' not found (required by ./libggml-cuda.so)"]),
            "GLIBC_2.38")
        self.assertIsNone(self.b.missing_library(["version: 11669 (abc)"]))

    def test_optional_flag_notes(self):
        notes = self.b.optional_flag_notes("linux/bin/cpu", ["--cache-ram", "--no-webui"], ["--no-webui"])
        self.assertEqual([k for k, _ in notes], ["note", "warn"])
        self.assertIn("locked down less tightly", notes[1][1])

    def test_volume_is_the_longest_mount_point(self):
        info = self.tmp / "mountinfo"
        inside = self.tmp / "my stick" / "GhostAgent"
        inside.mkdir(parents=True)
        mount = str(self.tmp / "my stick").replace(" ", "\\040")
        info.write_text("22 1 0:20 / / rw,relatime shared:1 - ext4 /dev/sda1 rw\n"
                        f"99 22 8:17 / {mount} rw,nosuid - exfat /dev/sdb1 rw\n", encoding="utf-8")
        vol = self.b.volume_info(inside / "not-there-yet", mountinfo=info)
        self.assertEqual((vol["root"], vol["fs"]), (str(self.tmp / "my stick"), "exfat"))
        self.assertGreater(vol["free"], 0)
        self.assertTrue(self.b.same_volume(inside, self.tmp))

    def test_two_btrfs_subvolumes_are_one_disk_but_two_volumes(self):
        # /home and /var on Fedora or openSUSE: different device numbers, one partition behind both.
        vols = {"/home/u/.local/share/GhostAgent/models": dict(root="/home", fs="btrfs", free=10**12, id=57, source="/dev/sdx2"),
                "/var/GhostAgent/models": dict(root="/var", fs="btrfs", free=10**12, id=61, source="/dev/sdx2"),
                "/mnt/stick/GhostAgent/models": dict(root="/mnt/stick", fs="btrfs", free=10**12, id=70, source="/dev/sdy1"),
                "/tmp/a": dict(root="/tmp", fs="tmpfs", free=1, id=40, source="tmpfs"),
                "/run/b": dict(root="/run", fs="tmpfs", free=1, id=41, source="tmpfs"),
                "/gone": None}
        self.b.volume_info = lambda path, mountinfo=None: vols[str(path)]
        home, var, stick = list(vols)[:3]
        self.assertTrue(self.b.same_disk(home, var))
        self.assertFalse(self.b.same_volume(home, var))  # no hard link from one to the other
        self.assertFalse(self.b.same_disk(home, stick))
        self.assertFalse(self.b.same_disk("/tmp/a", "/run/b"))  # a name that is no device says nothing
        self.assertTrue(self.b.same_disk("/tmp/a", "/tmp/a"))
        self.assertFalse(self.b.same_disk(home, "/gone"))
        # So a model for a folder on the same disk is not downloaded to "this PC's disk" first and
        # then copied: that would leave a second copy of 21 GB on the very same disk.
        self.b.pc_data_dir = lambda: Path(home).parent
        made = []
        real_mkdir = Path.mkdir
        Path.mkdir = lambda self, *a, **kw: made.append(self)
        try:
            self.assertIsNone(self.b.stage_dir(Path(var), 10**9, "m.gguf"))
            self.assertEqual(self.b.stage_dir(Path(stick), 10**9, "m.gguf"), Path(home))
        finally:
            Path.mkdir = real_mkdir
        self.assertIn("this PC's own disk", self.b.model_dest_note(Path(var)))
        self.assertIn("staged in", self.b.model_dest_note(Path(stick)))

    def test_cache_and_data_folders_follow_xdg(self):
        saved = {k: os.environ.get(k) for k in ("XDG_CACHE_HOME", "XDG_DATA_HOME")}
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v) for k, v in saved.items()])
        os.environ["XDG_CACHE_HOME"] = "/somewhere/cache"
        os.environ["XDG_DATA_HOME"] = "relative/ignored"
        self.assertEqual(self.b.cache_dir(), Path("/somewhere/cache/GhostAgent-build"))
        self.assertEqual(self.b.pc_data_dir(), Path.home() / ".local" / "share" / "GhostAgent")

    def test_nvidia_mismatch(self):
        sysfs = self.tmp / "sys"
        (sysfs / "module" / "nvidia").mkdir(parents=True)
        (sysfs / "module" / "nvidia" / "version").write_text("620.73.04\n", encoding="ascii")
        libs = self.tmp / "lib"
        libs.mkdir()
        (libs / "libnvidia-ml.so.620.85.02").write_bytes(b"")
        self.assertEqual(self.b.nvidia_mismatch(sysfs, [libs]), ("620.73.04", "620.85.02"))
        (libs / "libnvidia-ml.so.620.73.04").write_bytes(b"")
        self.assertIsNone(self.b.nvidia_mismatch(sysfs, [libs]))
        self.assertIsNone(self.b.nvidia_mismatch(self.tmp / "no-sys", [libs]))


@NOT_WINDOWS
class DryRunTests(unittest.TestCase):
    def run_build(self, *args):
        env = dict(os.environ, XDG_CACHE_HOME=str(temp_dir(self)), NO_COLOR="1")
        return subprocess.run([sys.executable, "-I", "-B", str(BUILD), *args], capture_output=True, text=True, env=env, timeout=120)

    def test_dry_run_lists_the_pinned_parts_and_changes_nothing(self):
        linux = REPO / "GhostAgent" / "linux"
        before = linux.exists()
        r = self.run_build("--dry-run", "--skip-model", "--llama-tag", "b12977", "--arch", "x64")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("Dry run: nothing is downloaded or changed", r.stdout)
        self.assertEqual(linux.exists(), before)
        if not before:  # nothing is installed yet, so every part is listed
            for name in ("llama-b12977-bin-ubuntu-cuda-13.5-x64.tar.gz", "cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz",
                         "llama-b12977-bin-ubuntu-vulkan-x64.tar.gz", "llama-b12977-bin-ubuntu-x64.tar.gz",
                         "install_only_stripped.tar.gz", "pip-26.3-py3-none-any.whl", "chrome-linux64-158.0.8127.18.zip"):
                self.assertIn(name, r.stdout)
            self.assertIn("into:   linux/bin/cuda13", r.stdout)
        self.assertNotIn(".gguf", r.stdout)
        self.assertIn("pip installs tools/requirements-linux.lock", r.stdout)

    def test_dry_run_lists_the_model_of_a_profile(self):
        r = self.run_build("--dry-run", "--profile", "fast")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        if not (REPO / "GhostAgent" / "models" / "Holo4-35B-A3B-Q4_K_M.gguf").exists():
            self.assertIn("Holo4-35B-A3B-Q4_K_M.gguf  (21.3 GB)", r.stdout)

    def test_unknown_profile_and_arm64_are_refused_plainly(self):
        r = self.run_build("--dry-run", "--profile", "nope")
        self.assertEqual(r.returncode, 1)
        self.assertIn("Unknown profile 'nope'. Choose one of: fast, fast-q8, accurate, all.", r.stdout)
        r = self.run_build("--dry-run", "--arch", "arm64")
        self.assertEqual(r.returncode, 1)
        self.assertIn("does not support ARM64 Linux yet", r.stdout)
        self.assertNotIn("Traceback", r.stdout + r.stderr)

    def test_options_mirror_the_windows_build(self):
        ps1 = WINDOWS_BUILD.read_text(encoding="ascii")
        params = re.findall(r"^\s+\[(?:string|switch)\]\$(\w+)", ps1.split("param(", 1)[1].split("\n)", 1)[0], re.M)
        want = {re.sub(r"(?<!^)(?=[A-Z])", "-", p).lower() for p in params}
        want = {("profile" if w == "model-profile" else w) for w in want}
        b = load_build()
        have = {k.replace("_", "-") for k in vars(b.parse_args([]))}
        self.assertEqual(have, want)


@NOT_WINDOWS
class PlanTests(BuildCase):
    def test_a_new_python_brings_its_packages_along(self):
        # They are installed inside the Python folder, which is replaced as a whole.
        for name in ("profiles.json", "pins-linux.conf", "requirements-linux.lock"):
            shutil.copy(REPO / "tools" / name, self.root / "tools" / name)
        lock = [x.strip() for x in LOCK.read_text(encoding="ascii").splitlines() if x.strip() and not x.startswith("#")]
        site = self.b.site_packages()
        site.mkdir(parents=True)
        self.b.write_stamp(site, "packages linux-x64\n" + "\n".join(lock))
        self.b.write_stamp(self.b.LINUX / "python", "python 3.14.0 linux-x64")
        self.b.OPTIONS = self.b.parse_args(["--dry-run", "--skip-model", "--arch", "x64"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(self.b.invoke_build(), 0)
        self.assertIn("install_only_stripped.tar.gz", out.getvalue())
        self.assertIn("pip-26.3-py3-none-any.whl", out.getvalue())


@NOT_WINDOWS
class UpdateTests(BuildCase):
    def make_source(self):
        src = self.tmp / "new" / "GhostAgentUSB-main"
        files = {
            "VERSION": "9.9.9\n", "start-ghostagent.sh": "#!/bin/sh\necho new\n", "tools/build_ghostagent.py": "# new\n",
            "GhostAgent/agent/ghost_agent.py": "# new agent\n", "GhostAgent/agent/ghostagent/__init__.py": "# new\n",
            "GhostAgent/agent/ghostagent/kept.py": "# new\n", "GhostAgent/settings.json": '{"from": "update"}',
            "GhostAgent/settings.default.json": "{}", "GhostAgent/browser-profile-linux/Cookies": "theirs",
            "GhostAgent/downloads/x.bin": "theirs", "GhostAgent/logs/a.log": "theirs", ".git/config": "theirs",
            "tools/settings.json": "theirs",
        }
        for rel, text in files.items():
            (src / rel).parent.mkdir(parents=True, exist_ok=True)
            (src / rel).write_text(text, encoding="utf-8")
        os.chmod(src / "start-ghostagent.sh", 0o755)
        return src

    def make_installed(self):
        files = {
            "VERSION": "0.1.0\n", "GhostAgent/settings.json": '{"mine": true}', "GhostAgent/browser-profile-linux/Cookies": "mine",
            "GhostAgent/logs/a.log": "mine", "GhostAgent/downloads/x.bin": "mine", "GhostAgent/models/m.gguf": "weights",
            "GhostAgent/linux/bin/VERSION.txt": "b11669", "GhostAgent/agent/ghostagent/removed_module.py": "# old",
            "GhostAgent/agent/ghostagent/kept.py": "# old", "GhostAgent/agent/ghostagent/__pycache__/x.pyc": "old",
        }
        for rel, text in files.items():
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_text(text, encoding="utf-8")

    def check_updated(self):
        read = lambda rel: (self.root / rel).read_text(encoding="utf-8")
        self.assertEqual(read("VERSION"), "9.9.9\n")
        self.assertEqual(read("GhostAgent/settings.json"), '{"mine": true}')
        self.assertEqual(read("GhostAgent/browser-profile-linux/Cookies"), "mine")
        self.assertEqual(read("GhostAgent/logs/a.log"), "mine")
        self.assertEqual(read("GhostAgent/downloads/x.bin"), "mine")
        self.assertEqual(read("GhostAgent/models/m.gguf"), "weights")
        self.assertEqual(read("GhostAgent/linux/bin/VERSION.txt"), "b11669")
        self.assertEqual(read("GhostAgent/agent/ghostagent/kept.py"), "# new\n")
        self.assertFalse((self.root / "GhostAgent/agent/ghostagent/removed_module.py").exists())
        self.assertFalse((self.root / "GhostAgent/agent/ghostagent/__pycache__").exists())
        self.assertFalse((self.root / ".git").exists())
        self.assertFalse((self.root / "tools/settings.json").exists())
        self.assertTrue(os.access(self.root / "start-ghostagent.sh", os.X_OK))
        self.assertFalse(list(self.root.rglob("*.ghostagent-update")))

    def test_update_from_a_folder_keeps_the_users_files(self):
        self.make_installed()
        self.b.OPTIONS = self.b.parse_args(["--update", "--update-from", str(self.make_source().parent)])
        self.assertEqual(self.b.invoke_update(), 0)
        self.check_updated()
        self.assertIn("version 0.1.0 -> 9.9.9", self.output())
        self.assertFalse((self.b.CACHE / "update").exists())

    def test_update_from_a_tarball_and_a_zip(self):
        src = self.make_source()
        tar = self.tmp / "update.tar.gz"
        with tarfile.open(tar, "w:gz") as t:
            t.add(src, arcname="ctclostio-GhostAgentUSB-abc123")
        z = Path(shutil.make_archive(str(self.tmp / "update"), "zip", src.parent))
        for archive in (tar, z):
            shutil.rmtree(self.root)
            (self.root / "GhostAgent").mkdir(parents=True)
            self.make_installed()
            self.b.OPTIONS = self.b.parse_args(["--update", "--update-from", str(archive)])
            self.assertEqual(self.b.invoke_update(), 0, archive.name)
            self.check_updated()

    def test_first_settings_file_comes_from_the_update(self):
        self.b.OPTIONS = self.b.parse_args(["--update", "--update-from", str(self.make_source())])
        self.b.invoke_update()
        self.assertEqual((self.root / "GhostAgent/settings.json").read_text(encoding="utf-8"), '{"from": "update"}')

    def test_update_without_the_linux_files_changes_nothing(self):
        self.make_installed()
        src = self.make_source()
        (src / "tools" / "build_ghostagent.py").unlink()
        (src / "tools" / "Build-GhostAgent.ps1").write_text("# windows only", encoding="utf-8")
        self.b.OPTIONS = self.b.parse_args(["--update", "--update-from", str(src)])
        with self.assertRaises(self.b.BuildError) as cm:
            self.b.invoke_update()
        self.assertIn("without the Linux files", str(cm.exception))
        self.assertEqual((self.root / "VERSION").read_text(encoding="utf-8"), "0.1.0\n")
        self.b.OPTIONS = self.b.parse_args(["--update", "--update-from", str(self.root)])
        (self.root / "tools" / "build_ghostagent.py").write_text("#", encoding="utf-8")
        (self.root / "GhostAgent" / "agent" / "ghost_agent.py").write_text("#", encoding="utf-8")
        with self.assertRaises(self.b.BuildError) as cm:
            self.b.invoke_update()
        self.assertIn("points at this folder itself", str(cm.exception))


@NOT_WINDOWS
class LauncherTests(unittest.TestCase):
    def test_launchers_parse_and_have_unix_line_endings(self):
        sh = shutil.which("sh")
        for name in LAUNCHERS:
            data = (REPO / name).read_bytes()
            self.assertTrue(data.startswith(b"#!/bin/sh\n"), name)
            self.assertNotIn(b"\r", data, name)
            self.assertTrue(data.endswith(b"\n"), name)
            data.decode("ascii")
            if sh:
                r = subprocess.run([sh, "-n", str(REPO / name)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"{name}: {r.stderr}")
        for name in ("tools/pins-linux.conf", "tools/requirements-linux.lock", "tools/build_ghostagent.py"):
            data = (REPO / name).read_bytes()
            self.assertNotIn(b"\r", data, name)
            data.decode("ascii")

    def test_git_keeps_them_that_way_and_ignores_the_linux_programs(self):
        attrs = (REPO / ".gitattributes").read_text(encoding="ascii").splitlines()
        for line in ("*.sh text eol=lf", "tools/pins-linux.conf text eol=lf", "tools/requirements-linux.lock text eol=lf",
                     "*.cmd text eol=crlf", "*.ps1 text eol=crlf"):
            self.assertIn(line, attrs)
        ignore = (REPO / ".gitignore").read_text(encoding="ascii").splitlines()
        for line in ("/GhostAgent/linux/", "/GhostAgent/browser-profile-linux*/", "/GhostAgent/bin/",
                     "/GhostAgent/browser-profile/", "/GhostAgent/browser-profile-edge/"):
            self.assertIn(line, ignore)
        # Every profile the agent makes on the drive on Linux holds sign-ins: the one for the drive's
        # own browser and the ones for an installed Edge or Chrome (browser.LINUX_INSTALLED_BROWSERS).
        if shutil.which("git") and (REPO / ".git").exists():
            for name in ("browser-profile-linux", "browser-profile-linux-edge", "browser-profile-linux-chrome"):
                r = subprocess.run(["git", "check-ignore", "-q", "--no-index", f"GhostAgent/{name}/Default/Cookies"],
                                   cwd=str(REPO))
                self.assertEqual(r.returncode, 0, name)
            r = subprocess.run(["git", "check-ignore", "-q", "--no-index", "GhostAgent/settings.default.json"], cwd=str(REPO))
            self.assertEqual(r.returncode, 1)

    def test_start_and_benchmark_say_what_is_missing(self):
        root = temp_dir(self)
        (root / "GhostAgent").mkdir()
        for name in ("start-ghostagent.sh", "run-benchmark.sh"):
            shutil.copy(REPO / name, root / name)
            r = subprocess.run(["sh", str(root / name), "--help"], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                               env=dict(os.environ, DISPLAY="", WAYLAND_DISPLAY=""))
            self.assertEqual(r.returncode, 1, name)
            self.assertIn("GhostAgent/linux/python/bin/python3.14", r.stdout)
            self.assertIn("run ./build-ghostagent.sh once first", r.stdout)

    def test_start_runs_the_agent_with_the_sticks_python_in_isolated_mode(self):
        root = temp_dir(self) / "my stick"
        fake = root / "GhostAgent" / "linux" / "python" / "bin" / "python3.14"
        fake.parent.mkdir(parents=True)
        fake.write_text('#!/bin/sh\nprintf "%s\\n" "cwd=$PWD" "pause=$GHOSTAGENT_PAUSE" "$@"\n', encoding="ascii")
        os.chmod(fake, 0o755)
        for name in ("start-ghostagent.sh", "run-benchmark.sh"):
            shutil.copy(REPO / name, root / name)
        r = subprocess.run(["sh", str(root / "start-ghostagent.sh"), "--task", "two words"], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL)
        self.assertEqual(r.stdout.splitlines(), [f"cwd={root / 'GhostAgent'}", "pause=", "-I",
                                                 str(root / "GhostAgent" / "agent" / "ghost_agent.py"), "--task", "two words"])
        r = subprocess.run(["sh", str(root / "run-benchmark.sh"), "--label", "x"], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, cwd="/")
        self.assertEqual(r.stdout.splitlines()[2:],
                         ["-I", "-B", str(root / "tools" / "bench" / "run_suite.py"), "--label", "x"])
        # A program that may not run (as on a noexec drive) is reported, not a shell error.
        os.chmod(fake, 0o644)
        if os.access(fake, os.X_OK):
            return  # root on some systems; nothing to tell apart
        r = subprocess.run(["sh", str(root / "start-ghostagent.sh"), "--task", "x"], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL)
        self.assertEqual(r.returncode, 1)
        self.assertIn("does not allow programs to run from this drive", r.stdout)

    def stick_with_stand_in_python(self, name="my stick"):
        root = temp_dir(self) / name
        fake = root / "GhostAgent" / "linux" / "python" / "bin" / "python3.14"
        fake.parent.mkdir(parents=True)
        fake.write_text('#!/bin/sh\nprintf "%s\\n" "cwd=$PWD" "pause=$GHOSTAGENT_PAUSE" "$@"\ncat\n', encoding="ascii")
        os.chmod(fake, 0o755)
        for name in ("start-ghostagent.sh", "run-benchmark.sh", "update-ghostagent.sh", "build-ghostagent.sh"):
            shutil.copy(REPO / name, root / name)
        return root

    def test_the_launchers_find_their_folder_when_started_through_a_link(self):
        # A shortcut on the desktop or in ~/bin: $0 is the link, and the GhostAgent folder is not next to it.
        root = self.stick_with_stand_in_python()
        (root / "tools").mkdir()
        (root / "tools" / "build_ghostagent.py").write_text("#", encoding="ascii")
        (root / "tools" / "pins-linux.conf").write_text("# no python pin\n", encoding="ascii")
        (root / "GhostAgent" / "linux" / "python" / ".component").write_text("python\n", encoding="ascii")
        elsewhere = temp_dir(self) / "my links"
        (elsewhere / "more").mkdir(parents=True)
        os.symlink(root / "start-ghostagent.sh", elsewhere / "ghostagent")
        os.symlink("ghostagent", elsewhere / "again")  # a link to the link, by a relative name
        os.symlink(os.path.relpath(root / "run-benchmark.sh", elsewhere / "more"), elsewhere / "more" / "bench")
        os.symlink(root / "build-ghostagent.sh", elsewhere / "build")
        expected = [f"cwd={root / 'GhostAgent'}", "pause=", "-I", str(root / "GhostAgent" / "agent" / "ghost_agent.py"),
                    "--task", "x"]
        for link, cwd in ((elsewhere / "ghostagent", "/"), (elsewhere / "again", "/"), (Path("again"), elsewhere),
                          (Path("./ghostagent"), elsewhere)):
            r = subprocess.run(["sh", str(link), "--task", "x"], capture_output=True, text=True,
                               stdin=subprocess.DEVNULL, cwd=str(cwd))
            self.assertEqual((r.returncode, r.stdout.splitlines()), (0, expected), f"{link} from {cwd}: {r.stdout}{r.stderr}")
        r = subprocess.run(["sh", "more/bench", "--label", "x"], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                           cwd=str(elsewhere))
        self.assertEqual(r.stdout.splitlines()[2:], ["-I", "-B", str(root / "tools" / "bench" / "run_suite.py"), "--label", "x"])
        # The build launcher runs the build script that is next to the real file, with the stick's Python.
        r = subprocess.run(["sh", str(elsewhere / "build"), "--dry-run"], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, env=dict(os.environ, XDG_CACHE_HOME=str(temp_dir(self))))
        self.assertNotIn("Cannot find", r.stdout)
        self.assertEqual(r.stdout.splitlines()[-4:], ["-I", "-B", str(root / "tools" / "build_ghostagent.py"), "--dry-run"])
        # The updater: its work is done by build-ghostagent.sh next to the real file.
        log = root / "calls.txt"
        (root / "build-ghostagent.sh").write_text(f'#!/bin/sh\necho "$*" >> "{log}"\n', encoding="ascii")
        os.symlink(root / "update-ghostagent.sh", elsewhere / "update")
        tmp = temp_dir(self)
        r = subprocess.run(["sh", str(elsewhere / "update")], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                           env=dict(os.environ, TMPDIR=str(tmp)))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(log.read_text(encoding="ascii").splitlines(), ["--update", "--offer-cleanup"])
        self.assertTrue((root / "update-ghostagent.sh").is_file() and not (root / "update-ghostagent.sh").is_symlink())

    def test_start_opens_a_terminal_only_for_a_double_click(self):
        root = self.stick_with_stand_in_python()
        seen = root / "terminal.txt"
        terminal = root / "bin" / "fake-terminal"
        terminal.parent.mkdir()
        terminal.write_text(f'#!/bin/sh\nprintf "%s\\n" "pause=$GHOSTAGENT_PAUSE" "$@" > "{seen}"\n', encoding="ascii")
        os.chmod(terminal, 0o755)
        env = dict(os.environ, DISPLAY=":0", TERMINAL=str(terminal))
        env.pop("GHOSTAGENT_PAUSE", None)
        start = str(root / "start-ghostagent.sh")
        # As a file manager starts it: no arguments, nothing to read, nobody reading.
        r = subprocess.run(["sh", start], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           env=env)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(seen.read_text(encoding="ascii").splitlines(), ["pause=1", "-e", "sh", start])
        seen.unlink()
        # Tasks piped in, or read from a file, are for the agent: no window, and it gets them.
        r = subprocess.run(["sh", start], input="open example.com\n", capture_output=True, text=True, env=env)
        self.assertEqual(r.stdout.splitlines(), [f"cwd={root / 'GhostAgent'}", "pause=", "-I",
                                                 str(root / "GhostAgent" / "agent" / "ghost_agent.py"), "open example.com"])
        self.assertFalse(seen.exists())
        tasks = root / "tasks.txt"
        tasks.write_text("from a file\n", encoding="ascii")
        with open(tasks, "rb") as f:
            r = subprocess.run(["sh", start], stdin=f, capture_output=True, text=True, env=env)
        self.assertEqual(r.stdout.splitlines()[-1], "from a file")
        self.assertFalse(seen.exists())
        # Neither with options, nor without a desktop.
        r = subprocess.run(["sh", start, "--help"], stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env)
        self.assertEqual(r.stdout.splitlines()[-1], "--help")
        r = subprocess.run(["sh", start], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           env=dict(env, DISPLAY="", WAYLAND_DISPLAY=""))
        self.assertEqual(r.stdout.splitlines()[1], "pause=")
        self.assertFalse(seen.exists())

    def test_build_launcher_uses_the_sticks_python_and_hands_over_on_75(self):
        root = temp_dir(self) / "stick"
        py = root / "GhostAgent" / "linux" / "python"
        (py / "bin").mkdir(parents=True)
        (root / "tools").mkdir()
        (py / ".component").write_text("python\n", encoding="ascii")
        # A stand-in Python: passes the launcher's import check, then reports how it was called.
        (py / "bin" / "python3.14").write_text(
            '#!/bin/sh\nif [ "$3" = -c ]; then exit 0; fi\nprintf "%s\\n" "$@"\nexit 7\n', encoding="ascii")
        os.chmod(py / "bin" / "python3.14", 0o755)
        shutil.copy(REPO / "build-ghostagent.sh", root)
        (root / "tools" / "build_ghostagent.py").write_text("#", encoding="ascii")
        (root / "tools" / "pins-linux.conf").write_text("# no python pin\n", encoding="ascii")
        env = dict(os.environ, XDG_CACHE_HOME=str(temp_dir(self)))
        r = subprocess.run(["sh", str(root / "build-ghostagent.sh"), "--dry-run", "--proxy", "http://p:1"], capture_output=True,
                           text=True, env=env, stdin=subprocess.DEVNULL)
        self.assertEqual(r.returncode, 7)
        self.assertEqual(r.stdout.splitlines()[:6], ["-I", "-B", str(root / "tools" / "build_ghostagent.py"), "--dry-run",
                                                     "--proxy", "http://p:1"])
        self.assertIn("The build stopped", r.stdout)
        # 75 means "I have to replace this Python": the launcher goes on to the pinned one, and here
        # finds no pin for it.
        (py / "bin" / "python3.14").write_text('#!/bin/sh\nif [ "$3" = -c ]; then exit 0; fi\nexit 75\n', encoding="ascii")
        r = subprocess.run(["sh", str(root / "build-ghostagent.sh")], capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL)
        self.assertEqual(r.returncode, 1)
        self.assertIn("tools/pins-linux.conf has no Python for x64", r.stdout)

    def test_update_launcher_runs_update_then_build_from_a_copy(self):
        root = temp_dir(self) / "stick"
        (root / "tools").mkdir(parents=True)
        (root / "tools" / "build_ghostagent.py").write_text("#", encoding="ascii")
        log = root / "calls.txt"
        # A stand-in build that records its arguments and, as an update does, replaces the updater.
        (root / "build-ghostagent.sh").write_text(
            f'#!/bin/sh\necho "$*" >> "{log}"\necho "exit 99" > "{root}/update-ghostagent.sh"\n', encoding="ascii")
        shutil.copy(REPO / "update-ghostagent.sh", root)
        tmp = temp_dir(self)
        r = subprocess.run(["sh", str(root / "update-ghostagent.sh"), "--profile", "fast"], capture_output=True, text=True,
                           env=dict(os.environ, TMPDIR=str(tmp)), stdin=subprocess.DEVNULL)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(log.read_text(encoding="ascii").splitlines(), ["--update --profile fast", "--offer-cleanup --profile fast"])
        self.assertEqual(list(tmp.iterdir()), [], "the temporary copy deletes itself")


if __name__ == "__main__":
    unittest.main()
