"""Shared test helpers: repo paths, in-process fake servers, headless Chromium, isolated folders.

Importing this module also isolates the test process from the user's own machine state:
  * LOCALAPPDATA points at a temporary folder (deleted at exit), so nothing reads or writes the
    real %LOCALAPPDATA%\\GhostAgent;
  * GHOST_CHROME_USER_DATA and GHOST_EDGE_USER_DATA point at empty temporary folders, so no code
    path can find the user's Chrome or Edge profile;
  * PLAYWRIGHT_BROWSERS_PATH points at the repo's bundled browsers;
  * NO_PROXY covers 127.0.0.1 and localhost (a test of proxy handling must clear it itself).

Off Windows, HOME and the XDG_* folders (data, cache, config, runtime) point into the same temporary
folder, so nothing reads or writes the real ~/.config, ~/.cache or ~/.local/share, and DISPLAY and
WAYLAND_DISPLAY are cleared, so no test can open a window on the user's desktop or reach its
clipboard (a test of a windowed start sets one itself; the browsers here are headless). The program
folders are GhostAgent/linux there; before the Linux build has run, the tests use the Python that
runs them, and the browsers folder that GHOSTAGENT_TEST_BROWSERS or PLAYWRIGHT_BROWSERS_PATH names
(else Playwright's own).

Chromium's sandbox cannot start for root, and the agent refuses to start its browser without it, so
for root the tests that need the agent's own browser are skipped (needs_sandbox, require_sandbox and
the factories that call them); tests/run_tests.py says so in one line.
"""

import ast
import atexit
import base64
import contextlib
import http.client
import importlib
import inspect
import json
import os
import pkgutil
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.parse
import zlib
from pathlib import Path

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
AGENT_DIR = REPO / "GhostAgent" / "agent"
AGENT_PACKAGE = AGENT_DIR / "ghostagent"
BENCH = REPO / "tools" / "bench"
SITE = BENCH / "site"
SUITE = BENCH / "suite.json"
WINDOWS = os.name == "nt"
LINUX = sys.platform.startswith("linux")
ROOT_USER = not WINDOWS and os.geteuid() == 0
CREATE_NO_WINDOW = 0x08000000
# Keyword arguments for subprocess that keep a console window from opening (Windows only).
NO_WINDOW = {"creationflags": CREATE_NO_WINDOW} if WINDOWS else {}


def spawn_kwargs(kw):
    """From what the agent passed to Popen, the arguments that say how the child is started (its
    window and process group on Windows, its session elsewhere): for a stand-in that starts another
    program the same way."""
    return {k: kw[k] for k in ("creationflags", "start_new_session") if k in kw}


def assert_no_window(test, kw, expected=True):
    """What subprocess was asked for a child process: on Windows the CREATE_NO_WINDOW bit is set
    (or, with expected=False, clear). Elsewhere there are no console windows and subprocess refuses
    creationflags, so it must not be passed at all."""
    if WINDOWS:
        test.assertEqual(kw["creationflags"] & CREATE_NO_WINDOW, CREATE_NO_WINDOW if expected else 0)
    else:
        test.assertNotIn("creationflags", kw)


# One entry of the agent's linux_pci_gpus(): an NVIDIA card that runs on NVIDIA's own driver.
NVIDIA_PCI_CARD = {"slot": "0000:01:00.0", "vendor": "0x10de", "device": "0x2d39", "class": "0x030000", "driver": "nvidia"}
# Where the bundled Chromium's program is, under BROWSERS.
CHROMIUM_GLOB = "chromium-*/chrome-win64/chrome.exe" if WINDOWS else "chromium-*/chrome-linux64/chrome"
# The build script's name, as the agent's messages give it.
BUILD_SCRIPT = "Build GhostAgent.cmd" if WINDOWS else "build-ghostagent.sh"
# The folder the build puts the programs in: GhostAgent itself on Windows, GhostAgent/linux elsewhere.
PLATFORM_DIR = REPO / "GhostAgent" if WINDOWS else REPO / "GhostAgent" / "linux"
BUNDLED_BROWSERS = PLATFORM_DIR / "browsers"
if WINDOWS:
    PYTHON = REPO / "GhostAgent" / "python" / "python.exe"
    BROWSERS = BUNDLED_BROWSERS
else:
    PYTHON = PLATFORM_DIR / "python" / "bin" / "python3.14"
    BROWSERS = BUNDLED_BROWSERS
    if not PYTHON.is_file():
        PYTHON = Path(sys.executable)  # not built yet: the Python that runs the tests
    if not BROWSERS.is_dir():
        # Not built yet: the folder the caller named (GHOSTAGENT_TEST_BROWSERS, else a
        # PLAYWRIGHT_BROWSERS_PATH that was already set), else where Playwright installs by default
        # (worked out here, before HOME is pointed at a scratch folder below).
        BROWSERS = Path(os.environ.get("GHOSTAGENT_TEST_BROWSERS") or os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
                        or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ms-playwright")

for _p in (str(TESTS), str(BENCH), str(AGENT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TMP = Path(tempfile.mkdtemp(prefix="ghostagent-tests-"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)
(TMP / "LocalAppData").mkdir()
os.environ["LOCALAPPDATA"] = str(TMP / "LocalAppData")
os.environ["GHOST_CHROME_USER_DATA"] = str(TMP / "no-chrome-profile")
os.environ["GHOST_EDGE_USER_DATA"] = str(TMP / "no-edge-profile")
os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(BROWSERS)
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
if not WINDOWS:
    for _name, _folder in (("HOME", "Home"), ("XDG_DATA_HOME", "Home/.local/share"), ("XDG_CACHE_HOME", "Home/.cache"),
                           ("XDG_CONFIG_HOME", "Home/.config"), ("XDG_RUNTIME_DIR", "Runtime")):
        (TMP / _folder).mkdir(parents=True, exist_ok=True)
        os.environ[_name] = str(TMP / _folder)
    os.chmod(TMP / "Runtime", 0o700)
    # No window on the user's desktop and nothing on its clipboard; the launcher's own switch off.
    for _name in ("CHROME_USER_DATA_DIR", "GHOSTAGENT_PAUSE", "DISPLAY", "WAYLAND_DISPLAY"):
        os.environ.pop(_name, None)

# Chromium's sandbox cannot start as root, and the agent never starts its browser without it unless
# allow_unsandboxed_browser is set. Tests that start the agent's own browser are skipped for root.
SANDBOX_SKIP = "Chromium's sandbox cannot start as root; run the tests as a normal user"
BUNDLED_BROWSER_SKIP = "needs the Linux build's browser in GhostAgent/linux/browsers; run build-ghostagent.sh"
NO_CHROMIUM_SKIP = ("no Chromium to test with: run build-ghostagent.sh, or name a Playwright browsers folder in "
                    "GHOSTAGENT_TEST_BROWSERS")
needs_sandbox = unittest.skipIf(ROOT_USER, SANDBOX_SKIP)


def require_chromium():
    """For anything that starts Chromium in this process. Off Windows before the Linux build has run,
    the test is skipped when the folder the tests use in its place (see BROWSERS) has no Chromium
    either. With a built tree, and on Windows, nothing is skipped."""
    if BROWSERS != BUNDLED_BROWSERS and not any(BROWSERS.glob(CHROMIUM_GLOB)):
        raise unittest.SkipTest(NO_CHROMIUM_SKIP)


def require_sandbox():
    """For a factory or a test that starts the agent's own browser in this process (the bundled
    Chromium, or a stand-in for the user's Chrome): skips the test for root, and where there is no
    Chromium yet (require_chromium). The decorator needs_sandbox does the first for a whole class
    or test."""
    if ROOT_USER:
        raise unittest.SkipTest(SANDBOX_SKIP)
    require_chromium()


def require_bundled_browser():
    """For a factory or a test that runs the agent's command line with its browser: a separate
    process always uses the browsers folder on the drive, so off Windows the test is skipped until
    the Linux build has put one there (and for root, like require_sandbox). On Windows nothing is
    skipped."""
    if not WINDOWS and not BUNDLED_BROWSERS.is_dir():
        raise unittest.SkipTest(BUNDLED_BROWSER_SKIP)
    require_sandbox()


import fake_llama  # noqa: E402  (tools\bench, on sys.path above)
import bench_server  # noqa: E402


# --------------------------------------------------------------------------------------------
# Folders and environment
# --------------------------------------------------------------------------------------------

def temp_dir(test=None, prefix="t-"):
    """A new empty folder under the test run's temporary folder (removed with it, or at test cleanup)."""
    d = Path(tempfile.mkdtemp(prefix=prefix, dir=TMP))
    if test is not None:
        test.addCleanup(shutil.rmtree, d, ignore_errors=True)
    return d


@contextlib.contextmanager
def isolated_env(**extra):
    """Fresh LOCALAPPDATA, APPDATA and USERPROFILE folders (plus any extra variables) for one block.
    Off Windows also HOME (the same folder as USERPROFILE) and the XDG_* folders under it.
    Yields the base folder. Everything is restored afterwards."""
    base = Path(tempfile.mkdtemp(prefix="env-", dir=TMP))
    values = {"LOCALAPPDATA": base / "LocalAppData", "APPDATA": base / "AppData", "USERPROFILE": base / "Home"}
    if not WINDOWS:
        values.update({"HOME": base / "Home", "XDG_DATA_HOME": base / "Home" / ".local" / "share",
                       "XDG_CACHE_HOME": base / "Home" / ".cache", "XDG_CONFIG_HOME": base / "Home" / ".config"})
    for p in values.values():
        p.mkdir(parents=True, exist_ok=True)
    values = {k: str(v) for k, v in values.items()}
    values.update({k: str(v) for k, v in extra.items()})
    saved = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield base
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(base, ignore_errors=True)


def pc_env(folder):
    """The variables that make `folder` the place for what the agent keeps on this PC (its GhostAgent
    folder there): LOCALAPPDATA, and off Windows XDG_DATA_HOME, which is what counts there."""
    env = {"LOCALAPPDATA": str(folder)}
    if not WINDOWS:
        env["XDG_DATA_HOME"] = str(folder)
    return env


def pc_data_folder(base):
    """Inside isolated_env (which yields `base`), the folder the agent keeps its things in on this
    PC: %LOCALAPPDATA%\\GhostAgent, and off Windows ~/.local/share/GhostAgent."""
    if WINDOWS:
        return Path(base) / "LocalAppData" / "GhostAgent"
    return Path(base) / "Home" / ".local" / "share" / "GhostAgent"


def temp_env(folder):
    """The variables that make `folder` the PC's temporary folder for a block or a child process:
    TEMP and TMP. Off Windows also TMPDIR (which Python reads first there) and XDG_CACHE_HOME, so
    that the agent's browser caches are under it too (see browser_cache_home)."""
    env = {"TEMP": str(folder), "TMP": str(folder)}
    if not WINDOWS:
        env.update(TMPDIR=str(folder), XDG_CACHE_HOME=str(folder))
    return env


def browser_cache_home(folder):
    """Where the agent keeps its browser caches while temp_env(folder) is in force: in the temporary
    folder itself on Windows, in the cache folder's GhostAgent folder elsewhere."""
    return Path(folder) if WINDOWS else Path(folder) / "GhostAgent"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --------------------------------------------------------------------------------------------
# The agent module and the fake servers
# --------------------------------------------------------------------------------------------

_MISSING = object()


class AgentView:
    """The agent's package (GhostAgent\\agent\\ghostagent) read as the one module it used to be:
    AGENT.name is that name in the module that defines it, read at the moment of access (so a name
    the agent changes while it runs, such as LOGS or HEADLESS, is always current), and AGENT.os,
    AGENT.subprocess and so on are the modules the agent imports. It is read-only: a test replaces a
    name with agent_support.patch_agent, which reaches every module that looks the name up."""

    def __init__(self, modules):
        owners = {}
        for mod in modules.values():
            tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
            for node in tree.body:
                names = []
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names = [node.name]
                elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    names = [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]
                for name in names:
                    assert owners.get(name, mod) is mod, f"{name} is defined in {owners[name].__name__} and {mod.__name__}"
                    owners[name] = mod
        object.__setattr__(self, "_modules", modules)
        object.__setattr__(self, "_owners", owners)

    def _owner(self, name):
        """The module that defines `name`, or None for a module the agent imports (os, time ...)."""
        return self._owners.get(name)

    def _lookup_sites(self, name):
        """Every module of the agent that looks `name` up: the one that defines it and each one that
        imported it by name (bound to the same object), or each one that imports a module of that name."""
        owner = self._owner(name)
        if owner is not None:
            value = getattr(owner, name)
        else:
            value = next((vars(m)[name] for m in self._modules.values() if name in vars(m)), _MISSING)
            if value is _MISSING:
                raise AttributeError(f"no module of the agent defines or imports {name!r}")
        return [m for m in self._modules.values() if vars(m).get(name, _MISSING) is value]

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        owner = self._owner(name)
        if owner is not None:
            return getattr(owner, name)
        sites = self._lookup_sites(name)
        return getattr(sites[0], name)

    def __setattr__(self, name, value):
        raise AttributeError(f"AGENT is read-only; replace {name} with agent_support.patch_agent or set_agent")

    def __delattr__(self, name):
        raise AttributeError(f"AGENT is read-only; it cannot delete {name}")


_AGENT_VIEW = None


def agent_modules():
    """{name: module} for every module of the agent's package (GhostAgent\\agent\\ghostagent)."""
    import ghostagent
    assert Path(ghostagent.__file__).resolve().parent == AGENT_PACKAGE.resolve(), ghostagent.__file__
    return {info.name: importlib.import_module("ghostagent." + info.name)
            for info in pkgutil.iter_modules([str(AGENT_PACKAGE)])}


def import_agent():
    """The repo's agent (the ghostagent package next to GhostAgent\\agent\\ghost_agent.py), as one
    read-only view (see AgentView)."""
    global _AGENT_VIEW
    if _AGENT_VIEW is None:
        _AGENT_VIEW = AgentView(agent_modules())
        use_test_browsers()
    return _AGENT_VIEW


def use_test_browsers():
    """Off Windows before the Linux build has run, the browsers folder on the drive is missing and
    the tests use another one (BROWSERS): point the agent loaded in this process, and Playwright,
    at it. With a built tree (and always on Windows) this changes nothing."""
    if BROWSERS == BUNDLED_BROWSERS:
        return
    if _AGENT_VIEW is not None and _AGENT_VIEW._owner("BROWSERS") is not None:
        for module in _AGENT_VIEW._lookup_sites("BROWSERS"):
            module.BROWSERS = BROWSERS
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(BROWSERS)


def agent_sources():
    """The agent's source files: the entry script and every module of its package."""
    return [AGENT_DIR / "ghost_agent.py"] + sorted(AGENT_PACKAGE.glob("*.py"))


def call_stream_chat(base, body, on_event=None, api_key=None):
    """The agent's stream_chat, passing an API key only if the function takes one."""
    agent = import_agent()
    on_event = on_event or (lambda kind, value: None)
    params = inspect.signature(agent.stream_chat).parameters
    if api_key is not None and "api_key" in params:
        return agent.stream_chat(base, body, on_event, api_key=api_key)
    return agent.stream_chat(base, body, on_event)


def start_fake_llama(test=None, script=None, **kwargs):
    """fake_llama on a free port, stopped at the end of the test when one is given."""
    fake = fake_llama.start(script=script, port=0, **kwargs)
    if test is not None:
        test.addCleanup(fake.stop)
    return fake


def start_bench_server(test=None, **kwargs):
    """bench_server on a free port, stopped at the end of the test when one is given."""
    site = bench_server.start(port=0, **kwargs)
    if test is not None:
        test.addCleanup(site.stop)
    return site


def suite_tasks(port=None):
    return bench_server.load_suite(SUITE, port)


# --------------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------------

def http_request(method, url, body=None, headers=None, timeout=30):
    """(status, headers dict, body bytes) without following redirects or using any proxy."""
    u = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    data = body
    hdrs = dict(headers or {})
    if isinstance(body, (dict, list)):
        data = json.dumps(body).encode()
        hdrs.setdefault("Content-Type", "application/json")
    elif isinstance(body, str):
        data = body.encode()
    try:
        conn.request(method, (u.path or "/") + (f"?{u.query}" if u.query else ""), data, hdrs)
        resp = conn.getresponse()
        return resp.status, dict(resp.getheaders()), resp.read()
    finally:
        conn.close()


def http_json(method, url, body=None, headers=None, timeout=30):
    status, hdrs, data = http_request(method, url, body, headers, timeout)
    try:
        return status, json.loads(data) if data else None
    except ValueError:
        return status, data.decode("utf-8", "replace")


def sse_request(base, body, api_key=None, path="/v1/chat/completions", timeout=30):
    """POST and read a whole SSE reply. Returns {status, events, done, complete, error_body, text}:
    events are the parsed JSON chunks; done is True when "data: [DONE]" arrived; complete is False
    when the chunked stream broke off (the connection was cut mid-stream)."""
    u = urllib.parse.urlsplit(base)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    out = {"status": None, "events": [], "done": False, "complete": True, "error_body": None, "text": ""}
    try:
        conn.request("POST", path, json.dumps(body).encode(), headers)
        resp = conn.getresponse()
        out["status"] = resp.status
        try:
            raw = resp.read()
        except http.client.IncompleteRead as e:
            raw = e.partial
            out["complete"] = False
        text = raw.decode("utf-8", "replace")
        out["text"] = text
        if resp.status != 200:
            try:
                out["error_body"] = json.loads(text)
            except ValueError:
                out["error_body"] = text
            return out
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                out["done"] = True
            else:
                out["events"].append(json.loads(data))
        return out
    finally:
        conn.close()


# --------------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------------

def make_png(width=64, height=40, rgb=(40, 90, 160)):
    """A small solid-colour PNG, built with the standard library."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    row = b"\x00" + bytes(rgb) * width
    raw = zlib.compress(row * height, 9)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", raw) + chunk(b"IEND", b""))


def png_data_url(png):
    return "data:image/png;base64," + base64.b64encode(png).decode()


# --------------------------------------------------------------------------------------------
# Headless Chromium (the repo's bundled build; never the user's Chrome or Edge)
# --------------------------------------------------------------------------------------------

CHROMIUM_ARGS = ["--disable-gpu", "--no-first-run", "--no-default-browser-check", "--mute-audio"]


def launch_chromium(playwright, **kwargs):
    """The bundled Chromium, headless, with the GPU off. Never shows a window."""
    args = CHROMIUM_ARGS + list(kwargs.pop("args", []))
    return playwright.chromium.launch(channel="chromium", headless=True, args=args, **kwargs)


@contextlib.contextmanager
def headless_chromium(**kwargs):
    """Yields (playwright, browser); both are closed afterwards."""
    from playwright.sync_api import sync_playwright
    require_chromium()
    use_test_browsers()
    with sync_playwright() as pw:
        browser = launch_chromium(pw, **kwargs)
        try:
            yield pw, browser
        finally:
            browser.close()


def watch_errors(page):
    """A list that collects the page's uncaught errors and console errors as they happen."""
    errors = []
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    return errors


def wait_until(predicate, timeout=5.0, interval=0.05):
    """Poll predicate() until it is truthy; returns its last value."""
    end = time.time() + timeout
    while True:
        value = predicate()
        if value or time.time() >= end:
            return value
        time.sleep(interval)


# --------------------------------------------------------------------------------------------
# Command-line runs (no console windows)
# --------------------------------------------------------------------------------------------

def run_python(args, timeout=120, **kwargs):
    """Run a script with the stick's Python (-I), without a console window. Returns CompletedProcess."""
    return subprocess.run([str(PYTHON), "-I"] + [str(a) for a in args], capture_output=True, text=True,
                          timeout=timeout, cwd=str(REPO), **NO_WINDOW, **kwargs)


def start_python(args, **kwargs):
    """Start a script with the stick's Python (-I) in the background, without a console window."""
    return subprocess.Popen([str(PYTHON), "-I"] + [str(a) for a in args], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, cwd=str(REPO), **NO_WINDOW, **kwargs)


def wait_for_http(url, timeout=15.0):
    """True once url answers with any HTTP status."""
    def up():
        try:
            http_request("GET", url, timeout=2)
            return True
        except OSError:
            return False
    return wait_until(up, timeout, 0.1)
