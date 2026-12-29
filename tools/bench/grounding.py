"""Grounding check: does the model click where it means to, also at the edges of the screenshot?

    python -I tools/bench/grounding.py --url http://127.0.0.1:18931 [--api-key KEY] [--label b12359]
        [--repeats 3] [--seed 1] [--coords 1000|pixels|unit] [--coord-size WxH] [--prompt agent|plain]
        [--tools agent|click|none] [--model NAME] [--temperature T] [--top-k K] [--top-p P] [--min-p P]
        [--max-tokens N] [--no-thinking] [--settings JSON] [--body JSON] [--viewport 1280x800]
        [--save-capture DIR | --from-capture DIR] [--min-hit-rate R] [--min-edge-hit-rate R]
    python -I tools/bench/grounding.py --self-test

(On Windows: GhostAgent\\python\\python.exe -I tools\\bench\\grounding.py ...) The model server is any running
OpenAI-compatible llama-server: the agent's own (with web_ui on, its console shows the
address and the key; the key is in no log), or one started by hand.

What it does. It serves tools/bench/site/grounding.html (a mail screen whose click targets sit at
fixed pixels, about half of them touching the border of the page area), takes one screenshot of it in
the bundled Chromium at the agent's page size, and asks the model once per target to "Click <the
target>", each time in a new conversation. With --prompt agent (the default) the request is the one
the agent sends: its system prompt, its task message, its observation with the screenshot, its
tools with tool_choice "required", and its sampling. The model's point is turned into screenshot
pixels the way the agent's browser does it, and scored:

    hit         the point is inside the target
    center_px   distance from the point to the target's centre, in screenshot pixels
    outside_px  distance from the point to the target (0 for a hit)

Results go to GhostAgent/logs/grounding-<label or time>.jsonl (one line per request) and a
.summary.json beside it, with hit rate and pixel error for all targets, for the edge targets
(within --edge-px of the border, 16 by default) and for the rest. A request that gives no usable
point counts as a miss. The exit code is 1 when a request failed, or when a --min-hit-rate or
--min-edge-hit-rate is not reached.

Comparing models. Holo4 is trained on coordinates from 0 to 1000 (--coords 1000, the agent's
convention). A general model may answer in pixels of the image it saw (--coords pixels; --coord-size
WxH when it counts in a resized image) or in fractions from 0 to 1 (--coords unit); with pixels or
unit the prompt and the tools' descriptions say so. --prompt plain is a three-line prompt, --tools
click offers only click_web, and --tools none asks for the point as text. Whatever the tools, a
reply without a tool call is searched for a point in its text ("(x, y)", {"x": .., "y": ..},
<point>x y</point>, or a box, whose centre is used), and the summary says how many points came from
text. --settings takes agent settings as JSON (inline or a file), for example
'{"prompt_version": "classic", "tool_schema": "classic"}'; --body is merged into every request body
as it is, for a server-specific switch.

--save-capture keeps the screenshot and the targets; --from-capture asks about a saved capture
instead of opening a browser, so two servers can be shown exactly the same pixels. --self-test runs
the whole check against tools/bench/fake_llama.py with scripted clicks (no model needed) and says
whether the scores come out as scripted.
"""

import argparse
import base64
import copy
import http.client
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
import types
import urllib.parse
from datetime import datetime
from pathlib import Path

# No __pycache__ folders on the drive: set before the agent's package and bench_server are loaded
# (the package sets it too, but only after its own first file has been compiled and saved).
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
GHOST = HERE.parent.parent / "GhostAgent"
PAGE = "/grounding.html"
EDGE_PX = 16
COORDS = ("1000", "pixels", "unit")
# Read now: loading the agent's package (agent_parts) points this variable at the stick's own folder.
NAMED_BROWSERS = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")

# Every target of the page: its name, how to ask for it, and its box in page pixels.
TARGETS_JS = """() => Array.from(document.querySelectorAll('[data-g]')).map(function (el) {
  var r = el.getBoundingClientRect();
  return {name: el.getAttribute('data-g'), ask: el.getAttribute('data-ask'), x: r.left, y: r.top, w: r.width, h: r.height};
})"""

PLAIN_PROMPT = ("You locate elements in screenshots of a browser page. You get one screenshot and the description of "
                "one element.{how}\n{coordinates}")
PLAIN_WITH_TOOL = " Call click_web once, with the point at the centre of that element."
PLAIN_AS_TEXT = " Reply with the point at the centre of that element as (x, y), and nothing else."


# --------------------------------------------------------------------------------------------
# The screenshot and its targets
# --------------------------------------------------------------------------------------------

def browsers_folder(named=None):
    """Where the bundled Chromium is: the folder named (or the PLAYWRIGHT_BROWSERS_PATH this was
    started with) when it holds one, else the stick's folder for this system (GhostAgent/browsers
    on Windows, GhostAgent/linux/browsers elsewhere)."""
    named = named or NAMED_BROWSERS
    folders = ([Path(named)] if named else []) + [GHOST / "browsers" if os.name == "nt" else GHOST / "linux" / "browsers"]
    for folder in folders:
        if any(folder.glob("chromium-*")):
            return folder
    return folders[0]


def check_targets(targets, width, height):
    """The targets as plain dicts, after checking that each has a name of its own, something to
    ask for, and lies inside the screenshot."""
    seen, out = set(), []
    for t in targets:
        name, ask = str(t.get("name") or ""), str(t.get("ask") or "")
        box = [float(t[k]) for k in ("x", "y", "w", "h")]
        if not name or not ask or name in seen:
            raise ValueError(f"grounding target {name!r} has no name of its own or nothing to ask for")
        if box[2] <= 0 or box[3] <= 0 or box[0] < 0 or box[1] < 0 or box[0] + box[2] > width or box[1] + box[3] > height:
            raise ValueError(f"grounding target {name!r} is not inside the {width}x{height} screenshot")
        seen.add(name)
        out.append({"name": name, "ask": ask, "x": box[0], "y": box[1], "w": box[2], "h": box[3]})
    if not out:
        raise ValueError("the grounding page has no targets")
    return out


def capture(site_url, width=1280, height=800, sandbox=True, browsers=None):
    """Open the grounding page in the bundled Chromium (headless) and return the capture:
    {"png", "width", "height", "url", "title", "targets"}. The screenshot is taken as the agent
    takes it (PNG, one image pixel per page pixel)."""
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(browsers_folder(browsers))
    from playwright.sync_api import sync_playwright
    url = site_url.rstrip("/") + PAGE
    # Off Windows the browser makes a folder for crash reports among the account's settings
    # (~/.config/google-chrome-for-testing) unless it is told another place, and that folder would
    # stay behind on the PC. It gets a temporary one, removed afterwards (as the agent does it).
    with tempfile.TemporaryDirectory(prefix="ghostagent-grounding-", ignore_cleanup_errors=True) as crashes, \
            sync_playwright() as pw:
        elsewhere = {} if os.name == "nt" else {"env": dict(os.environ, BREAKPAD_DUMP_LOCATION=crashes)}
        try:
            browser = pw.chromium.launch(channel="chromium", headless=True, chromium_sandbox=bool(sandbox),
                                         args=["--no-first-run", "--no-default-browser-check", "--mute-audio"],
                                         **elsewhere)
        except Exception as e:
            why = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
            hint = ""
            if sandbox and hasattr(os, "geteuid") and os.geteuid() == 0 and re.search("root|sandbox", str(e), re.I):
                hint = (" Chromium's sandbox cannot start as root: run this as a normal user, or add "
                        "--no-browser-sandbox (the only page opened is this tool's own, on 127.0.0.1).")
            raise RuntimeError(f"Could not start the bundled Chromium ({why}).{hint}") from None
        try:
            page = browser.new_context(viewport={"width": int(width), "height": int(height)},
                                       device_scale_factor=1).new_page()
            page.goto(url, wait_until="load", timeout=30000)
            page.evaluate("() => document.fonts.ready.then(() => true)")
            targets = page.evaluate(TARGETS_JS)
            title = page.title()
            png = page.screenshot(type="png", scale="css", timeout=10000)
        finally:
            browser.close()
    w, h = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")  # PNG header
    return {"png": png, "width": w, "height": h, "url": url, "title": title, "targets": check_targets(targets, w, h)}


def save_capture(folder, shot):
    """Keep a capture as grounding.png and grounding.json in a folder (see load_capture)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "grounding.png").write_bytes(shot["png"])
    (folder / "grounding.json").write_text(json.dumps({k: v for k, v in shot.items() if k != "png"}, indent=1),
                                           encoding="utf-8")


def load_capture(folder):
    """A capture saved by save_capture."""
    folder = Path(folder)
    shot = json.loads((folder / "grounding.json").read_text(encoding="utf-8-sig"))
    shot["png"] = (folder / "grounding.png").read_bytes()
    shot["targets"] = check_targets(shot["targets"], shot["width"], shot["height"])
    return shot


def target_sides(target, width, height, edge_px=EDGE_PX):
    """The borders of the screenshot a target lies at (within edge_px of them): some of "left",
    "top", "right" and "bottom"; nothing for a target in the middle."""
    sides = []
    if target["x"] <= edge_px:
        sides.append("left")
    if target["y"] <= edge_px:
        sides.append("top")
    if target["x"] + target["w"] >= width - edge_px:
        sides.append("right")
    if target["y"] + target["h"] >= height - edge_px:
        sides.append("bottom")
    return sides


# --------------------------------------------------------------------------------------------
# The request
# --------------------------------------------------------------------------------------------

def agent_parts():
    """The agent's own pieces of a request (its package sits next to this repo's tools folder)."""
    agent_dir = str(GHOST / "agent")
    if agent_dir not in sys.path:
        sys.path.insert(0, agent_dir)
    from ghostagent import agentloop, guards, pagehelpers, prompts, settings, tools
    return types.SimpleNamespace(agentloop=agentloop, guards=guards, pagehelpers=pagehelpers, prompts=prompts,
                                 settings=settings, tools=tools)


def agent_settings(overrides=None):
    """The agent's default settings with some of them replaced. Only known settings are taken."""
    s = dict(agent_parts().settings.DEFAULT_SETTINGS)
    unknown = sorted(set(overrides or {}) - set(s))
    if unknown:
        raise ValueError("not a GhostAgent setting: " + ", ".join(unknown))
    s.update(overrides or {})
    return s


def coordinate_line(coords, width, height):
    """The prompt's sentence about coordinates, for one convention."""
    if coords == "pixels":
        return (f"- Coordinates are integers in pixels of the screenshot ({width} wide, {height} high), "
                "with (0, 0) at the top left.")
    if coords == "unit":
        return ("- Coordinates are decimal numbers from 0 to 1 relative to the screenshot (0.5 is the middle), "
                "with (0, 0) at the top left.")
    return "- Coordinates are integers from 0 to 1000 relative to the screenshot, with (0, 0) at the top left."


def system_text(settings, coords="1000", size=(1280, 800), prompt="agent", tools="agent"):
    """The system prompt: the agent's (with its coordinates sentence replaced for another
    convention) or the plain one."""
    line = coordinate_line(coords, *size)
    if prompt == "plain":
        return PLAIN_PROMPT.format(how=PLAIN_AS_TEXT if tools == "none" else PLAIN_WITH_TOOL, coordinates=line)
    text = agent_parts().prompts.system_prompt(settings)
    if coords == "1000":
        return text
    changed, n = re.subn(r"(?m)^- Coordinates are integers [^\n]*$", lambda m: line, text)
    return changed if n else text + "\n" + line


def _recoordinate(schema, coords, size):
    """Rewrite the x and y arguments of one tool's parameters (also nested ones) for a convention."""
    for name, prop in (schema.get("properties") or {}).items():
        if not isinstance(prop, dict):
            continue
        if prop.get("type") == "object":
            _recoordinate(prop, coords, size)
        elif re.fullmatch(r"[xy][12]?", name) and "1000" in str(prop.get("description")):
            axis, last = ("X", size[0] - 1) if name[0] == "x" else ("Y", size[1] - 1)
            if coords == "pixels":
                prop.update(type="integer", description=f"{axis} coordinate in pixels of the screenshot, an integer in [0, {last}]")
            else:
                prop.update(type="number", description=f"{axis} coordinate as a decimal number in [0, 1]")


def offered_tools(settings, coords="1000", size=(1280, 800), tools="agent"):
    """The tools sent with a request: the agent's list, only its click_web, or None."""
    if tools == "none":
        return None
    out = copy.deepcopy(agent_parts().tools.tool_list(settings))
    if tools == "click":
        out = [t for t in out if t["function"]["name"] == "click_web"]
    if coords != "1000":
        for t in out:
            _recoordinate(t["function"]["parameters"], coords, size)
    return out


def observation(shot):
    """The agent's observation message (observation_format "classic") for a capture."""
    a = agent_parts()
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(shot["png"]).decode()}}
    tab = f"  [0] {a.guards.untrusted(a.pagehelpers.page_title(shot.get('title'), 80))} - {str(shot.get('url'))[:200]} (current)"
    return {"role": "user", "content": [
        {"type": "text", "text": "<observation>\n"}, image,
        {"type": "text", "text": f"\nURL: {shot.get('url')}\nOpen tabs:\n{tab}\n</observation>"}]}


def merge_body(body, extra):
    """extra's keys laid over body; a dict over a dict is merged one level down (chat_template_kwargs)."""
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(body.get(k), dict):
            body[k] = {**body[k], **v}
        else:
            body[k] = v
    return body


def build_body(shot, target, settings, coords="1000", prompt="agent", tools="agent", model=None, seed=None, extra=None):
    """The request body that asks for one target. With prompt "agent" it is the body of the
    agent's first step on a task "Click <target>." (Agent.request_body builds it)."""
    a = agent_parts()
    size = (shot["width"], shot["height"])
    task = f"Click {target['ask']}."
    if prompt == "plain":
        messages = [{"role": "system", "content": system_text(settings, coords, size, "plain", tools)},
                    {"role": "user", "content": observation(shot)["content"][1:2] + [{"type": "text", "text": task}]}]
    else:
        messages = [{"role": "system", "content": system_text(settings, coords, size, "agent", tools)},
                    {"role": "user", "content": a.prompts.task_message(settings, task)},
                    observation(shot)]
    s = dict(settings)
    if seed is not None:
        s["seed"] = int(seed)
    body = a.agentloop.Agent.request_body(types.SimpleNamespace(s=s), messages)
    offered = offered_tools(settings, coords, size, tools)
    if offered is None:
        body.pop("tools", None)
        body.pop("tool_choice", None)
    else:
        body["tools"] = offered
    if model:
        body["model"] = model
    return merge_body(body, extra)


# --------------------------------------------------------------------------------------------
# Talking to the server
# --------------------------------------------------------------------------------------------

def _connection(url, api_key, timeout):
    u = urllib.parse.urlsplit(url)
    https = u.scheme == "https"
    cls = http.client.HTTPSConnection if https else http.client.HTTPConnection
    headers = {"Authorization": "Bearer " + api_key} if api_key else {}
    return cls(u.hostname or "127.0.0.1", u.port or (443 if https else 80), timeout=timeout), u.path.rstrip("/"), headers


def get_json(url, path, api_key=None, timeout=15):
    """A GET's JSON from the server, or None when it has no such page."""
    conn, base, headers = _connection(url, api_key, timeout)
    try:
        conn.request("GET", base + path, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        return json.loads(data) if resp.status == 200 else None
    except (OSError, http.client.HTTPException, ValueError):
        return None
    finally:
        conn.close()


def server_info(url, api_key=None):
    """What the server says it is: {"model": the first name in /v1/models, "build": /props' build_info}."""
    models = get_json(url, "/v1/models", api_key) or {}
    props = get_json(url, "/props", api_key) or {}
    names = [m.get("id") for m in models.get("data") or [] if isinstance(m, dict) and m.get("id")]
    return {"model": names[0] if names else None, "build": props.get("build_info")}


def post_chat(url, body, api_key=None, timeout=1800):
    """POST /v1/chat/completions (streamed, as the agent asks for it, or whole when the body says
    stream false). Returns {"content", "reasoning", "tool_calls": [{"name", "arguments"}], "timings",
    "finish_reason", "error", "wall_s"}."""
    out = {"content": "", "reasoning": "", "tool_calls": [], "timings": {}, "finish_reason": None, "error": None}
    conn, base, headers = _connection(url, api_key, timeout)
    headers.update({"Content-Type": "application/json", "Accept": "text/event-stream"})
    calls = {}
    t0 = time.perf_counter()
    try:
        conn.request("POST", base + "/v1/chat/completions", json.dumps(body).encode(), headers)
        resp = conn.getresponse()
        if resp.status != 200:
            text = resp.read().decode("utf-8", "replace")
            try:
                out["error"] = f"HTTP {resp.status}: " + str(json.loads(text)["error"]["message"])
            except Exception:
                out["error"] = f"HTTP {resp.status}: {text[:300]}"
            return out
        if not body.get("stream"):
            reply = json.loads(resp.read())
            choice = (reply.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            out.update(content=message.get("content") or "", reasoning=message.get("reasoning_content") or "",
                       finish_reason=choice.get("finish_reason"), timings=reply.get("timings") or {})
            for i, tc in enumerate(message.get("tool_calls") or []):
                fn = tc.get("function") or {}
                calls[i] = {"name": fn.get("name") or "", "arguments": fn.get("arguments") or ""}
            return out
        done = False
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            chunk = json.loads(data)
            if "error" in chunk:
                err = chunk["error"]
                out["error"] = str(err.get("message") if isinstance(err, dict) else err)
                break
            if chunk.get("timings"):
                out["timings"] = chunk["timings"]
            for choice in chunk.get("choices") or []:
                if choice.get("finish_reason"):
                    out["finish_reason"] = choice["finish_reason"]
                delta = choice.get("delta") or {}
                out["content"] += delta.get("content") or ""
                out["reasoning"] += delta.get("reasoning_content") or ""
                for tc in delta.get("tool_calls") or []:
                    slot = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
        if not done and not out["error"]:
            out["error"] = "the stream ended without [DONE]"
    except (OSError, http.client.HTTPException, ValueError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        out["wall_s"] = time.perf_counter() - t0
        out["tool_calls"] = [v for _, v in sorted(calls.items())]
        conn.close()
    return out


# --------------------------------------------------------------------------------------------
# Reading the reply
# --------------------------------------------------------------------------------------------

_NUMBER = r"-?\d+(?:\.\d+)?"
_XY_RE = re.compile(rf"""\bx["']?\s*[:=]\s*["']?({_NUMBER})\b.{{0,40}}?\by["']?\s*[:=]\s*["']?({_NUMBER})""", re.I | re.S)
_GROUP_RE = re.compile(rf"[\[(]\s*({_NUMBER}(?:\s*[,;\s]\s*{_NUMBER}){{1,3}})\s*[\])]")
_POINT_TAG_RE = re.compile(rf"<point>\s*({_NUMBER})[\s,]+({_NUMBER})\s*</point>", re.I)


def point_from_text(text):
    """A point a model wrote as text instead of a tool call: x=.. y=.. (also as JSON),
    <point>x y</point>, (x, y), or a box (x1, y1, x2, y2) or (x1, y1),(x2, y2), whose centre is the
    point. Returns (x, y) as numbers, or None."""
    text = str(text or "")
    m = _XY_RE.search(text) or _POINT_TAG_RE.search(text)
    if m:
        return float(m.group(1)), float(m.group(2))
    groups = list(_GROUP_RE.finditer(text))
    if not groups:
        return None
    nums = [float(n) for n in re.findall(_NUMBER, groups[0].group(1))]
    if len(nums) == 2 and len(groups) > 1 and not text[groups[0].end():groups[1].start()].strip(" ,;\n"):
        more = [float(n) for n in re.findall(_NUMBER, groups[1].group(1))]
        if len(more) == 2:
            nums += more  # (x1, y1),(x2, y2)
    if len(nums) == 4:
        return (nums[0] + nums[2]) / 2, (nums[1] + nums[3]) / 2
    return (nums[0], nums[1]) if len(nums) == 2 else None


def point_from_reply(reply):
    """(x, y, where it came from, the tool called, what was wrong). The point is the first tool
    call's x and y; a reply without tool calls is searched as text. x and y are None when the reply
    holds no usable point."""
    calls = reply.get("tool_calls") or []
    if not calls:
        point = point_from_text(reply.get("content"))
        if point:
            return point[0], point[1], "text", None, None
        return None, None, None, None, "no tool call and no point in the text"
    name = calls[0].get("name") or ""
    try:
        args = json.loads(calls[0].get("arguments") or "{}")
    except ValueError:
        return None, None, None, name, "the tool call's arguments are not JSON"
    if not isinstance(args, dict):
        return None, None, None, name, "the tool call's arguments are not an object"
    try:
        x, y = float(args["x"]), float(args["y"])
    except (KeyError, TypeError, ValueError):
        return None, None, None, name, f"{name or 'the tool call'} has no x and y"
    if not (math.isfinite(x) and math.isfinite(y)):
        return None, None, None, name, "x or y is not a number"
    return x, y, "tool", name, None


def to_pixels(x, y, coords, width, height, coord_size=None):
    """The model's point in screenshot pixels, plus whether it had to be pulled back inside.
    "1000" is the agent's own arithmetic (Browser's 0-1000 point in page pixels: rounded to whole
    numbers, 1000 is the last pixel). "pixels" counts in coord_size (the screenshot's own size
    unless the model sees it resized); "unit" in fractions of the width and height."""
    if coords == "1000":
        cx, cy = max(0, min(1000, int(round(x)))), max(0, min(1000, int(round(y))))
        clamped = cx != int(round(x)) or cy != int(round(y))
        return min(cx / 1000 * width, width - 1), min(cy / 1000 * height, height - 1), clamped
    if coords == "pixels":
        cw, ch = coord_size or (width, height)
        px, py = x * width / cw, y * height / ch
    else:
        px, py = x * width, y * height
    qx, qy = max(0.0, min(px, width - 1)), max(0.0, min(py, height - 1))
    return qx, qy, (qx, qy) != (px, py)


def from_pixels(px, py, coords, width, height, coord_size=None):
    """The other way round: what a model would write for a screenshot pixel (the self-test's clicks)."""
    if coords == "1000":
        return int(round(px / width * 1000)), int(round(py / height * 1000))
    if coords == "pixels":
        cw, ch = coord_size or (width, height)
        return int(round(px * cw / width)), int(round(py * ch / height))
    return round(px / width, 4), round(py / height, 4)


def score_point(target, px, py):
    """{"hit", "center_px", "outside_px"} for a point in screenshot pixels. The target's right and
    bottom borders are the first pixels beside it, so a point exactly on them is a miss."""
    left, top = target["x"], target["y"]
    right, bottom = left + target["w"], top + target["h"]
    dx = max(left - px, 0.0, px - right) if not left <= px < right else 0.0
    dy = max(top - py, 0.0, py - bottom) if not top <= py < bottom else 0.0
    return {"hit": left <= px < right and top <= py < bottom,
            "center_px": round(math.hypot(px - (left + right) / 2, py - (top + bottom) / 2), 1),
            "outside_px": round(math.hypot(dx, dy), 1)}


# --------------------------------------------------------------------------------------------
# The check
# --------------------------------------------------------------------------------------------

def ask_all(shot, url, settings, api_key=None, coords="1000", coord_size=None, prompt="agent", tools="agent", model=None,
            seed=None, repeats=1, extra=None, edge_px=EDGE_PX, label="", only=None, on_row=None):
    """Ask for every target (repeats times, each in a conversation of its own); one row per request."""
    w, h = shot["width"], shot["height"]
    rows = []
    for rep in range(1, repeats + 1):
        for target in shot["targets"]:
            if only and target["name"] not in only:
                continue
            body = build_body(shot, target, settings, coords, prompt, tools, model,
                              None if seed is None else seed + rep - 1, extra)
            reply = post_chat(url, body, api_key)
            sides = target_sides(target, w, h, edge_px)
            row = {"label": label, "repeat": rep, "target": target["name"], "ask": target["ask"],
                   "box": [round(target[k], 1) for k in ("x", "y", "w", "h")], "edge": bool(sides), "sides": sides,
                   "error": reply["error"], "problem": None, "tool": None, "source": None, "x": None, "y": None,
                   "x_px": None, "y_px": None, "clamped": None, "hit": False, "center_px": None, "outside_px": None,
                   "finish_reason": reply["finish_reason"], "reasoning_chars": len(reply["reasoning"]),
                   "prompt_n": reply["timings"].get("prompt_n"), "predicted_n": reply["timings"].get("predicted_n"),
                   "wall_s": round(reply.get("wall_s") or 0.0, 3)}
            if not reply["error"]:
                x, y, source, tool, problem = point_from_reply(reply)
                row.update(tool=tool, source=source, problem=problem, x=x, y=y)
                if x is not None:
                    px, py, clamped = to_pixels(x, y, coords, w, h, coord_size)
                    row.update(x_px=round(px, 1), y_px=round(py, 1), clamped=clamped, **score_point(target, px, py))
            rows.append(row)
            if on_row:
                on_row(row)
    return rows


def _percentile(xs, share):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(share * len(xs)) - 1))]


def _group(rows):
    pointed = [r for r in rows if r["x_px"] is not None]
    hits = [r for r in pointed if r["hit"]]
    errors = [r["center_px"] for r in pointed]
    outside = [r["outside_px"] for r in pointed if not r["hit"]]
    return {"asked": len(rows), "pointed": len(pointed), "hits": len(hits),
            "hit_rate": round(len(hits) / len(rows), 4) if rows else None,
            "center_px_median": round(statistics.median(errors), 1) if errors else None,
            "center_px_mean": round(statistics.fmean(errors), 1) if errors else None,
            "center_px_p90": _percentile(errors, 0.9) if errors else None,
            "center_px_max": max(errors) if errors else None,
            "miss_outside_px_mean": round(statistics.fmean(outside), 1) if outside else None}


def summarize(rows):
    """Hit rate and pixel error for all targets, the edge targets and the rest, and what went wrong."""
    return {
        "all": _group(rows),
        "edge": _group([r for r in rows if r["edge"]]),
        "interior": _group([r for r in rows if not r["edge"]]),
        "request_errors": sum(1 for r in rows if r["error"]),
        "no_point": sum(1 for r in rows if not r["error"] and r["x_px"] is None),
        "points_from_text": sum(1 for r in rows if r["source"] == "text"),
        "other_tools": sum(1 for r in rows if r["tool"] not in (None, "click_web")),
        "clamped": sum(1 for r in rows if r["clamped"]),
        "missed": sorted({r["target"] for r in rows if not r["hit"]}),
    }


def table(rows, summary):
    lines = [f"{'target':<18}{'edge':<13}{'tool':<12}{'point':>13}{'pixel':>13}{'hit':>5}{'centre':>8}{'outside':>8}  note"]
    for r in rows:
        point = "-" if r["x"] is None else f"{r['x']:g},{r['y']:g}"
        pixel = "-" if r["x_px"] is None else f"{r['x_px']:g},{r['y_px']:g}"
        note = r["error"] or r["problem"] or ("from text" if r["source"] == "text" else "")
        lines.append(f"{r['target'][:17]:<18}{'+'.join(r['sides'])[:12]:<13}{str(r['tool'] or '-')[:11]:<12}{point:>13}"
                     f"{pixel:>13}{'yes' if r['hit'] else 'NO':>5}{_s(r['center_px']):>8}{_s(r['outside_px']):>8}  {note}")
    lines.append("")
    for name in ("all", "edge", "interior"):
        g = summary[name]
        rate = f"{100 * g['hits'] / g['asked']:.1f}%" if g["asked"] else "-"
        lines.append(f"[{name}] {g['hits']} of {g['asked']} hit ({rate}); distance to the centre: median {_s(g['center_px_median'])} px, "
                     f"mean {_s(g['center_px_mean'])}, 90% within {_s(g['center_px_p90'])}, worst {_s(g['center_px_max'])}; "
                     f"misses land {_s(g['miss_outside_px_mean'])} px outside on average")
    lines.append(f"requests that failed: {summary['request_errors']}; replies without a usable point: {summary['no_point']}; "
                 f"points read from text: {summary['points_from_text']}; calls to another tool: {summary['other_tools']}; "
                 f"points pulled back inside the screenshot: {summary['clamped']}")
    return "\n".join(lines)


def _s(v):
    return "-" if v is None else str(v)


def default_out(label):
    """grounding-<label or time>.jsonl in the GhostAgent logs folder (repo or stick), else in a results folder here."""
    name = f"grounding-{label or datetime.now().strftime('%Y%m%d-%H%M%S')}.jsonl"
    for logs in (GHOST / "logs", HERE.parent.parent / "logs"):
        if (logs.parent / "agent").is_dir():
            return logs / name
    return HERE / "results" / name


def _sibling(name):
    """Another tool of this folder, as a module."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    return __import__(name)


def take_capture(width, height, sandbox=True, browsers=None):
    """Serve the bench site on a free port just long enough for one capture of the grounding page."""
    bench_server = _sibling("bench_server")
    site = bench_server.start(port=0)
    try:
        return capture(site.base, width, height, sandbox, browsers)
    finally:
        site.stop()


def self_test_script(shot, coords="1000", coord_size=None):
    """Scripted replies for fake_llama, one per target in order, and what the check must then
    report: every click at its target's centre, except four replies that go wrong in known ways."""
    w, h = shot["width"], shot["height"]
    script, expect = [], {"hits": 0, "no_point": 0, "points_from_text": 0, "other_tools": 0, "missed": []}
    for i, t in enumerate(shot["targets"]):
        cx, cy = t["x"] + t["w"] / 2, t["y"] + t["h"] / 2
        x, y = from_pixels(cx, cy, coords, w, h, coord_size)
        hit = True
        if i == 1:    # a click 40 pixels below the target (above it, at the bottom of the screenshot)
            off = t["y"] + t["h"] + 40 if t["y"] + t["h"] + 40 < h else t["y"] - 40
            x, y = from_pixels(cx, off, coords, w, h, coord_size)
            reply, hit = {"tool_calls": [{"name": "click_web", "arguments": {"element": t["ask"], "x": x, "y": y}}]}, False
        elif i == 2:  # arguments cut off, as a model that ran out of tokens leaves them
            reply, hit = {"tool_calls": [{"name": "click_web", "arguments": '{"element": "x", "x": 1'}]}, False
            expect["no_point"] += 1
        elif i == 3:  # another tool
            reply, hit = {"tool_calls": [{"name": "answer", "arguments": {"content": "I cannot see it."}}]}, False
            expect["no_point"] += 1
            expect["other_tools"] += 1
        elif i == 4:  # the point as text, no tool call
            reply = {"content": f"The element is at ({x}, {y})."}
            expect["points_from_text"] += 1
        else:
            reply = {"reasoning": "I see it.", "tool_calls": [{"name": "click_web",
                                                                "arguments": {"element": t["ask"], "x": x, "y": y}}]}
        script.append(reply)
        expect["hits"] += hit
        if not hit:
            expect["missed"].append(t["name"])
    expect["missed"].sort()
    return script, expect


def self_test(shot, settings, coords="1000", coord_size=None, prompt="agent", tools="agent"):
    """Run the check against fake_llama with self_test_script's replies. Returns (ok, text)."""
    fake_llama = _sibling("fake_llama")
    script, expect = self_test_script(shot, coords, coord_size)
    fake = fake_llama.start(script=script, api_key="self-test")
    try:
        rows = ask_all(shot, fake.base, settings, "self-test", coords, coord_size, prompt, tools, label="self-test")
        sent = len(fake.chat_requests())
    finally:
        fake.stop()
    summary = summarize(rows)
    got = {"hits": summary["all"]["hits"], "no_point": summary["no_point"], "points_from_text": summary["points_from_text"],
           "other_tools": summary["other_tools"], "missed": summary["missed"]}
    edge = sum(1 for r in rows if r["edge"])
    problems = [f"{k}: expected {expect[k]}, got {got[k]}" for k in expect if expect[k] != got[k]]
    if sent != len(shot["targets"]):
        problems.append(f"{sent} requests reached the fake server, not {len(shot['targets'])}")
    if summary["request_errors"]:
        problems.append(f"{summary['request_errors']} request(s) failed")
    if not edge or edge == len(rows):
        problems.append(f"{edge} of {len(rows)} targets count as edge targets")
    text = table(rows, summary) + "\n\n" + ("Self-test passed: the scores match the scripted clicks."
                                             if not problems else "Self-test FAILED: " + "; ".join(problems))
    return not problems, text


def _size(text):
    m = re.fullmatch(r"\s*(\d+)\s*[xX*]\s*(\d+)\s*", text or "")
    if not m or not int(m.group(1)) or not int(m.group(2)):
        raise argparse.ArgumentTypeError(f"{text!r} is not a size such as 1280x800")
    return int(m.group(1)), int(m.group(2))


def _json_arg(text):
    """JSON given inline, or the path of a JSON file."""
    try:
        value = json.loads(text) if text.lstrip().startswith("{") else json.loads(Path(text).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise argparse.ArgumentTypeError(f"not JSON and not a JSON file: {e}")
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("the JSON must be an object")
    return value


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check where a model clicks on a page of known targets.")
    ap.add_argument("--url", default="http://127.0.0.1:18931", help="the model server (llama-server or compatible)")
    ap.add_argument("--api-key")
    ap.add_argument("--label", default="", help="a name for this configuration, stored in every row")
    ap.add_argument("--out", help="results JSONL (default: grounding-<label or time>.jsonl in the logs folder)")
    ap.add_argument("--repeats", type=int, default=1, help="ask for every target this many times")
    ap.add_argument("--targets", help="comma-separated target names (default: all)")
    ap.add_argument("--coords", choices=COORDS, default="1000",
                    help="what the model's numbers mean: 0-1000 of the screenshot (the agent's), pixels, or 0-1")
    ap.add_argument("--coord-size", type=_size, help="with --coords pixels: the size the model counts in, when not the screenshot's")
    ap.add_argument("--prompt", choices=["agent", "plain"], default="agent")
    ap.add_argument("--tools", choices=["agent", "click", "none"], default="agent")
    ap.add_argument("--model", help="the model name sent in the request (default: the agent profile's alias)")
    ap.add_argument("--settings", type=_json_arg, default={}, help="agent settings as JSON, inline or a file")
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--min-p", type=float)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--seed", type=int, help="a fixed sampling seed (repeat k uses seed + k - 1); default: random")
    ap.add_argument("--no-thinking", action="store_true", help="ask the model not to reason first")
    ap.add_argument("--body", type=_json_arg, default={}, help="JSON merged into every request body, inline or a file")
    ap.add_argument("--viewport", type=_size, help="the page area to capture (default: the agent's, 1280x800)")
    ap.add_argument("--edge-px", type=int, default=EDGE_PX, help="a target this close to the border is an edge target")
    ap.add_argument("--save-capture", help="keep the screenshot and the targets in this folder")
    ap.add_argument("--from-capture", help="ask about a capture kept with --save-capture; no browser is opened")
    ap.add_argument("--no-browser-sandbox", action="store_true",
                    help="start Chromium without its sandbox (needed as root on Linux); it only opens this tool's own page")
    ap.add_argument("--min-hit-rate", type=float, help="exit code 1 when the hit rate of all targets is below this (0 to 1)")
    ap.add_argument("--min-edge-hit-rate", type=float, help="the same for the edge targets")
    ap.add_argument("--self-test", action="store_true", help="run against the fake model server with scripted clicks")
    a = ap.parse_args(argv)
    if a.repeats < 1:
        ap.error("--repeats must be at least 1")
    if a.coord_size and a.coords != "pixels":
        ap.error("--coord-size goes with --coords pixels")
    if a.from_capture and (a.viewport or a.save_capture):
        ap.error("--from-capture takes the capture as it was saved (no --viewport or --save-capture)")

    overrides = dict(a.settings)
    for key in ("temperature", "top_k", "top_p", "min_p", "max_tokens"):
        if getattr(a, key) is not None:
            overrides[key] = getattr(a, key)
    if a.no_thinking:
        overrides["thinking"] = False
    try:
        settings = agent_settings(overrides)
    except ValueError as e:
        ap.error(str(e))

    try:
        if a.from_capture:
            shot = load_capture(a.from_capture)
        else:
            w, h = a.viewport or (int(settings["viewport_width"]), int(settings["viewport_height"]))
            shot = take_capture(w, h, sandbox=not a.no_browser_sandbox)
    except (OSError, ValueError, RuntimeError, ImportError) as e:
        print(f"No screenshot of the grounding page: {e}", file=sys.stderr)
        return 1
    if a.save_capture:
        save_capture(a.save_capture, shot)

    if a.self_test:
        ok, text = self_test(shot, settings, a.coords, a.coord_size, a.prompt, a.tools)
        print(text)
        return 0 if ok else 1

    only = {t.strip() for t in a.targets.split(",") if t.strip()} if a.targets else None
    unknown = sorted((only or set()) - {t["name"] for t in shot["targets"]})
    if unknown:
        ap.error("unknown target(s): " + ", ".join(unknown))
    out = Path(a.out) if a.out else default_out(a.label)
    out.parent.mkdir(parents=True, exist_ok=True)
    info = server_info(a.url, a.api_key)
    count = len(only or shot["targets"]) * a.repeats
    print(f"asking for {count} click(s) on a {shot['width']}x{shot['height']} screenshot, coordinates {a.coords}, "
          f"server {a.url} ({info['model'] or 'model unknown'}) -> {out}", flush=True)
    rows = []
    stopped = False
    with open(out, "w", encoding="utf-8") as f:
        def on_row(row):
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            what = row["error"] or row["problem"] or (f"{'hit' if row['hit'] else 'MISS'}, {row['center_px']} px from the centre")
            print(f"  {row['repeat']} {row['target']}: {what}", flush=True)
        try:
            ask_all(shot, a.url, settings, a.api_key, a.coords, a.coord_size, a.prompt, a.tools, a.model, a.seed,
                    a.repeats, a.body, a.edge_px, a.label, only, on_row)
        except KeyboardInterrupt:
            stopped = True
            print(f"\nStopped with Ctrl+C after {len(rows)} request(s); summarising those.", flush=True)
    sample = build_body(shot, shot["targets"][0], settings, a.coords, a.prompt, a.tools, a.model, a.seed, a.body)
    summary = {"label": a.label, "url": a.url, "server": info, "stopped_early": stopped,
               "screenshot": [shot["width"], shot["height"]], "coords": a.coords,
               "coord_size": list(a.coord_size) if a.coord_size else None, "prompt": a.prompt, "tools": a.tools,
               "repeats": a.repeats, "edge_px": a.edge_px,
               # What every request carried besides its messages and tools: the model name and the sampling.
               "request": {k: v for k, v in sample.items() if k not in ("messages", "tools")}}
    summary.update(summarize(rows))
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print()
    print(table(rows, summary))
    failed = stopped or summary["request_errors"] > 0 or not rows
    for name, floor in (("all", a.min_hit_rate), ("edge", a.min_edge_hit_rate)):
        rate = summary[name]["hit_rate"]
        if floor is not None and (rate is None or rate < floor):
            print(f"The hit rate of {name} targets ({_s(rate)}) is below {floor}.")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
