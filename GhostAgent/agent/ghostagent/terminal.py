"""The terminal tools (Linux only): the model proposes a plan of commands, the user approves it in
the console, and the agent then runs it step by step, as the user and never as root. What a command
prints is kept whole in a file on this PC and given to the model in parts, marked as untrusted text."""

import codecs
import difflib
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import runstate
from .console import LiveLine, _ESCAPE_RE, c, clean, console_only, first_line, info, one_line, warn
from .guards import UNTRUSTED_TAG_RE, untrusted
from .linuxsys import IS_LINUX, linux_reaper_add
from .pagejs import READER_CHUNK, READER_MAX_CHUNK
from .paths import keep_private, log_only, pc_data_dir
from .questions import _keyboard, ask_console
from .runstate import STOP
from .steptrace import RUN_ID
from .termrules import (terminal_command_rules, terminal_escalation, terminal_escalation_message, terminal_parse_rules,
                        terminal_plan_problem, terminal_risk_tags)


# --------------------------------------------------------------------------------------------
# Never as root
# --------------------------------------------------------------------------------------------

TERMINAL_ROOT_MESSAGE = ("The terminal tool is off: GhostAgent is running as root, and it never runs commands as "
                         "root. Start it as a normal user.")
TERMINAL_ROOT_REFUSAL = ("Not run: GhostAgent is running as root, and the terminal tool never runs anything as "
                         "root. Do not try again; call answer and tell the user what you could not do.")


def _terminal_capabilities():
    """True when this process holds any of root's privileges without being root (Linux capabilities,
    in force or ready to be passed on to the programs it starts)."""
    try:
        with open("/proc/self/status", encoding="ascii", errors="replace") as f:
            for line in f:
                name, _, value = line.partition(":")
                if name in ("CapEff", "CapPrm", "CapAmb") and int(value.strip() or "0", 16):
                    return True
    except (OSError, ValueError):
        pass
    return False


def terminal_root_problem():
    """Why the terminal tools must not be used by this process, or None: it runs as root (its real or
    its effective user), or with some of root's privileges."""
    if not IS_LINUX:
        return "The terminal tool is off: it works on Linux only."
    if os.geteuid() == 0 or os.getuid() == 0 or _terminal_capabilities():
        return TERMINAL_ROOT_MESSAGE
    return None


# --------------------------------------------------------------------------------------------
# What a command prints: all of it, in a file on this PC, read back in parts
# --------------------------------------------------------------------------------------------

TERMINAL_OUTPUT_FOLDER = "terminal-output"
TERMINAL_INDEX_EVERY = 65536      # characters between two entries of an output's index
TERMINAL_HELD_MAX = 4096          # most characters kept back while an escape sequence may be unfinished
_TERMINAL_INTRODUCERS = "\x1b\x90\x98\x9b\x9d\x9e\x9f"


def terminal_output_dir():
    """Where the output of terminal commands is kept: on this PC, never on the stick."""
    return pc_data_dir() / TERMINAL_OUTPUT_FOLDER


def _terminal_pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


def terminal_forget_outputs(mine=True):
    """Delete the saved output of terminal commands: this run's (mine), or what runs that are gone left
    behind (a crash, a killed agent). Returns how many files went."""
    if not IS_LINUX:
        return 0
    folder = terminal_output_dir()
    own = f"{os.getpid()}-{RUN_ID}-"
    removed = 0
    try:
        names = os.listdir(folder)
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".txt"):
            continue
        if mine != name.startswith(own):
            continue
        if not mine:
            pid = name.split("-", 1)[0]
            if pid.isdigit() and int(pid) != os.getpid() and _terminal_pid_alive(int(pid)):
                continue  # another agent that is still running
        try:
            os.unlink(folder / name)
            removed += 1
        except OSError:
            pass
    try:
        os.rmdir(folder)  # only when nothing is left in it
    except OSError:
        pass
    return removed


class TerminalOutput:
    """Everything one command printed, as cleaned text in a file (UTF-8, mode 0600). feed() takes the
    bytes as they come; read(a, b) returns characters a to b without reading the rest (an index says at
    which byte every TERMINAL_INDEX_EVERY-th character starts)."""

    def __init__(self, number, path):
        self.number = number
        self.path = Path(path)
        self.chars = 0
        self.bytes = 0
        self.raw_bytes = 0
        self.not_text = 0      # characters that were not text: left out, or shown as U+FFFD
        self.header = ""       # the first line of the result this output belongs to
        self.index = [0]
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._held = ""
        self._tail = b""
        self._fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)

    def feed(self, data, final=False):
        """Add bytes the command printed. final: nothing more comes."""
        self.raw_bytes += len(data)
        text = self._decoder.decode(data, final)
        # Bytes that are no UTF-8 text come out as U+FFFD: counted, minus the ones the command printed itself.
        joined = self._tail + data
        self.not_text += max(0, text.count("�") - (joined.count(b"\xef\xbf\xbd") - self._tail.count(b"\xef\xbf\xbd")))
        self._tail = joined[-2:]
        text = self._held + text
        self._held = ""
        if not final:
            # An escape sequence (or a line end) cut in two by the pipe is cleaned once its rest is here.
            cut = max(text.rfind(ch) for ch in _TERMINAL_INTRODUCERS)
            if cut != -1 and len(text) - cut <= TERMINAL_HELD_MAX:
                m = _ESCAPE_RE.match(text, cut)
                if m is None or m.end() == len(text):
                    text, self._held = text[:cut], text[cut:]
            if not self._held and text.endswith("\r"):
                text, self._held = text[:-1], "\r"
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = clean(text)
        self.not_text += len(text) - len(cleaned)
        while cleaned:
            room = TERMINAL_INDEX_EVERY - self.chars % TERMINAL_INDEX_EVERY
            piece, cleaned = cleaned[:room], cleaned[room:]
            raw = piece.encode("utf-8", "replace")
            view = memoryview(raw)
            while view:
                view = view[os.write(self._fd, view):]
            self.chars += len(piece)
            self.bytes += len(raw)
            if self.chars % TERMINAL_INDEX_EVERY == 0:
                self.index.append(self.bytes)

    def close(self):
        if self._fd is not None:
            try:
                self.feed(b"", final=True)
            finally:
                os.close(self._fd)
                self._fd = None

    def read(self, a, b):
        """Characters a to b of the text (0 <= a <= b <= self.chars)."""
        a, b = max(0, min(a, self.chars)), max(0, min(b, self.chars))
        if b <= a:
            return ""
        first = a // TERMINAL_INDEX_EVERY
        last = (b + TERMINAL_INDEX_EVERY - 1) // TERMINAL_INDEX_EVERY
        end = self.index[last] if last < len(self.index) else self.bytes
        with open(self.path, "rb") as f:
            f.seek(self.index[first])
            text = f.read(end - self.index[first]).decode("utf-8", "replace")
        base = first * TERMINAL_INDEX_EVERY
        return text[a - base:b - base]

    def span(self, start=None, end=None):
        """(a, b): the characters a call asks for, by reader_mode's rules (start defaults to 0, end to
        start + READER_CHUNK, at most READER_MAX_CHUNK at a time); a negative start counts from the end."""
        def number(v, default):
            try:
                return int(float(v))
            except (TypeError, ValueError, OverflowError):
                return default
        a = number(start, 0)
        a = max(0, self.chars + a) if a < 0 else min(a, self.chars)
        b = number(end, a + READER_CHUNK)
        if b <= a:
            b = a + READER_CHUNK
        return a, min(b, a + READER_MAX_CHUNK, self.chars)

    def forget(self):
        try:
            self.close()
        except OSError:
            pass
        try:
            os.unlink(self.path)
        except OSError:
            pass


# --------------------------------------------------------------------------------------------
# Running one command
# --------------------------------------------------------------------------------------------

TERMINAL_KILL_GRACE_SECONDS = 3     # between SIGTERM and SIGKILL when a command is stopped
TERMINAL_DRAIN_SECONDS = 1          # how long output is still read once the shell has ended
TERMINAL_MIN_FREE_BYTES = 1 << 30   # a command is stopped when the disk its output goes to has less free
TERMINAL_SHELLS = ("/bin/bash", "/usr/bin/bash")

# The program between the agent and the shell. Before anything of the command runs it tells the
# kernel that this process and everything it starts may never gain privileges (PR_SET_NO_NEW_PRIVS:
# set-user-ID programs such as sudo, su and pkexec, and programs with file capabilities, then run
# without them, however they are named or reached), and drops what could be passed on. If that cannot
# be done, or the process is root after all, nothing runs. Then it becomes the shell. The command is
# an argument of its own ($2), never part of the shell's own text, so an open quote or a here-document
# in it cannot swallow anything; the trap writes the folder the shell ends in to the agent.
_TERMINAL_LAUNCH_CODE = r"""
import ctypes, os, sys
shell, command, fd = sys.argv[1], sys.argv[2], int(sys.argv[3])
def refuse(why):
    try:
        os.write(fd, ("!" + why + "\n").encode("ascii"))
    except OSError:
        pass
    os._exit(126)
if os.geteuid() == 0 or os.getuid() == 0:
    refuse("root")
try:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.restype = ctypes.c_int
    libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    libc.prctl(47, 4, 0, 0, 0)
    done = libc.prctl(38, 1, 0, 0, 0) == 0 and libc.prctl(39, 0, 0, 0, 0) == 1
except Exception:
    done = False
if not done:
    refuse("no_new_privs")
script = 'trap "pwd -P >&$1" EXIT; eval "$2"'
args = [shell, "--noprofile", "--norc"] if os.path.basename(shell) == "bash" else [shell]
try:
    os.execv(shell, args + ["-c", script, "ghostagent", str(fd), command])
except OSError:
    refuse("shell")
"""
_TERMINAL_REFUSALS = {
    "root": "not started: the command would have run as root",
    "no_new_privs": "not started: this system could not switch off the gaining of privileges for the command",
    "shell": "not started: the shell could not be started",
}


def terminal_shell():
    """The shell that runs the commands: bash, else /bin/sh. Never the user's own $SHELL: its language
    could differ from what the model writes and from what the rules can read."""
    for path in TERMINAL_SHELLS:
        if os.access(path, os.X_OK):
            return path
    return shutil.which("bash") or "/bin/sh"


def terminal_environment(base=None):
    """The environment for a command: the agent's own, minus what belongs to the agent and its model
    server (LLAMA_*, AIP_*, GHOSTAGENT_*, GHOST_*, PLAYWRIGHT_BROWSERS_PATH), minus the files a shell
    would read first (BASH_ENV, ENV) and the helpers that ask for a password in a window, plus what
    keeps programs from waiting for a screen or a keyboard that is not there."""
    env = {k: v for k, v in (os.environ if base is None else base).items()
           if not k.upper().startswith(("LLAMA_", "AIP_", "GHOSTAGENT_", "GHOST_"))
           and k not in ("PLAYWRIGHT_BROWSERS_PATH", "BASH_ENV", "ENV", "SUDO_ASKPASS", "SSH_ASKPASS", "PROMPT_COMMAND")}
    env.update(TERM="dumb", NO_COLOR="1", PAGER="cat", GIT_PAGER="cat", MANPAGER="cat", SYSTEMD_PAGER="cat",
               GIT_TERMINAL_PROMPT="0", SSH_ASKPASS_REQUIRE="never")
    return env


def _terminal_signal(pid, signum):
    """Send a signal to a command's process group (the command runs in a session of its own)."""
    try:
        os.killpg(pid, signum)
    except OSError:
        pass


def _terminal_size(n):
    return f"{n} B" if n < 1000 else f"{n / 1000:.1f} kB" if n < 1_000_000 else f"{n / 1_000_000:.1f} MB"


def _terminal_disk_low(folder):
    try:
        return shutil.disk_usage(folder).free < TERMINAL_MIN_FREE_BYTES
    except OSError:
        return False


def terminal_run_command(command, cwd, output, timeout=0, label="command"):
    """Run one command in a shell, as this user, and feed everything it prints (stdout and stderr, in
    the order written) to `output`. The command gets no input and no terminal, runs in a session of
    its own (Ctrl+C in the console does not reach it; it sets STOP, which stops the command here), and
    can never gain privileges (see _TERMINAL_LAUNCH_CODE). It is stopped, with everything it started
    in its process group, after `timeout` seconds (0 = no limit), when the user stops the task, when
    the disk is nearly full, and when the agent itself is ending.

    Returns {"state": "exit 0" | "exit N" | "ended by signal ..." | "stopped ..." | "not started ...",
    "ok": exit code 0, "seconds": how long it took, "cwd": the folder the shell ended in (None when
    unknown), "background": something it started still holds its output open}."""
    status_r, status_w = os.pipe()
    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", _TERMINAL_LAUNCH_CODE, terminal_shell(), command, str(status_w)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=cwd,
            env=terminal_environment(), start_new_session=True, pass_fds=(status_w,))
    except (OSError, ValueError) as e:
        os.close(status_r)
        os.close(status_w)
        return {"state": f"not started: {first_line(e)}", "ok": False, "seconds": 0.0, "cwd": None, "background": False}
    os.close(status_w)
    linux_reaper_add(proc.pid)  # ended with the agent, even when the agent is killed
    pipe = proc.stdout.fileno()
    os.set_blocking(pipe, False)
    t0 = time.monotonic()
    deadline = t0 + timeout if timeout and timeout > 0 else None
    disk_check = t0 + 1.0
    stopped = term_at = exited_at = None
    killed = background = False
    live = LiveLine()
    try:
        while True:
            now = time.monotonic()
            if stopped is None:
                if STOP.is_set():
                    stopped = "stopped by the user"
                elif deadline is not None and now >= deadline:
                    stopped = f"stopped after {timeout:g} s (time limit)"
                elif now >= disk_check:
                    disk_check = now + 1.0
                    if _terminal_disk_low(output.path.parent):
                        stopped = "stopped: this PC's disk is almost full"
                if stopped is not None:
                    _terminal_signal(proc.pid, signal.SIGTERM)
                    term_at = now
            elif not killed and now - term_at >= TERMINAL_KILL_GRACE_SECONDS:
                _terminal_signal(proc.pid, signal.SIGKILL)
                killed = True
            if exited_at is None and proc.poll() is not None:
                exited_at = now
            if exited_at is not None and (pipe is None or now - exited_at >= TERMINAL_DRAIN_SECONDS):
                background = pipe is not None  # the shell is gone, yet something still holds its output open
                break
            if pipe is None:
                time.sleep(0.1)
            elif select.select([pipe], [], [], 0.1)[0]:
                try:
                    data = os.read(pipe, 65536)
                except BlockingIOError:
                    data = None
                if data == b"":
                    pipe = None
                elif data:
                    output.feed(data)
            if now - t0 >= 1.0:
                live.show(f"{label} running ... {now - t0:.0f}s, {_terminal_size(output.raw_bytes)} (Ctrl+C stops it)")
    except BaseException:
        # The agent is ending (a second Ctrl+C, the terminal window closed, an error): the command goes too.
        _terminal_signal(proc.pid, signal.SIGTERM)
        try:
            proc.wait(TERMINAL_KILL_GRACE_SECONDS)
        except BaseException:
            pass
        _terminal_signal(proc.pid, signal.SIGKILL)
        try:
            proc.wait(1)
        except BaseException:
            pass
        raise
    finally:
        live.clear(100)
        if stopped is not None:
            _terminal_signal(proc.pid, signal.SIGKILL)  # whatever of its group outlived SIGTERM
        try:
            proc.stdout.close()
        except OSError:
            pass
        report = b""
        try:
            os.set_blocking(status_r, False)
            report = os.read(status_r, 65536)
        except OSError:
            pass
        os.close(status_r)
        try:
            output.close()
        except OSError:
            pass
    seconds = time.monotonic() - t0
    lines = [line for line in report.decode("utf-8", "replace").split("\n") if line]
    refusal = next((line[1:] for line in lines if line.startswith("!")), None)
    folder = lines[-1] if lines and refusal is None and os.path.isabs(lines[-1]) and os.path.isdir(lines[-1]) else None
    code = proc.returncode
    if refusal is not None and code == 126:
        state, ok = _TERMINAL_REFUSALS.get(refusal, "not started"), False
    elif stopped is not None:
        state, ok = stopped, False
    elif code is not None and code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = str(-code)
        state, ok = f"ended by signal {name}", False
    else:
        state, ok = f"exit {code}", code == 0
    return {"state": state, "ok": ok, "seconds": seconds, "cwd": folder, "background": background and stopped is None}


# --------------------------------------------------------------------------------------------
# The plan on the console: everything that would run, in full, before the user says yes
# --------------------------------------------------------------------------------------------

TERMINAL_ASK_SECONDS = 300   # longer than ASK_SECONDS: a plan takes reading
TERMINAL_WHY_SECONDS = 60
TERMINAL_ASK_ROUNDS = 12     # questions per plan (edits, a y where yes was needed) before it counts as no
TERMINAL_PREVIEW_LINES = 10
TERMINAL_REACH_LINE = ("They can reach everything your account can. Nothing runs as root. Stops at the first "
                       "command that fails.")
TERMINAL_TRICK_LINE = "Web pages can trick the agent: approve only commands you understand."


def _terminal_short_folder(folder):
    home = os.path.expanduser("~")
    folder = str(folder)
    if home and home != "/" and (folder == home or folder.startswith(home + os.sep)):
        return "~" + folder[len(home):]
    return folder


def _terminal_command_lines(prefix, command, note=""):
    """A command for the console, in full: its first line after `prefix`, the others under a gutter."""
    first, *rest = command.split("\n")
    return [prefix + first + note] + [" " * (len(prefix) - 2) + "| " + line for line in rest]


def terminal_plan_screen(task, goal, commands, folder, earlier=None):
    """The lines that show a plan to the user. Every command is there in full (terminal_plan_problem
    has made sure they can be read). earlier: the plan before this one, as {"done": [(command, how it
    ended)], "pending": [commands approved and not yet run]}; then the lines say what is new (+), what
    was approved before (=) and what is dropped (-)."""
    earlier = earlier or {"done": [], "pending": []}
    ran = {command for command, _ in earlier["done"]}
    lines = [f"The agent wants to {'change its plan of commands' if earlier['pending'] else 'run commands'} on this "
             f"computer, as you (folder: {_terminal_short_folder(folder)}).",
             "Your task was: " + one_line(clean(task), 300),
             "The agent's reason (written by the model): " + (one_line(clean(goal), 300) or "(none given)")]
    for command, ended in earlier["done"]:
        lines += _terminal_command_lines("   done      ", command, f"   ({ended})")

    def step(mark, j):
        tags = terminal_risk_tags(commands[j])
        note = (f"   [{', '.join(tags)}]" if tags else "") + ("   (ran before; runs again)" if commands[j] in ran else "")
        return _terminal_command_lines(f"    {mark:<5}{j + 1:>2}. ", commands[j], note)

    if earlier["pending"]:
        matcher = difflib.SequenceMatcher(None, earlier["pending"], commands, autojunk=False)
        for kind, i1, i2, j1, j2 in matcher.get_opcodes():
            if kind in ("delete", "replace"):
                for i in range(i1, i2):
                    lines += _terminal_command_lines("    -        ", earlier["pending"][i], "   (dropped)")
            if kind != "delete":
                for j in range(j1, j2):
                    lines += step("=" if kind == "equal" else "+ NEW", j)
    else:
        for j in range(len(commands)):
            lines += step("", j)
    return lines + [TERMINAL_REACH_LINE, TERMINAL_TRICK_LINE]


def terminal_plan_commands(value):
    """The commands of a terminal_plan call as a list of texts, or None when they are not that. A
    model sometimes sends the list as JSON text, or one command as plain text."""
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                value = json.loads(text)
            except ValueError:
                value = [value]
        else:
            value = [value] if text else []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        return None
    return list(value)


def terminal_observation(url):
    """The observation that starts a step after one that only used the terminal: text, no screenshot
    (the page did not change, and a screenshot costs the model's context and the server's cache)."""
    where = f" The browser is still at {one_line(clean(str(url)), 300)}." if url else ""
    return {"role": "user", "content": [{
        "type": "text",
        "text": f"<observation>\nNo new screenshot: the last step used the terminal.{where}\n</observation>"}]}


class TerminalBlocked(Exception):
    """A run nobody attends asked for commands that the terminal_rules do not cover: nothing ran, and
    the task ends here. uncovered: [(command, why)]."""

    def __init__(self, uncovered):
        self.uncovered = list(uncovered)
        super().__init__(self.answer())

    def answer(self):
        lines = [f"- {one_line(command, 300)} ({why})" for command, why in self.uncovered]
        return ("Blocked: nobody is at the console to approve terminal commands, and these are not inside the "
                "pre-approved rules (terminal_rules), so nothing was run:\n" + "\n".join(lines))


class Terminal:
    """The terminal tools of one agent: the approved plan of the current task, the folder the next
    command starts in, and what the commands of this conversation printed.

    ask: asks the user (questions.ask_console's signature and results), runner: runs one command
    (terminal_run_command's); tests put their own in."""

    def __init__(self, settings, ask=None, runner=None):
        self.s = settings
        self.rules = terminal_parse_rules(settings.get("terminal_rules") or [])
        self._ask = ask
        self._runner = runner
        self.task = ""
        self.cwd = None        # None = the home folder
        # {"goal", "steps": [{"command", "ended", "output"}], "next": index of the step that runs next,
        #  "ended": why nothing more of it runs, "how": approved by the "user" or by the "rules",
        #  "before": [(command, how it ended)] of this task's earlier plans}
        self.plan = None
        self.outputs = {}      # number -> TerminalOutput
        self.count = 0

    # ---- the task and the conversation ----

    def begin_task(self, task):
        self.task = str(task or "")
        self.plan = None

    def end_task(self):
        """An approval lasts for one task: the next one asks again."""
        self.plan = None

    def new_conversation(self):
        """Nothing of the old conversation stays: no plan, no folder, and no saved output."""
        self.plan = None
        self.cwd = None
        for output in self.outputs.values():
            output.forget()
        self.outputs = {}

    def folder(self):
        folder = self.cwd or os.path.expanduser("~")
        return folder if os.path.isdir(folder) else os.getcwd()

    # ---- the three tools ----

    def execute(self, name, args):
        """Run one terminal tool call. Returns (text for the model, whether it did what was asked).
        Raises TerminalBlocked when nobody attends the run and the plan is outside the rules."""
        if terminal_root_problem():
            self.plan = None
            return TERMINAL_ROOT_REFUSAL, False
        args = args if isinstance(args, dict) else {}
        if name == "terminal_plan":
            return self._plan(args)
        if name == "terminal_run":
            return self._run(args)
        if name == "terminal_read":
            return self._read(args)
        return f"Error: unknown terminal tool {name}", False

    def attended(self):
        """True when a person can be asked about a plan."""
        return not runstate.HEADLESS and (self._ask is not None or _keyboard() is not None)

    def _question(self, question, prefill="", timeout=None):
        timeout = TERMINAL_ASK_SECONDS if timeout is None else timeout
        return (self._ask or ask_console)(question, prefill=prefill, timeout=timeout)

    def _earlier(self):
        plan = self.plan
        if plan is None:
            return {"done": [], "pending": []}
        done = plan["before"] + [(s["command"], s["ended"]) for s in plan["steps"] if s["ended"]]
        pending = [] if plan["ended"] else [s["command"] for s in plan["steps"][plan["next"]:]]
        return {"done": done, "pending": pending}

    def _plan(self, args):
        commands = terminal_plan_commands(args.get("commands"))
        if commands is None:
            return "terminal_plan needs commands: a list of shell commands, one per step, each as text.", False
        goal = str(args.get("goal") or "").strip()
        problem = terminal_plan_problem(commands)
        if problem is None:
            word = next(filter(None, map(terminal_escalation, commands)), None)
            problem = terminal_escalation_message(word) if word else None
        if problem:
            return problem, False
        earlier = self._earlier()
        if earlier["pending"] and commands == earlier["pending"]:
            self._set_plan(goal, commands, self.plan["how"])
            return ("These commands are already approved and none of them has run yet. Step 1 is: "
                    f"{one_line(commands[0], 300)}\nCall terminal_run with step=1."), True
        if not self.attended():
            return self._plan_by_rules(goal, commands)
        verdict, commands, said = self._ask_about(goal, commands, earlier)
        if verdict == "unattended":
            return self._plan_by_rules(goal, commands)
        if verdict == "approved" or verdict == "changed":
            self._set_plan(goal, commands, "user")
            log_only(f"  terminal plan approved ({len(commands)} commands)")
            return self._approved_text("Plan approved by the user" + (", who changed it" if verdict == "changed" else ""),
                                       commands), True
        self.plan = None  # a no to the new plan ends the old one too: nothing more runs without a new yes
        if verdict == "stopped":
            return "Not run: the user stopped the task.", False
        if verdict == "timeout":
            return (f"Nobody answered within {TERMINAL_ASK_SECONDS} s, so the plan is not approved and nothing was "
                    "run. Call answer and tell the user what you wanted to run and why."), False
        text = "The user did not approve the plan, so nothing was run, and no earlier plan is approved any more."
        if said:
            text += " The user said: " + json.dumps(one_line(said, 500), ensure_ascii=False)
        return text + " Do not send the same plan again: change it as the user wants, or call answer.", False

    def _plan_by_rules(self, goal, commands):
        covered, uncovered = [], []
        for command in commands:
            used, why = terminal_command_rules(command, self.rules)
            if used is None:
                uncovered.append((command, why))
            else:
                covered.append((command, used))
        if uncovered:
            self.plan = None
            raise TerminalBlocked(uncovered)
        info("Terminal plan inside the pre-approved rules (terminal_rules), so it runs without a question:")
        for n, (command, used) in enumerate(covered, 1):
            for line in _terminal_command_lines(f"    {n:>2}. ", command, "   (rule: " + "; ".join(dict.fromkeys(used)) + ")"):
                print(c("  " + clean(line), "37"), flush=True)
        self._set_plan(goal, commands, "rules")
        return self._approved_text("Plan inside the pre-approved rules", commands), True

    def _set_plan(self, goal, commands, how):
        self.plan = {"goal": goal, "steps": [{"command": command, "ended": None, "output": None} for command in commands],
                     "next": 0, "ended": None, "how": how, "before": self._earlier()["done"]}

    @staticmethod
    def _approved_text(head, commands):
        n = len(commands)
        first = f"{head} ({n} step{'' if n == 1 else 's'}): " + one_line("; ".join(commands), 200)
        steps = "\n".join(f"{k}. {command}" for k, command in enumerate(commands, 1))
        return (f"{first}\n{steps}\nNow call terminal_run with step=1. Steps run in order, one per call, and the plan "
                "stops at the first command that fails.")

    def _show(self, goal, commands, earlier):
        print()
        lines = terminal_plan_screen(self.task, goal, commands, self.folder(), earlier)
        for k, line in enumerate(lines):
            command = 3 <= k < len(lines) - 2
            print(c("  " + clean(line), "1" if command else "33"), flush=True)

    def _ask_about(self, goal, commands, earlier):
        """Show the plan and ask. Returns (verdict, the commands as they now are, what the user said):
        approved, changed (approved after the user edited it), denied, timeout, stopped or unattended."""
        commands = list(commands)
        changed = False
        show = True
        for _ in range(TERMINAL_ASK_ROUNDS):
            tagged = any(terminal_risk_tags(command) for command in commands)
            if show:
                self._show(goal, commands, earlier)
            show = True
            n = len(commands)
            what = "it" if n == 1 else f"these {n} commands" if earlier["done"] or earlier["pending"] else "them"
            text, how = self._question(f"Run {what}? " + ("[yes/N/e = edit] (type the whole word yes)" if tagged
                                                         else "[y/N/e = edit]"))
            if how in ("unattended", "stopped", "timeout"):
                return how, commands, None
            word = (text or "").strip().lower()
            if how == "answered" and (word == "yes" or (word == "y" and not tagged)):
                return ("changed" if changed else "approved"), commands, None
            if how == "answered" and word == "y":
                warn("Some of these commands are marked in brackets. Type the whole word yes to run them.")
                show = False
                continue
            if how == "answered" and word in ("e", "edit"):
                edited, how = self._edit(commands)
                if how in ("stopped", "timeout"):
                    return how, commands, None
                if edited is not None:
                    if not edited:
                        return "denied", commands, "I removed every step of the plan."
                    commands, changed = edited, True
                continue
            said = None
            if how == "answered":
                said, how = self._question("Tell the agent why (or just press Enter):", timeout=TERMINAL_WHY_SECONDS)
                if how == "stopped":
                    return "stopped", commands, None
            return "denied", commands, (said or "").strip() or None
        return "denied", commands, None

    def _edit(self, commands):
        """Let the user change or drop one step. Returns (the new commands or None for no change, how
        the last question ended)."""
        n = len(commands)
        text, how = self._question(f"Which step do you want to change or drop (1-{n})?")
        if how != "answered":
            return None, how
        try:
            k = int((text or "").strip())
        except ValueError:
            k = 0
        if not 1 <= k <= n:
            warn(f"There is no step {(text or '').strip()!r}.")
            return None, how
        old = commands[k - 1]
        if "\n" in old:
            text, how = self._question(f"Step {k} has several lines and cannot be edited here. Drop it? [y/N]")
            if how != "answered" or (text or "").strip().lower() not in ("y", "yes"):
                return None, how
            new = ""
        else:
            text, how = self._question(f"Step {k} (an empty line drops it):", prefill=old)
            if how != "answered":
                return None, how
            new = (text or "").strip()
        edited = commands[:k - 1] + ([new] if new else []) + commands[k:]
        if not edited:
            return [], how
        problem = terminal_plan_problem(edited)
        word = next(filter(None, map(terminal_escalation, edited)), None)
        if word:
            problem = f"The terminal tool never runs anything as root, or outside its limits ({word})."
        if problem:
            warn(f"The change was not taken: {problem}")
            return None, how
        return edited, how

    def _run(self, args):
        plan = self.plan
        if plan is None:
            return ("There is no approved plan. Call terminal_plan first with the commands you intend to run; "
                    "terminal_run only runs steps of a plan the user approved."), False
        steps, k = plan["steps"], plan["next"]
        if plan["ended"]:
            return (f"The plan ended: {plan['ended']}. Nothing more of it runs. To run more commands, call "
                    "terminal_plan with a new plan."), False
        if k >= len(steps):
            return ("Every step of the approved plan has run. To run more commands, call terminal_plan with a new "
                    "plan."), False
        try:
            step = int(float(args.get("step")))
        except (TypeError, ValueError, OverflowError):
            return f"terminal_run needs step: the number of the step to run. The next step is {k + 1}.", False
        if step != k + 1:
            if 1 <= step <= k:
                return (f"Step {step} already ran (output {steps[step - 1]['output']}); terminal_read returns what it "
                        f"printed. Each step runs once, in order: the next is step {k + 1}. To run a command again, "
                        "call terminal_plan with a new plan."), False
            if not 1 <= step <= len(steps):
                return (f"The approved plan has {len(steps)} step{'' if len(steps) == 1 else 's'}; the next is step "
                        f"{k + 1}. To run something else, call terminal_plan with the revised plan."), False
            return f"Steps run in order: the next is step {k + 1}, not step {step}.", False
        command = steps[k]["command"]
        given = args.get("command")
        if given is not None and str(given).strip() != command.strip():
            return (f"Step {step} of the approved plan is: {command}\nTo run something else, call terminal_plan with "
                    "the revised plan."), False
        if plan["how"] == "rules":
            # Checked once more at the moment it runs (the plan was only ever approved by the rules).
            used, why = terminal_command_rules(command, self.rules)
            if used is None:
                self.plan = None
                raise TerminalBlocked([(command, why)])
        try:
            output = self._new_output()
        except OSError as e:
            return f"Not run: the command's output could not be kept on this PC ({first_line(e)}).", False
        if _terminal_disk_low(output.path.parent):
            output.forget()
            del self.outputs[output.number]
            return ("Not run: this PC's disk has less than 1 GiB free, and everything a command prints is kept. "
                    "Call answer and tell the user."), False
        label = f"step {step} of {len(steps)}"
        output.header = UNTRUSTED_TAG_RE.sub("", f"Output {output.number} ({label}, not finished) of: {one_line(command, 150)}")
        for line in _terminal_command_lines(f"    runs:   {label}: ", command):
            print(c(clean(line), "36"), flush=True)
        folder = self.folder()
        try:
            timeout = float(self.s.get("terminal_timeout_seconds") or 0)
        except (TypeError, ValueError):
            timeout = 0.0
        result = (self._runner or terminal_run_command)(command, folder, output, timeout=timeout, label=label)
        output.close()
        if result.get("cwd"):
            self.cwd = result["cwd"]
        steps[k]["ended"], steps[k]["output"] = result["state"], output.number
        if result["ok"]:
            plan["next"] = k + 1
        else:
            plan["ended"] = f"step {step} failed ({result['state']})"
        header = (f"Output {output.number} ({label}, {result['state']}, {result['seconds']:.1f} s, {output.chars} "
                  f"characters) of: {one_line(command, 150)}")
        output.header = UNTRUSTED_TAG_RE.sub("", header)
        print(c(f"    {label}: {result['state']} ({result['seconds']:.1f} s, {output.chars} characters, output "
                f"{output.number})", "90" if result["ok"] else "33"), flush=True)
        self._preview(output)
        notes = []
        if output.not_text:
            notes.append(f"{output.not_text} character{'' if output.not_text == 1 else 's'} of the output were not text "
                         "and were left out or are shown as �.")
        if result.get("background"):
            notes.append("A background process the command started is still running; it is ended when GhostAgent "
                         "closes.")
        if self.cwd and self.cwd != folder:
            notes.append(f"The next command starts in the folder {self.cwd}.")
        if not result["ok"]:
            notes.append(f"The plan stops here, because step {step} did not succeed: the remaining steps will not "
                         "run. To go on, call terminal_plan with a revised plan, or call answer.")
        elif plan["next"] >= len(steps):
            notes.append("That was the last step of the plan.")
        else:
            notes.append(f"Next: terminal_run with step={plan['next'] + 1}.")
        return self._part(output, None, None, notes), bool(result["ok"])

    def _new_output(self):
        folder = keep_private(terminal_output_dir())
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.count += 1
        output = TerminalOutput(self.count, folder / f"{os.getpid()}-{RUN_ID}-{self.count}.txt")
        self.outputs[self.count] = output
        return output

    def _preview(self, output):
        """The start and the end of what a command printed, for the person at the console only (never
        the console log): every line behind a gutter, so that output cannot pass for the agent's own
        lines or for a question."""
        if not output.chars:
            return
        def lines(a, b):
            found = output.read(a, b).split("\n")
            return found[:-1] if found and found[-1] == "" else found

        shown = lines(0, 4000)
        if output.chars > 4000 or len(shown) > 2 * TERMINAL_PREVIEW_LINES:
            tail = lines(max(0, output.chars - 4000), output.chars)[-TERMINAL_PREVIEW_LINES:]
            shown = shown[:TERMINAL_PREVIEW_LINES] + ["..."] + tail
        for line in shown:
            console_only(c("    | " + clean(line)[:200], "90"))

    def _part(self, output, start, end, notes=()):
        """A part of an output as the model gets it: the output's first line (written here, and what is
        left when an old result is shortened), the text marked as untrusted, where the part lies in the
        whole, and how to get the rest."""
        a, b = output.span(start, end)
        total = output.chars
        lines = [output.header]
        if not total:
            lines.append("[The command printed nothing.]")
        else:
            lines.append(untrusted(output.read(a, b)))
            if a == 0 and b == total:
                lines.append(f"[Showing all {total} characters]")
            else:
                where = f"[Showing chars {a}-{b} of {total} total]"
                if b < total:
                    last = max(b, total - READER_CHUNK)
                    where += (f" For the next part, call terminal_read with output={output.number} and start={b}"
                              + (f"; the last part starts at {last}." if last > b else "."))
                lines.append(where)
        return "\n".join(lines + list(notes))

    def _read(self, args):
        if not self.outputs:
            return "No command has run in this conversation yet, so there is no output to read.", False
        number = args.get("output")
        try:
            number = max(self.outputs) if number in (None, "") else int(float(number))
        except (TypeError, ValueError, OverflowError):
            number = None
        output = self.outputs.get(number)
        if output is None:
            return (f"There is no output {args.get('output')!r}. The outputs of this conversation are: "
                    + ", ".join(str(n) for n in sorted(self.outputs)) + "."), False
        try:
            return self._part(output, args.get("start"), args.get("end")), True
        except OSError as e:
            return f"Output {number} could not be read ({first_line(e)}).", False
