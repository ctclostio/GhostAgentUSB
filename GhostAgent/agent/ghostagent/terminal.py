"""The terminal tools (Linux only): the model proposes a plan of commands, the user approves it in
the console (once for the whole run of the agent, or plan by plan: terminal_approval), and the agent
then runs it at once, step by step, as the user and never as root. What a command prints is kept whole in a
file on this PC and given to the model in parts, marked as untrusted text."""

import codecs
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
from .linuxsys import IS_LINUX, LINUX_SHELLS, linux_reaper_add, linux_shell
from .pagejs import READER_CHUNK, READER_MAX_CHUNK
from .paths import keep_private, log_only, pc_data_dir
from .questions import _keyboard, ask_console
from .runstate import STOP
from .settings import terminal_session_mode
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

# The program between the agent and the shell. Before anything of the command runs it tells the
# kernel that this process and everything it starts may never gain privileges (PR_SET_NO_NEW_PRIVS:
# set-user-ID programs such as sudo, su and pkexec, and programs with file capabilities, then run
# without them, however they are named or reached), and drops what could be passed on. If that cannot
# be done, or the process is root after all, nothing runs. Then it becomes the shell. The command is
# an argument of its own ($1), never part of the shell's own text, so an open quote or a here-document
# in it cannot swallow anything.
#
# The shell writes the folder it ends in to a file of the agent's: after the command, and from an EXIT
# trap when the command exits by itself. By the file's path and never through a descriptor, because
# every descriptor number is the command's to use (exec 3>log.txt). The report is made in a subshell
# by the shell's own pwd, not by a function or alias of the command, and only of a folder that is the
# one the shell is really in (bash remembers the name of a folder that was moved away). Nothing is written when the
# command left no shell to do it (exec, its own EXIT trap and then exit, set -n, a signal): the agent
# then knows that it does not know the folder.
_TERMINAL_LAUNCH_CODE = r"""
import ctypes, os, shlex, signal, sys
shell, command, fd, folder_file = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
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
os.set_inheritable(fd, False)  # only for refuse(): the shell gets no descriptor of the agent's
# Python starts with these two ignored, and what is ignored stays so in the shell and all it runs: the
# writer of "yes | head -1" would not end with its reader.
for sig in (signal.SIGPIPE, signal.SIGXFSZ):
    signal.signal(sig, signal.SIG_DFL)
report = (r'(\unset -f command && d=$(\command pwd -P) && \command [ "$d" -ef . ] && \command printf "%s\n" "$d" >|'
          + shlex.quote(folder_file) + ') || :')
script = ('trap ' + shlex.quote('{ ' + report + '; } 2>/dev/null') + ' EXIT; eval "$1"; '
          '{ set -- "$?"; ' + report + '; } 2>/dev/null; exit "$1"')
args = [shell, "--noprofile", "--norc"] if os.path.basename(shell) == "bash" else [shell]
try:
    os.execv(shell, args + ["-c", script, "ghostagent", command])
except OSError:
    refuse("shell")
"""
_TERMINAL_REFUSALS = {
    "root": "not started: the command would have run as root",
    "no_new_privs": "not started: this system could not switch off the gaining of privileges for the command",
    "shell": "not started: the shell could not be started",
}


TERMINAL_SHELLS = LINUX_SHELLS


def terminal_shell():
    """The shell that runs the commands: bash, else /bin/sh (see linux_shell)."""
    return linux_shell(TERMINAL_SHELLS)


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


def _terminal_folder_report(path):
    """The folder a shell reported in this file (see _TERMINAL_LAUNCH_CODE), or None when there is no
    whole report of a folder that exists, or its name cannot be shown (a line break, bytes that are no
    text). The file is deleted."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            folder = os.read(fd, 65536).decode("utf-8")
        finally:
            os.close(fd)
    except (OSError, ValueError):
        folder = ""
    try:
        os.unlink(path)
    except OSError:
        pass
    if folder.count("\n") != 1 or not folder.endswith("\n"):
        return None
    folder = folder[:-1]
    return folder if os.path.isabs(folder) and os.path.isdir(folder) else None


def terminal_run_command(command, cwd, output, timeout=0, label="command"):
    """Run one command in a shell, as this user, and feed everything it prints (stdout and stderr, in
    the order written) to `output`. The command gets no input and no terminal, runs in a session of
    its own (Ctrl+C in the console does not reach it; it sets STOP, which stops the command here), and
    can never gain privileges (see _TERMINAL_LAUNCH_CODE). It is stopped, with everything it started
    in its process group, after `timeout` seconds (0 = no limit), when the user stops the task, when
    the disk is nearly full, and when the agent itself is ending.

    Returns {"state": "exit 0" | "exit N" | "ended by signal ..." | "stopped ..." | "not started ...",
    "ok": exit code 0, "seconds": how long it took, "cwd": the folder the shell ended in (None when
    unknown), "cwd_lost": the command ran and that folder is unknown or gone, so nothing may go on as
    if it were known, "background": something it started still holds its output open}."""
    folder_file = output.path.with_name(output.path.stem + "-folder.txt")
    status_r, status_w = os.pipe()
    try:
        os.close(os.open(folder_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600))
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", _TERMINAL_LAUNCH_CODE, terminal_shell(), command, str(status_w),
             str(folder_file)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=cwd,
            env=terminal_environment(), start_new_session=True, pass_fds=(status_w,))
    except (OSError, ValueError) as e:
        os.close(status_r)
        os.close(status_w)
        _terminal_folder_report(folder_file)
        return {"state": f"not started: {first_line(e)}", "ok": False, "seconds": 0.0, "cwd": None, "cwd_lost": False,
                "background": False}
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
            if exited_at is None and proc.poll() is not None:
                exited_at = now
            if stopped is None:
                if STOP.is_set():
                    stopped = "stopped by the user"
                elif deadline is not None and now >= deadline and exited_at is None:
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
        folder = _terminal_folder_report(folder_file)
        try:
            output.close()
        except OSError:
            pass
    seconds = time.monotonic() - t0
    refusal = report.decode("ascii", "replace").strip()[1:]  # (empty when the shell was started)
    code = proc.returncode
    if refusal:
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
    return {"state": state, "ok": ok, "seconds": seconds, "cwd": folder, "cwd_lost": folder is None and not refusal,
            "background": background and stopped is None}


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
# terminal_approval "session": the one question of a run of the agent, and what a yes to it covers.
TERMINAL_SESSION_LINE = ("A yes covers these and every later terminal command in this session, without further "
                         "questions.")
TERMINAL_SESSION_TRICK_LINE = ("Web pages can trick the agent: after a yes, watch what it runs. Ctrl+C stops it; "
                               "/terminal off makes it ask again.")
TERMINAL_SESSION_QUESTION = "Allow terminal commands for this session?"
TERMINAL_SESSION_NOTE = ("The user allowed terminal commands for this session: a later plan runs without another "
                         "question, so do not ask the user to approve one.")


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


def terminal_plan_screen(task, goal, commands, folder, done=None, session=False):
    """The lines that show a plan to the user. Every command is there in full (terminal_plan_problem
    has made sure they can be read). done: [(command, how it ended)] of the plans this task ran
    before, shown above the new commands. session: the question under these lines is the one of
    terminal_approval "session", so the last lines say what a yes to it covers (three lines then,
    not two)."""
    done = list(done or [])
    ran = {command for command, _ in done}
    lines = [f"The agent wants to run {'more ' if done else ''}commands on this computer, as you (folder: "
             f"{_terminal_short_folder(folder)}).",
             "Your task was: " + one_line(clean(task), 300),
             "The agent's reason (written by the model): " + (one_line(clean(goal), 300) or "(none given)")]
    for command, ended in done:
        lines += _terminal_command_lines("   done      ", command, f"   ({ended})")
    for j, command in enumerate(commands):
        tags = terminal_risk_tags(command)
        note = (f"   [{', '.join(tags)}]" if tags else "") + ("   (ran before; runs again)" if command in ran else "")
        lines += _terminal_command_lines(f"         {j + 1:>2}. ", command, note)
    if session:
        return lines + [TERMINAL_REACH_LINE, TERMINAL_SESSION_LINE, TERMINAL_SESSION_TRICK_LINE]
    return lines + [TERMINAL_REACH_LINE, TERMINAL_TRICK_LINE]


def terminal_inline_shares(lengths, budget):
    """How many characters of each output go into one result of `budget` characters in all: every
    output whole when they fit; otherwise the short ones whole and the long ones an equal share of
    what is left."""
    shares = [0] * len(lengths)
    left = sorted(range(len(lengths)), key=lambda i: lengths[i])
    while left:
        i = left.pop(0)
        shares[i] = min(lengths[i], budget // (len(left) + 1))
        budget -= shares[i]
    return shares


def terminal_session_lines(goal, commands, folder):
    """The lines that show a plan nobody is asked about, because the user allowed terminal commands
    for this session: every command in full, with its notes, before the first of them runs."""
    lines = ["Terminal plan, as you (folder: " + _terminal_short_folder(folder) + "). You allowed terminal commands "
             "for this session, so it runs without a question. Ctrl+C stops it.",
             "The agent's reason (written by the model): " + (one_line(clean(goal), 300) or "(none given)")]
    for n, command in enumerate(commands, 1):
        tags = terminal_risk_tags(command)
        lines += _terminal_command_lines(f"    {n:>2}. ", command, f"   [{', '.join(tags)}]" if tags else "")
    return lines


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
    """The terminal tools of one agent: the plans of the current task and how their commands ended,
    the folder the next command starts in, what the commands of this conversation printed, and
    whether the user allowed terminal commands for this session (terminal_approval "session"; a
    session is one run of the agent, so that yes outlasts tasks and conversations).

    ask: asks the user (questions.ask_console's signature and results), runner: runs one command
    (terminal_run_command's); tests put their own in."""

    def __init__(self, settings, ask=None, runner=None):
        self.s = settings
        self.rules = terminal_parse_rules(settings.get("terminal_rules") or [])
        self._ask = ask
        self._runner = runner
        self.task = ""
        self.cwd = None        # None = the home folder
        # The last plan that was allowed to run: {"goal", "steps": [{"command", "ended", "output"}],
        #  "ended": why not all of it ran (None when it did), "how": allowed by the "user", by the
        #  "rules", or by the user's yes for the whole "session"}
        self.plan = None
        self.done = []         # [(command, how it ended)] of this task's plans, in the order they ran
        self.outputs = {}      # number -> TerminalOutput
        self.count = 0
        self.session_granted = False  # the user said yes to terminal commands for this run of the agent

    # ---- the task and the conversation ----

    def begin_task(self, task):
        self.task = str(task or "")
        self.plan = None
        self.done = []

    def end_task(self):
        self.plan = None
        self.done = []

    def session_mode(self):
        """True when one yes covers the whole session (terminal_approval "session")."""
        return terminal_session_mode(self.s)

    def withdraw_session(self):
        """Take back the user's yes for this session (/terminal off): the next plan asks again.
        Returns whether there was one."""
        granted, self.session_granted = self.session_granted, False
        return granted

    def new_conversation(self):
        """Nothing of the old conversation stays: no plan, no folder, and no saved output."""
        self.plan = None
        self.done = []
        self.cwd = None
        for output in self.outputs.values():
            output.forget()
        self.outputs = {}

    def folder(self):
        return next((folder for folder in (self.cwd, os.path.expanduser("~")) if folder and os.path.isdir(folder)),
                    None) or os.getcwd()

    # ---- the two tools ----

    def execute(self, name, args):
        """Run one terminal tool call. Returns (text for the model, whether it did what was asked).
        Raises TerminalBlocked when nobody attends the run and the plan is outside the rules."""
        if terminal_root_problem():
            self.plan = None
            return TERMINAL_ROOT_REFUSAL, False
        args = args if isinstance(args, dict) else {}
        if name == "terminal_plan":
            return self._plan(args)
        if name == "terminal_read":
            return self._read(args)
        return f"Error: unknown terminal tool {name}", False

    def attended(self):
        """True when a person can be asked about a plan."""
        return not runstate.HEADLESS and (self._ask is not None or _keyboard() is not None)

    def _question(self, question, prefill="", timeout=None):
        timeout = TERMINAL_ASK_SECONDS if timeout is None else timeout
        return (self._ask or ask_console)(question, prefill=prefill, timeout=timeout)

    def _plan(self, args):
        """A plan of commands: checked, allowed (by the user's answer, by their yes for the session,
        or by the rules) or not, and then carried out at once, step by step."""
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
        if not self.attended():
            return self._plan_by_rules(goal, commands)  # (a yes for the session never counts here)
        session = self.session_mode()
        if session and self.session_granted:
            return self._plan_by_session(goal, commands)
        verdict, commands, said = self._ask_about(goal, commands, session)
        if verdict == "unattended":
            return self._plan_by_rules(goal, commands)
        if verdict == "approved" or verdict == "changed":
            head = "Plan approved by the user" + (", who changed it" if verdict == "changed" else "")
            if session:
                self.session_granted = True
                log_only(f"  terminal commands allowed for this session; plan approved ({len(commands)} commands)")
                return self._carry_out(head, goal, commands, "session", TERMINAL_SESSION_NOTE)
            log_only(f"  terminal plan approved ({len(commands)} commands)")
            return self._carry_out(head, goal, commands, "user")
        self.plan = None
        if verdict == "stopped":
            return "Not run: the user stopped the task.", False
        if verdict == "timeout":
            return (f"Nobody answered within {TERMINAL_ASK_SECONDS} s, so the plan is not approved and nothing was "
                    "run. Call answer and tell the user what you wanted to run and why."), False
        text = "The user did not approve the plan, so nothing was run."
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
        return self._carry_out("Plan inside the pre-approved rules", goal, commands, "rules")

    def _plan_by_session(self, goal, commands):
        """A plan after the user's yes for this session: shown in full, and it runs without a question."""
        if STOP.is_set():
            self.plan = None
            return "Not run: the user stopped the task.", False
        print()
        for k, line in enumerate(terminal_session_lines(goal, commands, self.folder())):
            print(c("  " + clean(line), "1" if k >= 2 else "33"), flush=True)
        return self._carry_out("Plan accepted (the user allowed terminal commands for this session)", goal, commands,
                               "session")

    def _carry_out(self, head, goal, commands, how, note=""):
        """Run the commands of a plan that was allowed, in order, and stop at the first that does not
        succeed (the folder carries over, so a later command must not run after a failed cd). Returns
        the result of the terminal_plan call: a first line written here (the notes of the history
        keep it), then for every step how it ended and what it printed, marked as untrusted text.
        All of the output is kept; READER_CHUNK characters of it are in the result, shared between
        the steps, and terminal_read returns the rest."""
        n = len(commands)
        self.plan = plan = {"goal": goal, "steps": [{"command": command, "ended": None, "output": None} for command in commands],
                            "ended": None, "how": how}
        ran = []  # (the step's output or None when it could not start, notes about it)
        for k in range(n):
            output, notes, ok = self._run_step(k)
            ran.append((output, notes))
            if not ok:
                break
        failed = len(ran) if plan["ended"] else 0
        ended = f"stopped at step {failed}: {plan['steps'][failed - 1]['ended']}" if failed else "all ran"
        lines = [UNTRUSTED_TAG_RE.sub("", f"{head} ({n} step{'' if n == 1 else 's'}, {ended}): "
                                          + one_line("; ".join(commands), 200))]
        shares = iter(terminal_inline_shares([output.chars for output, _ in ran if output is not None], READER_CHUNK))
        for k, (output, notes) in enumerate(ran):
            if output is None:
                lines += notes
                continue
            share = next(shares)
            if share >= output.chars:
                lines.append(self._part(output, 0, output.chars, notes))
            elif plan["ended"] and k == len(ran) - 1:
                # A command that failed usually says why at its end.
                lines.append(self._part(output, output.chars - share, output.chars, [
                    f"Only the end of output {output.number} is shown. For its start, call terminal_read with "
                    f"output={output.number} and start=0."] + notes))
            else:
                lines.append(self._part(output, 0, share, notes))
        if failed:
            rest = "" if failed == n else (f" Step {n} was not run." if failed == n - 1
                                           else f" Steps {failed + 1} to {n} were not run.")
            lines.append(f"The plan stopped at step {failed}, which did not succeed.{rest} To go on, call terminal_plan "
                         "with the commands still to run, or call answer.")
        else:
            lines.append("The command succeeded." if n == 1 else f"All {n} steps succeeded.")
        if note:
            lines.append(note)
        return "\n".join(lines), not failed

    def _show(self, goal, commands, session=False):
        print()
        lines = terminal_plan_screen(self.task, goal, commands, self.folder(), self.done, session)
        for k, line in enumerate(lines):
            command = 3 <= k < len(lines) - (3 if session else 2)
            print(c("  " + clean(line), "1" if command else "33"), flush=True)

    def _ask_about(self, goal, commands, session=False):
        """Show the plan and ask. Returns (verdict, the commands as they now are, what the user said):
        approved, changed (approved after the user edited it), denied, timeout, stopped or unattended.
        session: the question is whether terminal commands may run for the rest of this session."""
        commands = list(commands)
        changed = False
        show = True
        for _ in range(TERMINAL_ASK_ROUNDS):
            tagged = any(terminal_risk_tags(command) for command in commands)
            if show:
                self._show(goal, commands, session)
            show = True
            n = len(commands)
            what = "it" if n == 1 else f"these {n} commands" if self.done else "them"
            text, how = self._question((TERMINAL_SESSION_QUESTION if session else f"Run {what}?")
                                       + (" [yes/N/e = edit] (type the whole word yes)" if tagged else " [y/N/e = edit]"))
            if how in ("unattended", "stopped", "timeout"):
                return how, commands, None
            word = (text or "").strip().lower()
            if how == "answered" and (word == "yes" or (word == "y" and not tagged)):
                return ("changed" if changed else "approved"), commands, None
            if how == "answered" and word == "y":
                warn("Some of these commands are marked in brackets. Type the whole word yes to "
                     + ("allow terminal commands." if session else "run them."))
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

    def _run_step(self, k):
        """Run step k (from 0) of the plan. Returns (its output, or None when it could not start;
        notes for the model about it; whether it succeeded)."""
        plan = self.plan
        steps = plan["steps"]
        step, command = k + 1, steps[k]["command"]

        def not_run(why):
            steps[k]["ended"] = "not run"
            plan["ended"] = f"step {step} was not run"
            self.done.append((command, "not run"))
            return None, [f"Step {step} was not run: {why}"], False

        if STOP.is_set():
            return not_run("the user stopped the task.")
        if k and self.cwd and not os.path.isdir(self.cwd):
            # An earlier step deleted it: the plan was not allowed to run anywhere else.
            gone, self.cwd = self.cwd, None
            return not_run(f"the folder it would start in, {gone}, is gone. The next command starts in the folder "
                           f"{self.folder()}.")
        if k and plan.get("cwd_lost"):
            # The plan was made for the folder the last step went to, not for the one that step began in.
            return not_run(f"the folder step {k} ended in is not known (it was deleted, or the command replaced the "
                           "shell with exec or ended it with its own EXIT trap), and a command in the wrong folder can "
                           f"do harm. The next command starts in the folder {self.folder()}: cd first if it belongs "
                           "elsewhere.")
        try:
            output = self._new_output()
        except OSError as e:
            return not_run(f"the command's output could not be kept on this PC ({first_line(e)}).")
        if _terminal_disk_low(output.path.parent):
            output.forget()
            del self.outputs[output.number]
            return not_run("this PC's disk has less than 1 GiB free, and everything a command prints is kept. "
                           "Call answer and tell the user.")
        label = f"step {step} of {len(steps)}"
        output.header = UNTRUSTED_TAG_RE.sub("", f"Output {output.number} ({label}, not finished) of: {one_line(command, 150)}")
        for line in _terminal_command_lines(f"    runs:   {label}: ", command):
            print(c(clean(line), "36"), flush=True)
        folder = self.folder()
        try:
            timeout = float(self.s.get("terminal_timeout_seconds") or 0)
        except (TypeError, ValueError):
            timeout = 0.0
        try:
            result = (self._runner or terminal_run_command)(command, folder, output, timeout=timeout, label=label)
        except Exception:
            steps[k]["ended"], steps[k]["output"] = "not started", output.number
            plan["ended"] = f"step {step} failed (not started)"
            self.done.append((command, "not started"))
            raise
        finally:
            output.close()
        if result.get("cwd"):
            self.cwd = result["cwd"]
        plan["cwd_lost"] = lost = bool(result.get("cwd_lost"))
        steps[k]["ended"], steps[k]["output"] = result["state"], output.number
        self.done.append((command, result["state"]))
        if not result["ok"]:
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
                         "and were left out or are shown as \ufffd.")
        if result.get("background"):
            notes.append("A background process the command started is still running; it is ended when GhostAgent "
                         "closes.")
        if self.cwd and not os.path.isdir(self.cwd) and (step == len(steps) or not result["ok"]):
            self.cwd = self.folder()  # the plan ends here and has deleted its folder
        if lost and (step == len(steps) or not result["ok"]):
            notes.append("The folder this command ended in is not known, or is gone. The next command starts in the "
                         f"folder {self.folder()}.")
        elif self.cwd and self.cwd != folder:
            notes.append(f"The next command starts in the folder {self.cwd}.")
        return output, notes, bool(result["ok"])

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
