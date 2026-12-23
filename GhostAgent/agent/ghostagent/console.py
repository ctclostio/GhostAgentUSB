"""Console output: colours (plain lines when the output is not a console), progress lines redrawn
in place, text from pages and the model made safe to print, and the console window's title and focus.

PLAIN_OUTPUT is set at start-up (_enable_ansi); other modules read it as console.PLAIN_OUTPUT."""

import ctypes
import json
import os
import re
import sys
import time

from . import runstate


# --------------------------------------------------------------------------------------------
# Console helpers
# --------------------------------------------------------------------------------------------

# True when the output is not a console (piped or redirected to a file, as unattended runs often are):
# then no colour codes and no lines redrawn in place, only plain lines (see LiveLine).
PLAIN_OUTPUT = False
# Linux: True when the console asked for no colours (the NO_COLOR variable). Lines are still redrawn.
COLOUR_OFF = False
# How often a progress line is written when it cannot be redrawn in place (seconds).
PLAIN_STATUS_SECONDS = 15


def output_is_console(stream=None):
    stream = sys.stdout if stream is None else stream
    try:
        return bool(stream.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def _enable_ansi():
    global PLAIN_OUTPUT, COLOUR_OFF
    PLAIN_OUTPUT = not output_is_console()
    if os.name != "nt":
        # A terminal that says it understands no codes at all gets plain lines, like a pipe.
        PLAIN_OUTPUT = PLAIN_OUTPUT or os.environ.get("TERM") == "dumb"
        COLOUR_OFF = bool(os.environ.get("NO_COLOR"))
    if os.name == "nt" and not PLAIN_OUTPUT:
        os.system("")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def c(text, code):
    return str(text) if PLAIN_OUTPUT or COLOUR_OFF else f"\033[{code}m{text}\033[0m"


class LiveLine:
    """A progress line redrawn in place on the console ('\\r'). When the output is not a console,
    nothing is redrawn: a plain line is written at most every `every` seconds (never with every=None),
    so a log gets readable one-line progress messages instead of carriage returns."""

    def __init__(self, prefix="  ", every=PLAIN_STATUS_SECONDS):
        self.prefix = prefix
        self.every = every
        self.last = None
        self.open = False  # a redrawn line is on the console and not ended yet

    def show(self, text):
        if PLAIN_OUTPUT:
            now = time.monotonic()
            if self.every is not None and (self.last is None or now - self.last >= self.every):
                self.last = now
                print(self.prefix + text, flush=True)
            return
        print(f"\r{self.prefix}{text}   ", end="", flush=True)
        self.open = True

    def close(self, text=None):
        """End the line. With `text`, that is its final state, shown either way."""
        if text is not None:
            print((self.prefix if PLAIN_OUTPUT else f"\r{self.prefix}") + text + ("" if PLAIN_OUTPUT else "   "),
                  flush=True)
        elif self.open:
            print(flush=True)
        self.open = False

    def clear(self, width):
        """Wipe the redrawn line so it leaves no trace (nothing to do without a console)."""
        if self.open:
            print("\r" + " " * width + "\r", end="", flush=True)
        self.open = False


# Escape sequences a terminal acts on: OSC (window title, links) and the other string commands,
# CSI (colours, cursor moves, erasing lines), and any other ESC pair. Page text and model output
# could otherwise retitle the console, hide lines or fake a question once they are printed.
_ESCAPE_RE = re.compile(
    r"(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)?"
    r"|(?:\x1b[PX^_]|[\x90\x98\x9e\x9f])[^\x1b\x9c]*(?:\x1b\\|\x9c)?"
    r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]?"
    r"|\x1b[ -/]*[0-~]?")
# C0 and C1 control characters except tab and newline, plus the Unicode controls that reverse or
# isolate the direction of text (they can make a line read differently from what it says).
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def clean(text):
    """Text from a web page or the model, made safe to print: no escape sequences and no control
    characters other than tab and newline."""
    return _CONTROL_RE.sub("", _ESCAPE_RE.sub("", str(text)))


def info(msg):
    print(c("  " + clean(msg), "90"), flush=True)


def head(msg):
    print(c(clean(msg), "1;36"), flush=True)


def warn(msg):
    print(c("  ! " + clean(msg), "33"), flush=True)


def err(msg):
    print(c("  x " + clean(msg), "31"), flush=True)


def console_only(text, end="\n"):
    """Write to the console without copying it to the console log (a secret such as the web UI's
    key, or the characters echoed while the user answers a question)."""
    stream = getattr(sys.stdout, "_stream", sys.stdout)
    try:
        stream.write(text + end)
        stream.flush()
    except (OSError, ValueError):
        pass


# Off Windows: the single lines typed at the Task> prompt in this run, which the up arrow brings back.
_TYPED_LINES = []
TYPED_LINES_KEPT = 100
# Off Windows: True once the line editor could not be used; the terminal's own line mode from then on.
_LINE_EDITOR_FAILED = False
# The folders in which a Linux system describes its kinds of terminal, after $TERMINFO, ~/.terminfo
# and $TERMINFO_DIRS.
_TERMINFO_FOLDERS = ("/etc/terminfo", "/lib/terminfo", "/usr/share/terminfo", "/usr/lib/terminfo")
_COLOUR_CODES_RE = re.compile(r"(?:\x1b\[[0-9;]*m)+")

# The line editor: a small program of its own that reads one line from the terminal with Python's
# readline (see read_edited_line for why it is not done in the agent's own process). It gets where to
# write its answer and the agent's process id as arguments, and the prompt and the earlier lines as
# JSON in a variable of its environment: arguments show in every account's process list, and earlier
# tasks are the user's own. It ends with the terminal, and with the agent.
_LINE_EDITOR_VARIABLE = "GHOSTAGENT_LINE_EDITOR"
_LINE_EDITOR_CODE = r"""
import json, os, signal, sys, threading, time
signal.signal(signal.SIGHUP, signal.SIG_DFL)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGHUP})
out, agent, spec = int(sys.argv[1]), int(sys.argv[2]), json.loads(os.environ["GHOSTAGENT_LINE_EDITOR"])
def answer(**reply):
    try:
        os.write(out, json.dumps(reply).encode("utf-8"))
    except OSError:
        pass
try:
    import termios
    before = termios.tcgetattr(0)
    import readline
    readline.set_auto_history(False)
    libedit = getattr(readline, "backend", "") == "editline" or "libedit" in (readline.__doc__ or "")
    readline.parse_and_bind("bind ^I ed-insert" if libedit else "tab: self-insert")
    for line in spec["history"]:
        readline.add_history(line)
except Exception:
    answer(unusable=True)
    os._exit(0)
def watch():
    while True:
        time.sleep(0.25)
        try:
            termios.tcgetattr(0)
        except Exception:
            os._exit(1)
        if os.getppid() != agent:
            try:
                termios.tcsetattr(0, termios.TCSANOW, before)
            except Exception:
                pass
            os._exit(1)
threading.Thread(target=watch, daemon=True).start()
try:
    line = input(spec["prompt"])
except EOFError:
    answer(end=True)
except KeyboardInterrupt:
    answer(stopped=True)
except BaseException:
    answer(unusable=True)
else:
    answer(line=line)
"""


def _terminal_is_known():
    """True when this system describes the kind of terminal named in TERM. The line editor says so on
    the screen for one it does not know, and then cannot move around in a long line."""
    term = os.environ.get("TERM") or ""
    if term in ("", "dumb") or "/" in term:
        return False
    folders = [os.environ.get("TERMINFO") or "", os.path.join(os.path.expanduser("~"), ".terminfo")]
    if os.environ.get("TERMINFO_DIRS"):
        folders += os.environ["TERMINFO_DIRS"].split(":")
    folders += _TERMINFO_FOLDERS
    return any(folder and (os.path.isfile(os.path.join(folder, term[0], term))
                           or os.path.isfile(os.path.join(folder, f"{ord(term[0]):x}", term)))
               for folder in folders)


def _input_is_the_terminal():
    """True when input() would read this process's own terminal and show its prompt there."""
    try:
        return (sys.stdin.fileno() == 0 and sys.stdout.fileno() == 1
                and bool(sys.stdin.isatty()) and bool(sys.stdout.isatty()))
    except (AttributeError, OSError, ValueError):
        return False


def line_editing():
    """Off Windows: True when a line can be read with line editing (read_edited_line). Not in an
    unattended run, not when input or output is no terminal, and not for a kind of terminal this
    system has no description of: those keep the terminal's own line mode, as before."""
    return (os.name != "nt" and not runstate.HEADLESS and not _LINE_EDITOR_FAILED and bool(sys.executable)
            and _input_is_the_terminal() and _terminal_is_known())


def _editor_prompt(text):
    """A prompt as the line editor needs it: its colour codes marked as taking no room on the line
    (unmarked, the editor shows them as text, "[1;32m", or counts them as letters)."""
    # A code at the very end belongs to no character and would be left out, so that what is typed
    # would keep the prompt's colour: it moves in front of the spaces that end the prompt.
    m = re.fullmatch(r"(.*?)( +)((?:\x1b\[[0-9;]*m)+)", text, re.S)
    if m:
        text = m[1] + m[3] + m[2]
    return _COLOUR_CODES_RE.sub(lambda code: "\001" + code[0] + "\002", text)


def read_edited_line(prompt):
    """Off Windows: input(prompt) with the line editing that the Windows console has by itself: the
    arrow keys, Home, End and Delete work on the line, and the up arrow brings back what
    remember_line() kept. A Linux terminal on its own only knows Backspace and puts the codes of
    the other keys into the text ("^[[D"). Raises EOFError and KeyboardInterrupt as input() does.
    Returns None when the editor cannot be used here (the caller then reads the plain way).

    The editor (Python's readline) runs in a helper process, not in the agent. Loaded into the
    agent it would take over every input() of the run, and the one built into the Python on the
    drive (libedit) never returns once the terminal window is closed: it spins on the end of input
    without letting the agent's SIGHUP handling run, so the agent would never shut down. The helper
    simply ends with the terminal, and the agent, waiting on a pipe, handles its signals as usual."""
    global _LINE_EDITOR_FAILED
    import subprocess
    try:
        import termios
        before = termios.tcgetattr(0)
        sys.stdout.flush()
        get, put = os.pipe()
    except Exception:
        return None
    spec = json.dumps({"prompt": _editor_prompt(prompt), "history": _TYPED_LINES[-TYPED_LINES_KEPT:]})
    proc, data = None, b""
    try:
        try:
            proc = subprocess.Popen([sys.executable, "-I", "-B", "-c", _LINE_EDITOR_CODE, str(put), str(os.getpid())],
                                    pass_fds=(put,), env={**os.environ, _LINE_EDITOR_VARIABLE: spec})
        except (OSError, ValueError):
            _LINE_EDITOR_FAILED = True
            return None
        finally:
            os.close(put)
        while True:
            piece = os.read(get, 65536)  # (a signal for the agent is handled while this waits)
            if not piece:
                break
            data += piece
    finally:
        os.close(get)
        if proc is not None:
            # However this ends (Ctrl+C reaches the agent too, or the terminal was closed): the editor
            # is gone, and the terminal reads whole lines again, before the agent goes on.
            try:
                proc.wait(2)
            except BaseException:
                proc.kill()
                proc.wait()
            try:
                if termios.tcgetattr(0) != before:
                    termios.tcsetattr(0, termios.TCSANOW, before)
            except Exception:
                pass  # the terminal is gone
    try:
        reply = json.loads(data.decode("utf-8"))
    except ValueError:
        reply = {}
    if isinstance(reply.get("line"), str):
        return reply["line"]
    if reply.get("stopped"):
        # Ctrl+C went to the editor and to the agent alike: the agent's own KeyboardInterrupt is due
        # now, and must not come later, in the middle of something else.
        time.sleep(0.5)
        raise KeyboardInterrupt
    if reply.get("end"):
        raise EOFError  # Ctrl+D on an empty line
    if not reply.get("unusable"):
        try:
            termios.tcgetattr(0)
        except Exception:
            raise EOFError from None  # no answer: the editor ended with the terminal
    # It cannot be used here (a Python without readline), or it ended by itself: the plain way from now on.
    _LINE_EDITOR_FAILED = True
    return None


def remember_line(text):
    """Keep a line typed at the prompt, so that the up arrow brings it back (read_edited_line)."""
    text = str(text or "").strip()
    if text and "\n" not in text and _TYPED_LINES[-1:] != [text]:
        _TYPED_LINES.append(text)
        del _TYPED_LINES[:-TYPED_LINES_KEPT]


def first_line(e):
    """The first line of an exception's message (or its repr when it has none)."""
    text = str(e).strip()
    return text.splitlines()[0] if text else repr(e)


def one_line(text, limit=220):
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def set_console_title(text):
    if os.name != "nt":
        # Linux: the terminal window's title, for terminals that know the code (the bare Linux
        # console does not). It goes to the console only, never into the console log.
        if (not runstate.HEADLESS and not PLAIN_OUTPUT and output_is_console()
                and os.environ.get("TERM", "dumb") not in ("dumb", "linux")):
            console_only(f"\033]0;{one_line(clean(text))}\007", end="")
        return
    if os.name == "nt" and not runstate.HEADLESS:
        try:
            ctypes.windll.kernel32.SetConsoleTitleW(text)
        except Exception:
            pass


def focus_console():
    """Best effort: bring the console back in front of the browser so the answer is visible.
    Never in unattended runs: those must not take the focus from whatever the user is doing.
    Linux: nothing (a terminal has no way to do this, and Wayland does not allow it)."""
    if os.name != "nt" or runstate.HEADLESS:
        return
    try:
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        if hwnd:
            user32 = ctypes.windll.user32
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            user32.SetForegroundWindow(hwnd)
    except Exception:
        pass
