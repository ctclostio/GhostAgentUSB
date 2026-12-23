"""The terminal tool's reading of commands, with nothing run here: what a plan may hold, the screen
for commands that ask for root, the notes shown next to risky commands, and the rules that let an
unattended run use the terminal (terminal_rules)."""

import fnmatch
import os
import re
import unicodedata


# --------------------------------------------------------------------------------------------
# What a plan may hold. A plan is shown to the user in full before anything runs, so it must be
# something a person can read: not too long, and with no character that does not show.
# --------------------------------------------------------------------------------------------

TERMINAL_MAX_COMMANDS = 20
TERMINAL_MAX_COMMAND_CHARS = 2000


# Characters that Unicode files under letters, marks and symbols although nothing shows: the combining
# joiner, the Hangul and Khmer fillers, the variation selectors and the blank braille pattern.
_TERMINAL_BLANK_RE = re.compile("[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u2800\u3164\ufe00-\ufe0f\uffa0"
                                "\U000e0100-\U000e01ef]")


def terminal_hidden_character(text):
    """The first character of `text` that would not show on the approval screen, as (position, name),
    or None: control characters other than newline and tab, characters that take no room or change the
    direction of text, spaces other than the plain one, and characters Unicode has not assigned."""
    for i, ch in enumerate(text):
        if ch in "\n\t" or " " <= ch <= "~":
            continue
        kind = unicodedata.category(ch)
        if kind[0] == "C" or kind in ("Zs", "Zl", "Zp") or _TERMINAL_BLANK_RE.match(ch):
            return i, unicodedata.name(ch, f"U+{ord(ch):04X}")
    return None


def terminal_plan_problem(commands):
    """What keeps a plan from being shown to the user at all, as a sentence for the model, or None."""
    if not commands:
        return "The plan has no commands. Call terminal_plan with the commands you intend to run."
    if len(commands) > TERMINAL_MAX_COMMANDS:
        return (f"The plan has {len(commands)} commands; the user is shown at most {TERMINAL_MAX_COMMANDS} at a "
                "time. Send a shorter plan.")
    for n, command in enumerate(commands, 1):
        if not command.strip():
            return f"Step {n} of the plan is empty. Send the plan again without it."
        if len(command) > TERMINAL_MAX_COMMAND_CHARS:
            return (f"Step {n} of the plan has {len(command)} characters; a command may have at most "
                    f"{TERMINAL_MAX_COMMAND_CHARS}, so that the user can read it. Send a shorter one.")
        hidden = terminal_hidden_character(command)
        if hidden:
            return (f"Step {n} of the plan holds a character that does not show on the screen ({hidden[1]}, at "
                    f"position {hidden[0]}), so the user could not see what would run. Send the plan again in "
                    "plain characters.")
    return None


# --------------------------------------------------------------------------------------------
# A loose reading of a command, for the root screen and the notes. It errs on the side of seeing a
# command where there is none: quotes and backslashes are taken out first (so "su"do and s\udo read
# as sudo, and the words inside a quoted text count as if they were commands), then the text is cut
# at everything that can start a new command. It cannot see through variables or encodings; what
# holds there is the kernel's switch the commands are started with (see terminal.py).
# --------------------------------------------------------------------------------------------

_TERMINAL_QUOTING_RE = re.compile(r"[\"'\\]")
_TERMINAL_BREAK_RE = re.compile(r"[;|&\n(){}`<>]")
# Programs and shell words that run the command given after them.
TERMINAL_WRAPPER_WORDS = frozenset((
    "env", "exec", "nohup", "xargs", "timeout", "time", "command", "builtin", "nice", "ionice", "setsid", "stdbuf",
    "chrt", "taskset", "watch", "eval", "bash", "sh", "dash", "zsh", "ksh", "fish", "busybox", "script", "flock",
    "unshare", "nsenter", "setpriv", "if", "then", "else", "elif", "do", "while", "until", "!", "coproc", "strace",
    "ltrace", "parallel", "find", "ssh", "trap", "-exec", "-execdir", "-ok", "-okdir"))
# Programs that hand a command to root, or ask for another account.
TERMINAL_ROOT_WORDS = frozenset(("sudo", "sudoedit", "su", "doas", "pkexec", "run0", "gksu", "gksudo", "kdesu",
                                 "kdesudo", "sudo-rs", "su-rs", "please", "calife", "sux"))
# Programs that start a command through a service that is already running, where the limits the
# terminal tool starts its commands with do not hold.
TERMINAL_OUTSIDE_WORDS = frozenset(("systemd-run", "machinectl"))
_TERMINAL_REMOTE_SHELLS = frozenset(("ssh", "slogin", "scp", "sftp", "rsync", "mosh"))
_TERMINAL_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\+?=")


def terminal_loose_segments(command):
    """The command cut into what may each be a command of its own, as lists of words (see above)."""
    plain = _TERMINAL_QUOTING_RE.sub("", command)
    return [words for words in (part.split() for part in _TERMINAL_BREAK_RE.split(plain)) if words]


def _terminal_readings(command):
    """The command as it stands and, when lines end in a backslash, also with those lines joined to the
    next as the shell does. Both, because after a comment or a second backslash the shell does not."""
    joined = command.replace("\\\n", "")
    return [command] if joined == command else [command, joined]


def _terminal_name(word):
    return os.path.basename(word.rstrip("/")) if "/" in word else word


def _terminal_command_words(words):
    """The words of one loose segment that may be the program it runs: the first one after any
    VAR=value in front; and when that one runs the command given after it (env, timeout, bash -c, find
    -exec ...), every word after it too, since which of them is the program depends on its options. For
    python -m, the module as well."""
    rest = list(words)
    while rest and _TERMINAL_ASSIGNMENT_RE.match(rest[0]):
        rest.pop(0)
    if not rest:
        return []
    if _terminal_name(rest[0]) in TERMINAL_WRAPPER_WORDS or any(w in TERMINAL_WRAPPER_WORDS for w in rest):
        return [_terminal_name(w) for w in rest]
    name = _terminal_name(rest[0])
    if "-m" in rest[:-1] and re.fullmatch(r"python[0-9.]*", name):
        return [name, rest[rest.index("-m") + 1]]  # python -m pip ... is pip ...
    return [name]


def terminal_escalation(command):
    """The word in `command` that asks for root or leaves the tool's limits (sudo, su, pkexec,
    systemd-run ...; an ssh to root), or None. Best effort: see terminal_loose_segments."""
    for words in [words for reading in _terminal_readings(command) for words in terminal_loose_segments(reading)]:
        names = _terminal_command_words(words)
        for name in names:
            if name in TERMINAL_ROOT_WORDS or name in TERMINAL_OUTSIDE_WORDS:
                return name
        remote = next((name for name in names if name in _TERMINAL_REMOTE_SHELLS), None)
        if remote:
            low = [word.lower() for word in words]
            for i, word in enumerate(low):
                if (word.startswith("root@") or "//root@" in word or word in ("-lroot", "-ouser=root", "user=root")
                        or (word == "-l" and low[i + 1:i + 2] == ["root"])):
                    return remote + " as root"
    return None


def terminal_escalation_message(word):
    """What the model is told about a plan that terminal_escalation() stopped."""
    if word in TERMINAL_OUTSIDE_WORDS:
        return (f"This plan uses {word}, which starts commands outside the terminal tool's limits. The terminal "
                "tool does not run it. Change the plan, or call answer and tell the user what you could not do.")
    return (f"This plan uses {word}. The terminal tool never runs anything as root. Change the plan, or call "
            "answer and tell the user what needs root.")


TERMINAL_TAG_DELETES = "deletes files"
TERMINAL_TAG_OVERWRITES = "overwrites a file"
TERMINAL_TAG_NETWORK = "sends or fetches over the network"
TERMINAL_TAG_SECRETS = "reads keys or passwords"
TERMINAL_TAG_REMOTE_CODE = "downloads and runs code"
TERMINAL_TAG_STARTUP = "changes what runs when you log in"
TERMINAL_TAG_AGENT = "changes GhostAgent itself"

_TERMINAL_DELETERS = frozenset(("rm", "rmdir", "shred", "unlink", "truncate", "dd", "wipefs", "srm"))
_TERMINAL_WRITERS = frozenset(("mv", "cp", "tee", "dd", "truncate", "install", "rsync", "ln", "patch"))
_TERMINAL_NETWORK = frozenset((
    "curl", "wget", "ssh", "scp", "sftp", "rsync", "nc", "ncat", "netcat", "socat", "telnet", "ftp", "lftp", "ping",
    "pip", "pip3", "npm", "npx", "pnpm", "yarn", "cargo", "gem", "go", "apt", "apt-get", "dnf", "yum", "pacman", "yay",
    "paru", "zypper", "flatpak", "snap", "docker", "podman", "aria2c", "http", "https", "xh", "mail", "sendmail",
    "msmtp", "gh", "glab", "rclone", "dig", "nslookup", "host", "mosh", "slogin", "nmap", "uvx", "pipx", "brew"))
_TERMINAL_GIT_NETWORK = frozenset(("push", "pull", "fetch", "clone", "ls-remote", "submodule", "remote", "send-email"))
_TERMINAL_FETCHERS = frozenset(("curl", "wget", "aria2c", "http", "https", "xh", "nc", "ncat", "netcat", "socat"))
_TERMINAL_INTERPRETERS = frozenset(("sh", "bash", "dash", "zsh", "ksh", "fish", "python", "python3", "perl", "ruby",
                                    "node", "php", "lua", "source", ".", "eval", "busybox"))
_TERMINAL_SECRETS_RE = re.compile(
    r"\.ssh\b|id_(?:rsa|dsa|ecdsa|ed25519)|\.gnupg|\.aws\b|\.netrc|\.pgpass|\.kube\b|\.docker/config|passw(?:or)?d|"
    r"shadow\b|keyring|kwallet|secret-tool|credential|token|api[_-]?key|/environ\b|login data|cookies|\.mozilla|"
    r"browser-profile|\.config/(?:google-chrome|chromium|microsoft-edge)|private[_-]?key|\.pem\b|\.kdbx\b|"
    r"\bpass\b|\bgpg\b|wallet", re.I)
_TERMINAL_STARTUP_RE = re.compile(
    r"\.bashrc|\.bash_profile|\.bash_login|\.bash_logout|\.profile\b|\.zshrc|\.zprofile|\.zshenv|\.zlogin|"
    r"config/fish|\.xprofile|\.xinitrc|\.xsessionrc|\.pam_environment|config/autostart|config/systemd|"
    r"config/environment\.d|authorized_keys|\bcrontab\b|systemctl\b.*\benable\b|\.local/bin|"
    r"\.local/share/applications|\.gitconfig|\.ssh/config|\.ssh/rc|plasma-workspace/env", re.I)
_TERMINAL_AGENT_RE = re.compile(r"ghostagent\w*/|/ghostagent|ghost_agent|settings(?:\.default)?\.json|terminal_rules|"
                                r"llama-server", re.I)


def terminal_risk_tags(command):
    """Short notes for the approval screen about what a command may do, best effort and in a fixed
    order (see the TERMINAL_TAG_ names). No note does not mean the command is harmless."""
    tags = set()
    for reading in _terminal_readings(command):
        tags |= _terminal_reading_tags(reading)
    order = (TERMINAL_TAG_DELETES, TERMINAL_TAG_OVERWRITES, TERMINAL_TAG_NETWORK, TERMINAL_TAG_SECRETS,
             TERMINAL_TAG_REMOTE_CODE, TERMINAL_TAG_STARTUP, TERMINAL_TAG_AGENT)
    return [tag for tag in order if tag in tags]


def _terminal_reading_tags(command):
    tags = set()
    plain = _TERMINAL_QUOTING_RE.sub("", command)
    # A file written by redirection: > or >| with a target other than /dev/null or another descriptor.
    for m in re.finditer(r"(?<![>&0-9])(?:[0-9]*|&)>(?!>)\|?\s*(&?\s*[^\s;|&()<>]*)", plain):
        # (>&2 and >&- are descriptors; >& with a name writes a file, as &> does)
        if (not re.fullmatch(r"&\s*(?:[0-9]*-?|\$.*)", m.group(1))
                and m.group(1).lstrip("& ") not in ("/dev/null", "/dev/stderr", "/dev/stdout")):
            tags.add(TERMINAL_TAG_OVERWRITES)
    # What a program fetches put straight into one that runs it: bash <(curl ...), sh -c "$(curl ...)".
    for m in re.finditer(r"(?:<\(|\$\(|`)\s*([^\s;|&()<>`]+)", plain):
        if _terminal_name(m.group(1)) in _TERMINAL_FETCHERS:
            before = _TERMINAL_BREAK_RE.split(plain[:m.start()])[-1].split()
            if any(name in _TERMINAL_INTERPRETERS for name in _terminal_command_words(before)):
                tags.add(TERMINAL_TAG_REMOTE_CODE)
    fetched = False
    for words in terminal_loose_segments(command):
        names = _terminal_command_words(words)
        for name in names:
            if name in _TERMINAL_DELETERS or name.startswith("mkfs"):
                tags.add(TERMINAL_TAG_DELETES)
            if name in _TERMINAL_WRITERS:
                tags.add(TERMINAL_TAG_OVERWRITES)
            if name in _TERMINAL_NETWORK:
                tags.add(TERMINAL_TAG_NETWORK)
            if name in ("pip", "pip3", "npm", "npx", "pnpm", "yarn", "uvx", "pipx", "cargo", "gem", "go", "brew"):
                if any(w in ("install", "i", "add", "run", "exec", "dlx", "x", "get") for w in words) or name in ("npx", "uvx"):
                    tags.add(TERMINAL_TAG_REMOTE_CODE)
            if fetched and name in _TERMINAL_INTERPRETERS:
                tags.add(TERMINAL_TAG_REMOTE_CODE)
            if name in ("git", "hg", "svn"):
                if any(w in _TERMINAL_GIT_NETWORK for w in words[1:]) or name == "svn":
                    tags.add(TERMINAL_TAG_NETWORK)
                if any(w in ("clean", "reset", "checkout", "restore", "rm", "stash") for w in words[1:]):
                    tags.add(TERMINAL_TAG_DELETES)
            if name == "sed" and any(re.match(r"-[nErsuz]*i|--in-place", w) for w in words):
                tags.add(TERMINAL_TAG_OVERWRITES)
        if names and names[0] in ("at", "batch", "crontab"):
            tags.add(TERMINAL_TAG_STARTUP)
        if "-delete" in words or "--delete" in words or "--remove-files" in words or "--remove-source-files" in words:
            tags.add(TERMINAL_TAG_DELETES)
        if any(name in _TERMINAL_FETCHERS for name in names):
            fetched = True
    if "/dev/tcp/" in plain or "/dev/udp/" in plain:
        tags.add(TERMINAL_TAG_NETWORK)
    if _TERMINAL_SECRETS_RE.search(plain):
        tags.add(TERMINAL_TAG_SECRETS)
    if _TERMINAL_STARTUP_RE.search(plain):
        tags.add(TERMINAL_TAG_STARTUP)
    if _TERMINAL_AGENT_RE.search(plain):
        tags.add(TERMINAL_TAG_AGENT)
    return tags


# --------------------------------------------------------------------------------------------
# terminal_rules: what an unattended run may run without a person. A command is covered only when
# it is written in a small part of the shell's language that can be read with certainty: simple
# commands joined by && || | or ; whose words are plain text, text in single quotes, or text in double
# quotes without anything the shell would replace. Everything else is never covered, whatever the
# rules say. Each simple command must then match a rule word for word.
# --------------------------------------------------------------------------------------------

class TerminalRuleError(ValueError):
    """A command that is outside the language the rules can read, or a rule that is."""


# Words the shell reads as part of its own language when they come first.
TERMINAL_SHELL_KEYWORDS = frozenset(("if", "then", "else", "elif", "fi", "for", "while", "until", "do", "done", "case",
                                     "esac", "function", "select", "time", "coproc", "in", "!", "[[", "]]", "{", "}"))
# The only redirections a covered command may have, as whole words.
TERMINAL_PLAIN_REDIRECTS = ("2>&1", "2>/dev/null")
_TERMINAL_FORBIDDEN = {
    "$": "a $ (a variable or a command inside the command)", "`": "a backtick (a command inside the command)",
    "(": "a bracket", ")": "a bracket", "{": "a brace", "}": "a brace", "\\": "a backslash", "\n": "a line break",
    "\r": "a line break", "<": "a redirection", ">": "a redirection", "&": "a single & (a command left running)",
    "#": "a # (a comment)", "!": "a ! (the shell's own word)", "\t": "a tab"}
_TERMINAL_GLOB_CHARS = "*?["


class TerminalWord:
    """One word of a command or a rule: its text with the quotes taken off, the same text as a pattern
    in which only the unquoted * ? [ are wildcards, and whether it has any."""

    __slots__ = ("text", "pattern", "wild")

    def __init__(self, text, pattern, wild):
        self.text, self.pattern, self.wild = text, pattern, wild

    def __repr__(self):
        return f"TerminalWord({self.text!r})"


def terminal_lex(command):
    """The command as a list of simple commands, each a list of TerminalWord, or TerminalRuleError
    saying what puts it outside the language the rules can read (see above). The two plain
    redirections (2>&1, 2>/dev/null) are taken out of the words."""
    segments, words = [], []
    text, pattern, wild, started = [], [], False, False
    i, n = 0, len(command)

    def end_word():
        nonlocal text, pattern, wild, started
        if started:
            words.append(TerminalWord("".join(text), "".join(pattern), wild))
        text, pattern, wild, started = [], [], False, False

    def end_segment(operator):
        nonlocal words
        end_word()
        if not words:
            raise TerminalRuleError(f"there is no command before {operator}" if operator else "it is empty")
        segments.append(words)
        words = []

    def literal(ch):
        text.append(ch)
        pattern.append(f"[{ch}]" if ch in _TERMINAL_GLOB_CHARS else ch)

    while i < n:
        ch = command[i]
        if ch == " ":
            end_word()
            i += 1
        elif ch == "'":
            end = command.find("'", i + 1)
            if end == -1:
                raise TerminalRuleError("a quote is not closed")
            inner = command[i + 1:end]
            if "\n" in inner or "\r" in inner:
                raise TerminalRuleError("it has a line break")
            started = True
            for inner_ch in inner:
                literal(inner_ch)
            i = end + 1
        elif ch == '"':
            end = command.find('"', i + 1)
            if end == -1:
                raise TerminalRuleError("a quote is not closed")
            inner = command[i + 1:end]
            for bad in "$`\\!\n\r":
                if bad in inner:
                    raise TerminalRuleError("it has " + _TERMINAL_FORBIDDEN[bad] + " inside double quotes")
            started = True
            for inner_ch in inner:
                literal(inner_ch)
            i = end + 1
        elif ch in ";|&":
            two = command[i:i + 2]
            if two in ("&&", "||"):
                end_segment(two)
                i += 2
            elif ch == "&":
                raise TerminalRuleError("it has " + _TERMINAL_FORBIDDEN["&"])
            else:
                end_segment(ch)
                i += 1
        elif ch == "2" and not started and any(
                command.startswith(r, i) and command[i + len(r):i + len(r) + 1] in ("", " ", ";", "|", "&")
                for r in TERMINAL_PLAIN_REDIRECTS):
            # A plain redirection, standing as a word of its own: not one of the command's arguments.
            i += len(next(r for r in TERMINAL_PLAIN_REDIRECTS
                          if command.startswith(r, i) and command[i + len(r):i + len(r) + 1] in ("", " ", ";", "|", "&")))
        elif ch in _TERMINAL_FORBIDDEN and not (ch in "#!" and started):
            raise TerminalRuleError("it has " + _TERMINAL_FORBIDDEN[ch])
        elif ch < " " or ch == "\x7f":
            raise TerminalRuleError("it has a control character")
        else:
            started = True
            text.append(ch)
            pattern.append(ch)
            wild = wild or ch in _TERMINAL_GLOB_CHARS
            i += 1
    end_word()
    if not words:
        raise TerminalRuleError("there is no command after the last operator" if segments else "it is empty")
    segments.append(words)
    for words in segments:
        first = words[0].text
        if first in TERMINAL_SHELL_KEYWORDS:
            raise TerminalRuleError(f"it starts with the shell's own word {first}")
        if _TERMINAL_ASSIGNMENT_RE.match(first):
            raise TerminalRuleError("it sets a variable in front of a command")
    return segments


class TerminalRule:
    """One entry of terminal_rules: `text` as the user wrote it, the words a command must have, and
    whether any further arguments are allowed (a rule that ends in a * standing alone)."""

    __slots__ = ("text", "words", "open_end")

    def __init__(self, text, words, open_end):
        self.text, self.words, self.open_end = text, words, open_end

    def matches(self, words):
        """True when a simple command (a list of TerminalWord) is inside this rule."""
        if len(words) < len(self.words) or (len(words) > len(self.words) and not self.open_end):
            return False
        for want, have in zip(self.words, words):
            if have.wild:
                # A wildcard the shell would fill in when the command runs: covered only by a rule
                # that spells out the very same word.
                if not (want.wild and want.pattern == have.pattern):
                    return False
            elif want.wild:
                if ".." in have.text.split("/") or not fnmatch.fnmatchcase(have.text, want.pattern):
                    return False
            elif want.text != have.text:
                return False
        return True


def terminal_parse_rule(text):
    """A TerminalRule from one entry of terminal_rules, or TerminalRuleError saying what is wrong
    with it. A rule is one simple command; its program is written out in full."""
    if not isinstance(text, str) or not text.strip():
        raise TerminalRuleError("a rule is a command in quotes, such as \"git status\"")
    stripped = text.strip()
    for redirect in TERMINAL_PLAIN_REDIRECTS:
        if redirect in stripped.split(" "):
            raise TerminalRuleError(f"a rule does not name {redirect}: a covered command may always add it")
    segments = terminal_lex(stripped)
    if len(segments) != 1:
        raise TerminalRuleError("a rule is one command: write a rule for each command joined by && || | or ;")
    words = segments[0]
    if words[0].wild:
        raise TerminalRuleError("the program (the first word) must be written out, without * ? or [")
    open_end = len(words) > 1 and words[-1].wild and words[-1].pattern == "*"
    return TerminalRule(stripped, words[:-1] if open_end else words, open_end)


def terminal_parse_rules(items):
    """[TerminalRule] from the terminal_rules setting. TerminalRuleError names the first bad rule."""
    rules = []
    for item in items or []:
        try:
            rules.append(terminal_parse_rule(item))
        except TerminalRuleError as e:
            raise TerminalRuleError(f"terminal_rules: the rule {item!r} cannot be used ({e}).") from None
    return rules


def terminal_command_rules(command, rules):
    """(the text of the rule that covers each simple command of `command`, None) when every one is
    covered, else (None, why not)."""
    try:
        segments = terminal_lex(command)
    except TerminalRuleError as e:
        return None, f"no rule can cover it: {e}"
    used = []
    for words in segments:
        rule = next((r for r in rules if r.matches(words)), None)
        if rule is None:
            return None, "no rule covers: " + " ".join(w.text for w in words)
        used.append(rule.text)
    return used, None
