#!/bin/sh
# Starts GhostAgent from this folder, wherever the drive is mounted.
# Ctrl+C in its terminal only stops the current task. Options go to the agent.
# Started without a terminal (a double-click in a file manager), it opens one.
# Started through a link (a shortcut on the desktop or in ~/bin), $0 names the link: follow it to
# this file, so that the folders next to it are found.
self=$0
while [ -L "$self" ]; do
    target=$(readlink -- "$self" 2>/dev/null) || break
    case $target in
        /*) self=$target ;;
        *) self=$(dirname -- "$self")/$target ;;
    esac
done
here=$(CDPATH= cd -- "$(dirname -- "$self")" && pwd) || exit 1
GHOST=$here/GhostAgent
PY=$GHOST/linux/python/bin/python3.14

# (A file manager starts programs with no input at all. Input from a pipe or a file is somebody's
# tasks, "echo ... | ./start-ghostagent.sh | tee log": those are for the agent, not for a new window.)
if [ $# -eq 0 ] && [ ! -t 0 ] && [ ! -t 1 ] && [ ! -p /dev/stdin ] && [ ! -f /dev/stdin ] &&
   [ -z "$GHOSTAGENT_PAUSE" ] && { [ -n "$DISPLAY" ] || [ -n "$WAYLAND_DISPLAY" ]; }; then
    # GHOSTAGENT_PAUSE=1 makes the agent wait for Enter before it ends, so its last lines can be
    # read before the terminal window closes.
    GHOSTAGENT_PAUSE=1
    export GHOSTAGENT_PAUSE
    for term in "$TERMINAL" x-terminal-emulator konsole gnome-terminal ptyxis xfce4-terminal \
                mate-terminal lxterminal alacritty kitty foot wezterm xterm; do
        if [ -z "$term" ] || ! command -v "$term" >/dev/null 2>&1; then
            continue
        fi
        case ${term##*/} in
            gnome-terminal|ptyxis|mate-terminal) exec "$term" -- sh "$here/start-ghostagent.sh" ;;
            xfce4-terminal) exec "$term" -x sh "$here/start-ghostagent.sh" ;;
            kitty|foot) exec "$term" sh "$here/start-ghostagent.sh" ;;
            wezterm) exec "$term" start -- sh "$here/start-ghostagent.sh" ;;
            *) exec "$term" -e sh "$here/start-ghostagent.sh" ;;
        esac
    done
    # No terminal program found: go on without one.
    unset GHOSTAGENT_PAUSE
fi

problem=
if [ ! -f "$PY" ]; then
    problem="Cannot find $PY.
Keep this file next to the GhostAgent folder, and run ./build-ghostagent.sh once first."
elif [ ! -x "$PY" ]; then
    problem="This system does not allow programs to run from this drive, so GhostAgent cannot start:
$PY
The drive is mounted with the noexec option, or in a way that keeps no program permissions.
Mount it so that programs may run, or copy the whole folder to this PC's disk."
fi
if [ -n "$problem" ]; then
    echo "$problem"
    if [ -n "$GHOSTAGENT_PAUSE" ]; then
        printf 'Press Enter to close. '
        read -r _answer
    fi
    exit 1
fi

cd "$GHOST" || exit 1
exec "$PY" -I "$GHOST/agent/ghost_agent.py" "$@"
