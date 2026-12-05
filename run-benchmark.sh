#!/bin/sh
# Runs the 12 local benchmark tasks once with the bundled browser and prints the score.
# Extra options go to the agent, e.g.: ./run-benchmark.sh --settings-override my-settings.json
# Results: GhostAgent/logs/bench-*-results.jsonl and bench-*-score.json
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
PY=$here/GhostAgent/linux/python/bin/python3.14
if [ ! -f "$PY" ]; then
    echo "Cannot find $PY."
    echo "Keep this file next to the GhostAgent folder, and run ./build-ghostagent.sh once first."
    exit 1
fi
if [ ! -x "$PY" ]; then
    echo "This system does not allow programs to run from this drive (it is mounted with the noexec"
    echo "option, or in a way that keeps no program permissions), so the benchmark cannot start."
    exit 1
fi
# -B: no __pycache__ folders on the drive (the agent itself sees to that for its own files).
exec "$PY" -I -B "$here/tools/bench/run_suite.py" "$@"
