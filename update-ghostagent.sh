#!/bin/sh
# Updates GhostAgent: gets the newest files (git pull when this folder is a git clone, otherwise
# the latest archive from GitHub), copies them over this folder and then runs the build, which only
# replaces downloaded parts whose pinned versions changed.
# Kept as they are: GhostAgent/settings.json, the browser profiles (sign-ins), downloads and logs.
# The agent's modules (GhostAgent/agent/ghostagent) are replaced as a whole, so none is left behind.
# Options are passed on to the build, for example  --profile accurate  or  --llama-tag b12359.
#   --update-from ~/Downloads/GhostAgentUSB-main.tar.gz   update from an archive or folder you already have
if [ "$1" != --from-temp ]; then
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
    if [ ! -f "$here/tools/build_ghostagent.py" ] || [ ! -f "$here/build-ghostagent.sh" ]; then
        echo "Cannot find build-ghostagent.sh and tools/build_ghostagent.py next to this file."
        echo "Unpack the whole archive first, then run update-ghostagent.sh from the unpacked folder."
        exit 1
    fi
    # The update replaces this very file, and the shell reads a script bit by bit while running it.
    # So a copy in the temporary folder does the work.
    copy=$(mktemp "${TMPDIR:-/tmp}/ghostagent-update.XXXXXX") || exit 1
    cat "$0" > "$copy" || exit 1
    GHOSTAGENT_ROOT=$here
    export GHOSTAGENT_ROOT
    exec sh "$copy" --from-temp "$@"
fi

shift
# The copy deletes itself on the way out.
trap 'rm -f "$0"' EXIT
trap 'exit 130' INT TERM HUP
sh "$GHOSTAGENT_ROOT/build-ghostagent.sh" --update "$@"
rc=$?
if [ "$rc" -eq 0 ]; then
    echo
    # The build that runs now is the new one that the update just put in place.
    sh "$GHOSTAGENT_ROOT/build-ghostagent.sh" --offer-cleanup "$@"
    rc=$?
fi
exit "$rc"
