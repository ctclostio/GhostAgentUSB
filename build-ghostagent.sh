#!/bin/sh
# Downloads everything the agent needs on Linux into the GhostAgent folder next to this file:
# the Holo4 model (about 22 GB), llama.cpp, portable Python with Playwright and a portable Chromium.
# Every part is pinned to a version and checked against its SHA-256 sum.
# Safe to run again: parts already in place are skipped and an interrupted download resumes.
# The Linux programs go to GhostAgent/linux; a Windows build on the same stick is left alone.
# Options:  --profile accurate                      which model: fast (default), fast-q8, accurate or all
#           --model-from /media/old/GhostAgent/models   take the model from an older copy instead of downloading
#           --skip-model                            everything except the model
#           --skip-chromium                         no portable Chromium (bundled browser mode)
#           --llama-tag b11669                      the Windows build's llama.cpp instead of b12977 (run again to switch back)
#           --keep-downloads                        keep the archives in ~/.cache/GhostAgent-build
#           --proxy http://host:port                download through this proxy
#           --dry-run                               only list what would be downloaded
#
# The build itself is tools/build_ghostagent.py. It is run by the pinned portable Python, never by
# a Python this system happens to have: this script fetches that Python (checked against
# tools/pins-linux.conf) into ~/.cache/GhostAgent-build, or uses the one already on the stick.
#
# Everything is inside main, which the shell reads in full before it runs: "update-ghostagent.sh"
# replaces this very file while it is running.

main() {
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
    here=$(CDPATH= cd -- "$(dirname -- "$self")" && pwd) || return 1
    script=$here/tools/build_ghostagent.py
    pins=$here/tools/pins-linux.conf
    if [ ! -f "$script" ] || [ ! -f "$pins" ]; then
        echo "Cannot find tools/build_ghostagent.py and tools/pins-linux.conf next to this file."
        echo "Unpack the whole archive first, then run build-ghostagent.sh from the unpacked folder."
        return 1
    fi
    if [ "$(uname -s)" != Linux ]; then
        echo "build-ghostagent.sh is for Linux. On Windows, run \"Build GhostAgent.cmd\"."
        return 1
    fi
    case $(uname -m) in
        x86_64|amd64) arch=x64 ;;
        *)
            echo "GhostAgent needs a 64-bit x86 PC on Linux; this one is $(uname -m)."
            return 1 ;;
    esac

    # A drive mounted "noexec" lets no program on it run, so GhostAgent could not start from it.
    # Say so before anything is downloaded. (The build checks again, without needing findmnt.)
    if command -v findmnt >/dev/null 2>&1; then
        case ",$(findmnt -n -o OPTIONS -T "$here" 2>/dev/null)," in
            *,noexec,*)
                echo "This drive is mounted with the noexec option, so no program on it may run and"
                echo "GhostAgent could not start from it. Mount the drive without noexec, or put the"
                echo "GhostAgent folder on a drive that allows programs."
                return 1 ;;
        esac
    fi

    # The stick's own Python, when an earlier build finished installing it. The build answers 75
    # when it has to replace that very Python; then the one from the cache takes over below.
    stick_py=$here/GhostAgent/linux/python/bin/python3.14
    if [ -f "$here/GhostAgent/linux/python/.component" ] && [ -x "$stick_py" ] &&
       "$stick_py" -I -B -c 'import argparse, hashlib, json, shutil, subprocess, tarfile, zipfile' 2>/dev/null; then
        "$stick_py" -I -B "$script" "$@"
        rc=$?
        if [ "$rc" -ne 75 ]; then
            return "$rc"
        fi
    fi

    for tool in curl tar sha256sum; do
        if ! command -v "$tool" >/dev/null 2>&1; then
            echo "$tool is missing. Install it with the system's package manager, then run the build again."
            return 1
        fi
    done
    if [ -z "$HOME" ] && [ -z "$XDG_CACHE_HOME" ]; then
        echo "HOME is not set, so there is no place for the downloads."
        return 1
    fi
    case $XDG_CACHE_HOME in
        /*) cache=$XDG_CACHE_HOME/GhostAgent-build ;;
        *)  cache=$HOME/.cache/GhostAgent-build ;;
    esac

    # The Python pin for this architecture: "python <version>/<arch> <name> <size> <sha256> <url>".
    line=$(grep "^python [^ ]*/$arch " "$pins" | head -n 1)
    IFS=' ' read -r _kind _key name size sha url _rest <<PIN
$line
PIN
    if [ -z "$url" ]; then
        echo "tools/pins-linux.conf has no Python for $arch."
        return 1
    fi

    # --proxy applies to this download too.
    proxy=
    prev=
    for arg in "$@"; do
        case $arg in
            --proxy=*) proxy=${arg#--proxy=} ;;
        esac
        if [ "$prev" = --proxy ]; then
            proxy=$arg
        fi
        prev=$arg
    done

    boot=$cache/python/bin/python3.14
    if [ ! -x "$boot" ] || [ "$(cat "$cache/python/.sha256" 2>/dev/null)" != "$sha" ]; then
        mkdir -p "$cache" || return 1
        archive=$cache/$name
        if [ ! -f "$archive" ] || [ "$(wc -c < "$archive" | tr -d ' ')" != "$size" ] ||
           [ "$(sha256sum "$archive" | cut -d ' ' -f 1)" != "$sha" ]; then
            rm -f "$archive"
            echo "Fetching the portable Python that runs the build ($name)"
            tries=0
            # Each try continues (-C -) from the bytes already on disk.
            until curl -q -L --fail --proto =https --proto-redir =https -C - --retry 3 \
                       --speed-limit 102400 --speed-time 60 --connect-timeout 30 \
                       ${proxy:+--proxy "$proxy"} -o "$archive.part" "$url"; do
                rc=$?
                tries=$((tries + 1))
                case $rc in
                    # The server cannot continue from here, or refused: start this file again.
                    22|33) rm -f "$archive.part" ;;
                esac
                if [ "$tries" -ge 10 ]; then
                    echo "Downloading $name did not finish (curl exit code $rc). Check the internet"
                    echo "connection and run the build again: it continues where it stopped."
                    return 1
                fi
                echo "   the download stopped (curl exit code $rc); trying again in 5 s"
                sleep 5
            done
            got=$(sha256sum "$archive.part" | cut -d ' ' -f 1)
            if [ "$got" != "$sha" ]; then
                rm -f "$archive.part"
                echo "The server's file differs from the pinned version: $name"
                echo "  expected SHA-256 $sha"
                echo "  received SHA-256 $got"
                echo "Nothing from it was used. If this happens again, the pinned version needs updating."
                return 1
            fi
            mv -f "$archive.part" "$archive" || return 1
        fi
        rm -rf "$cache/python" "$cache/python.tmp"
        mkdir -p "$cache/python.tmp" && tar -xzf "$archive" -C "$cache/python.tmp" &&
            mv "$cache/python.tmp/python" "$cache/python" && rmdir "$cache/python.tmp"
        if [ $? -ne 0 ] || [ ! -f "$boot" ]; then
            echo "Could not unpack $archive into $cache."
            return 1
        fi
        echo "$sha" > "$cache/python/.sha256"
    fi
    if ! "$boot" -I -B -c 'import sys' 2>/dev/null; then
        echo "This system did not run the portable Python in $cache/python."
        echo "It needs a glibc-based Linux (not Alpine), and a home folder that allows programs to run."
        return 1
    fi

    "$boot" -I -B "$script" "$@"
    rc=$?
    # A finished build has deleted its downloads (unless --keep-downloads); what is left of the
    # cache is the Python that was running it.
    if [ "$rc" -eq 0 ] && [ "$(ls -A "$cache" 2>/dev/null)" = python ]; then
        rm -rf "$cache"
    fi
    return "$rc"
}

main "$@"; rc=$?; if [ "$rc" -ne 0 ] && [ "$rc" -ne 130 ]; then echo; echo "The build stopped (see the message above). Once that is sorted out, run it again: it continues where it left off."; fi; exit "$rc"
