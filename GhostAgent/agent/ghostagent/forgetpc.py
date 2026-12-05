"""/forget-pc: what GhostAgent may have left on this PC, and removing it."""

import os
import shutil
import stat
from pathlib import Path

from . import paths
from .browsercache import (FolderLock, _folder_key, browser_cache_dir, browser_caches_to_forget, delete_browser_cache,
                           is_browser_cache_name, prune_browser_caches, temp_folder)
from .console import c, info, warn
from .linuxsys import linux_single_instance_file, linux_single_instance_holder
from .paths import pc_data_dir, screenshots_dir, xdg_folder
from .terminal import terminal_output_dir


# --------------------------------------------------------------------------------------------
# /forget-pc: what GhostAgent may have left on this PC, and removing it
# --------------------------------------------------------------------------------------------

def pc_leftovers(settings=None):
    """[(what, path)] for everything GhostAgent keeps on this PC that exists right now."""
    base = pc_data_dir()
    items = [
        ("the copy of the model", base / "models"),
        ("the copy of the model from before the rename", base.parent / "HoloAgent"),
        ("saved screenshots", screenshots_dir()),
        *browser_caches_to_forget(),
        ("the browser profile kept on this PC", base / "browser-profile"),
        ("the Edge profile kept on this PC", base / "browser-profile-edge"),
        ("the agent's Chrome profile on this PC (browser chrome-agent)", base / "chrome-profile"),
        ("logs kept on this PC (read-only drive)", base / "logs"),
        ("downloads kept on this PC (read-only drive)", base / "downloads"),
        ("this PC's answers to GhostAgent's questions", base / "pc.json"),
    ]
    if os.name != "nt":
        # Linux never had the folder from before the rename; one of that name is another program's.
        items = [(what, path) for what, path in items if path != base.parent / "HoloAgent"]
        # Linux can fall back to an installed Google Chrome with a profile of the agent's own, next to
        # the one for Edge (browser.LINUX_INSTALLED_BROWSERS).
        at = [path for _, path in items].index(base / "browser-profile-edge") + 1
        items.insert(at, ("the Chrome profile kept on this PC", base / "browser-profile-chrome"))
        items.append(("what the build downloaded to this PC", xdg_folder("XDG_CACHE_HOME", ".cache") / "GhostAgent-build"))
        at = [path for _, path in items].index(screenshots_dir()) + 1
        items.insert(at, ("what terminal commands printed", terminal_output_dir()))
        lock = _linux_instance_lock()
        if lock is not None:
            items.append(("the file that keeps a second GhostAgent from starting", lock))
    return [(what, path) for what, path in items if path.exists()]


def _linux_instance_lock():
    """Linux: the empty file that marks a running agent (see linux_single_instance), when there is
    one and it is this account's own, else None. It outlives the agent, until the PC is restarted or
    the account logs out, and its name says what was used here."""
    path = Path(linux_single_instance_file())
    try:
        found = os.lstat(path)
    except OSError:
        return None
    return path if stat.S_ISREG(found.st_mode) and found.st_uid == os.getuid() else None


def _linux_in_use(path):
    """Linux: True for a folder a running browser of this agent still writes to: the cache whose
    lock this agent holds, or a profile with a browser's lock in it. Linux would delete such a
    folder at once, and the browser would then write it again, so it has to wait like on Windows."""
    return FolderLock.holds(path) or os.path.islink(path / "SingletonLock")


def _linux_remove_cache_folder():
    """Linux: the browser caches sit in a folder of their own (on Windows, in TEMP itself). Remove
    it once it is empty."""
    if os.name != "nt":
        try:
            temp_folder().rmdir()
        except OSError:
            pass


def remove_path(path):
    """Delete a file or folder. True when it is gone afterwards."""
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink()
    except OSError:
        pass
    return not path.exists()


def forget_pc(settings, later):
    """The /forget-pc command: list what GhostAgent keeps on this PC, and after a yes, delete it.
    What is still in use (the model the server has open, the running browser's cache, this run's
    log) is added to `later` and deleted when GhostAgent closes."""
    items = pc_leftovers(settings)
    if not items:
        info("GhostAgent keeps nothing on this PC right now.")
        return
    print(c("  GhostAgent keeps these on this PC:", "1;33"))
    for what, path in items:
        print(f"    {what}: {path}")
    try:
        answer = input(c("  Delete them? [y/N] ", "1;33")).strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = ""
        print()
    if answer not in ("y", "yes"):
        info("Nothing was deleted.")
        return
    own_cache = _folder_key(browser_cache_dir())
    for what, path in items:
        if (is_browser_cache_name(path.name) and path.parent == temp_folder() and not FolderLock.holds(path)
                and _folder_key(path) != own_cache):
            # A cache an earlier run left goes only while no agent holds it (one may have started since),
            # and is never left for later: by then it may be another agent's.
            if delete_browser_cache(path):
                info(f"deleted {what}")
            else:
                info(f"{what} is now in use by another GhostAgent window, so it was left alone")
            continue
        if os.name != "nt" and path == _linux_instance_lock():
            # Deleted under a running agent, it would let a second one start beside it.
            holder = linux_single_instance_holder(path)
            if holder == "other":
                info(f"{what} is in use by another GhostAgent window, so it was left alone")
                continue
            if holder == "this":
                later.append((what, path))
                info(f"{what} is in use; it is deleted when GhostAgent closes")
                continue
        if os.name != "nt" and _linux_in_use(path):
            later.append((what, path))
            info(f"{what} is in use; it is deleted when GhostAgent closes")
            continue
        if remove_path(path):
            info(f"deleted {what}")
        else:
            later.append((what, path))
            info(f"{what} is in use; it is deleted when GhostAgent closes")
    prune_browser_caches(keep=browser_cache_dir())  # caches left by earlier runs that no agent holds
    base = pc_data_dir()
    try:
        base.rmdir()  # only when empty
    except OSError:
        pass
    _linux_remove_cache_folder()


def finish_forget_pc(later):
    """At exit, after the browser and the model server have stopped: delete what /forget-pc could
    not delete while it was in use."""
    if not later:
        return
    if paths._CONSOLE_LOG is not None and any(paths._CONSOLE_LOG.path.is_relative_to(p) for _, p in later if p.is_dir()):
        paths._CONSOLE_LOG.close()  # this run's log is among them: it can only go once it is closed
        paths._CONSOLE_LOG = None
    left = [(what, path) for what, path in later if not remove_path(path)]
    try:
        pc_data_dir().rmdir()
    except OSError:
        pass
    _linux_remove_cache_folder()
    for what, path in left:
        warn(f"Could not delete {what} ({path}); delete it by hand once GhostAgent is closed.")
