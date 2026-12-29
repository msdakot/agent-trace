"""Seal a session's chain head in a file outside the trace store.

The hash chain in ``events.ndjson`` shows an edit only while the later hashes
stay as they were. Whoever can write the store can also rebuild every hash,
or drop events from the end. A seal is one small record of the chain head
(``root_hash`` and ``total_events``) that is appended to
``$XDG_STATE_HOME/agent-strace/anchors.ndjson``, outside the repository.
``validate`` compares the session with its seals.

Sealing is off by default. ``"anchor": {"enabled": true}`` in the user's
``~/.config/agent-trace/settings.json`` turns it on. Neither that file nor the
anchor file is used when it is inside the repository or the trace store,
because the recorded agent can write there.

A seal says what the chain head was when it was written, not that the events
before it are true. The same OS user can still write the anchor file.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .fileutil import (
    file_lock,
    fsync_directory,
    open_regular_file,
    open_regular_file_for_append,
)
from .global_scope import ScopeError, git_root, normalize_origin, origin_url, run_git, settings_path
from .inert import inert

if TYPE_CHECKING:
    from .store import TraceStore

SEAL_SCHEMA = "agent-strace-seal/v1"
ANCHOR_FILE_NAME = "anchors.ndjson"

REASON_STOP = "stop"
REASON_SESSION_END = "session_end"
REASON_TENANT_TAG = "tenant_tag"

# Every seal matches, and the last one covers the last event.
ANCHORED = "anchored"
# Every seal matches, and events follow the last sealed one.
EXTENDED = "extended"
# The session holds fewer events than were sealed.
TRUNCATED = "truncated"
# An event at or before a sealed one is not the event that was sealed.
REWRITTEN = "rewritten"
# No seal was found for the session.
UNANCHORED = "unanchored"
# The trace could not be read far enough to compare it.
NOT_CHECKED = "not_checked"

# Best first: the order in which seals of copies of a store are preferred.
_STATE_ORDER = (ANCHORED, EXTENDED, TRUNCATED, REWRITTEN)

# A hook must not wait long for another process that holds the anchor file.
_LOCK_TIMEOUT = 2.0
# Seals are a few hundred bytes. A longer line is not one.
_MAX_SEAL_BYTES = 16 * 1024


class SealError(Exception):
    """A seal could not be written, or an anchor location was refused."""


@dataclass(frozen=True)
class AnchorResult:
    """How a session compares with its seals."""

    state: str
    seals: int = 0
    # Events covered by the last seal that matches.
    sealed_events: int = 0
    # When that seal was written.
    sealed_at: float | None = None
    # Why no seal could be read, for ``unanchored``.
    reason: str = ""

    @property
    def matches(self) -> bool:
        return self.state in (ANCHORED, EXTENDED)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "state": self.state,
            "seals": self.seals,
            "sealed_events": self.sealed_events,
            "sealed_at": self.sealed_at,
        }
        if self.reason:
            payload["reason"] = self.reason
        return payload


# ---------------------------------------------------------------------------
# Locations
# ---------------------------------------------------------------------------

def anchors_path() -> Path:
    """Return ``$XDG_STATE_HOME/agent-strace/anchors.ndjson``, else under ``~/.local/state``."""
    xdg = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg) if xdg and os.path.isabs(xdg) else Path.home() / ".local" / "state"
    return base / "agent-strace" / ANCHOR_FILE_NAME


def _real(path: str | Path) -> Path:
    return Path(os.path.normcase(os.path.realpath(path)))


def _agent_roots(store_dir: Path, cwd: Path | None) -> set[Path]:
    """Return the trace store and the repositories the recorded agent works in."""
    store = _real(store_dir)
    roots = {store}
    for start in (store, None if cwd is None else _real(cwd)):
        repository = None if start is None else git_root(start)
        if repository is not None:
            roots.add(repository)
    return roots


def _require_outside(path: Path, store_dir: Path, cwd: Path | None) -> Path:
    """Return *path*, or raise SealError when the recorded agent's repository holds it.

    A repository can set the environment of its hooks, so XDG_STATE_HOME and
    XDG_CONFIG_HOME can name a folder inside it.
    """
    real = _real(path)
    for root in _agent_roots(store_dir, cwd):
        if real == root or root in real.parents:
            raise SealError(f"{path} is inside {root}, where the recorded agent can write")
    return path


def sealing_enabled(store_dir: Path, cwd: Path | None = None) -> bool:
    """Return whether the user's settings file turns sealing on.

    A missing file, or one with no ``anchor`` section, leaves it off. Raises
    SealError when the file can't be used.
    """
    path = settings_path()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    except (OSError, ValueError) as exc:
        raise SealError(f"cannot read {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise SealError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise SealError(f"{path} must hold a JSON object")
    section = data.get("anchor")
    if section is None:
        return False
    if not isinstance(section, dict) or not isinstance(section.get("enabled"), bool):
        raise SealError(f'{path}: "anchor" needs "enabled": true or false')
    if not section["enabled"]:
        return False
    _require_outside(path, store_dir, cwd)
    return True


def _store_id(store_dir: str | Path) -> str:
    """Identify a trace store by its path.

    One session ID can be in two stores: an agent that changes directory
    records into the store there, and a store can be copied.
    """
    return hashlib.sha256(os.fsencode(_real(store_dir))).hexdigest()


# ---------------------------------------------------------------------------
# Reading seals
# ---------------------------------------------------------------------------

def _line_hash(line: bytes) -> str:
    return hashlib.sha256(line).hexdigest()


def _is_seal(record: object, session_id: str) -> bool:
    return (
        isinstance(record, dict)
        and record.get("schema") == SEAL_SCHEMA
        and record.get("session_id") == session_id
        and isinstance(record.get("root_hash"), str)
        and type(record.get("total_events")) is int
        and record["total_events"] > 0
    )


def _read_seals(path: Path, session_id: str) -> list[dict[str, Any]]:
    """Return the session's seals in the order they were written.

    A line that is not a seal is skipped: a write that was cut short must not
    hide the seals around it. Raises OSError when the file can't be read.
    """
    try:
        descriptor = open_regular_file(path)
    except FileNotFoundError:
        return []
    # As the writer serialises it, so most other lines are never parsed.
    needle = json.dumps(session_id).encode("ascii")
    seals = []
    with open(descriptor, "rb") as handle:
        while line := handle.readline(_MAX_SEAL_BYTES):
            if needle not in line:
                continue
            try:
                record = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if _is_seal(record, session_id):
                seals.append(record)
    return seals


def _effective(seals: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop the seals that a tenant tag replaced.

    Tagging rewrites every line, so no earlier seal can match after it. Its
    seal is written only when the session matched its seals before the tag.
    """
    current: list[dict[str, Any]] = []
    for seal in seals:
        if seal.get("reason") == REASON_TENANT_TAG:
            current = []
        current.append(seal)
    return current


def _chain_broken_at(lines: Sequence[bytes]) -> int | None:
    from .audit import verify_chain_lines

    return verify_chain_lines(
        [line.decode("utf-8", "surrogateescape") for line in lines]
    ).broken_at


def _compare(
    seals: Sequence[dict[str, Any]], lines: Sequence[bytes], broken_at: int | None,
) -> AnchorResult:
    """Compare *lines* with the seals of one store.

    Each seal is checked at its own position, so events added since do not
    matter. A sealed hash covers the events before it only through the links,
    so a break in them at or before that position fails the seal too.
    """
    sealed_events, sealed_at = 0, None
    truncated = rewritten = False
    for seal in seals:
        count = seal["total_events"]
        if count > len(lines):
            truncated = True
        elif (
            (broken_at is not None and broken_at < count)
            or _line_hash(lines[count - 1]) != seal["root_hash"]
        ):
            rewritten = True
        elif count >= sealed_events:
            sealed_events = count
            written = seal.get("sealed_at")
            sealed_at = written if type(written) in (int, float) else None
    if rewritten:
        state = REWRITTEN
    elif truncated:
        state = TRUNCATED
    elif sealed_events < len(lines):
        state = EXTENDED
    else:
        state = ANCHORED
    return AnchorResult(state, len(seals), sealed_events, sealed_at)


@dataclass(frozen=True)
class SessionSeals:
    """A session's seals, by the ID of the store each one was written for."""

    by_store: dict[str, list[dict[str, Any]]]
    reason: str = ""

    def compare(
        self, store_dir: Path, lines: Sequence[bytes], broken_at: int | None,
    ) -> AnchorResult:
        """Compare the event lines of the session in *store_dir* with the seals.

        *broken_at* is the 0-based index of the first broken link, or None.
        """
        if not self.by_store:
            return AnchorResult(UNANCHORED, reason=self.reason)
        own = self.by_store.get(_store_id(store_dir))
        # A store that was moved or copied has seals under its old path only.
        results = [
            _compare(_effective(seals), lines, broken_at)
            for seals in ([own] if own else self.by_store.values())
        ]
        return min(results, key=lambda result: _STATE_ORDER.index(result.state))


def _load_seals(path: Path, session_id: str) -> SessionSeals:
    by_store: dict[str, list[dict[str, Any]]] = {}
    for seal in _read_seals(path, session_id):
        store = seal.get("store")
        by_store.setdefault(store if isinstance(store, str) else "", []).append(seal)
    return SessionSeals(by_store)


def load_session_seals(store_dir: Path, session_id: str) -> SessionSeals:
    """Read a session's seals from the local anchor file.

    Read them before the events: a hook can append an event and its seal in
    between, and a seal with no event would look like a deleted one.
    """
    try:
        path = _require_outside(anchors_path(), store_dir, None)
        return _load_seals(path, session_id)
    except (OSError, RuntimeError, SealError) as exc:
        return SessionSeals({}, reason=f"cannot read the anchor file: {exc}")


# ---------------------------------------------------------------------------
# Writing seals
# ---------------------------------------------------------------------------

def _append(path: Path, seal: dict[str, Any]) -> None:
    line = json.dumps(seal, separators=(",", ":")).encode("ascii") + b"\n"
    if len(line) > _MAX_SEAL_BYTES:
        raise SealError("the seal is too long")
    with file_lock(path, timeout=_LOCK_TIMEOUT):
        new_file = not path.exists()
        descriptor = open_regular_file_for_append(path, 0o600, follow_symlinks=False)
        with open(descriptor, "ab") as handle:
            if not new_file and not _ends_with_newline(path):
                # An earlier write was cut short. Keep it off this line.
                line = b"\n" + line
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        if new_file:
            fsync_directory(path.parent)


def _ends_with_newline(path: Path) -> bool:
    with open(open_regular_file(path), "rb") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            return True
        handle.seek(-1, os.SEEK_END)
        return handle.read(1) == b"\n"


def _code_position(cwd: Path) -> dict[str, str]:
    """Return the repository and HEAD commit of *cwd*, as far as git can tell."""
    repository = git_root(_real(cwd))
    if repository is None:
        return {}
    position = {}
    try:
        origin = normalize_origin(origin_url(cwd) or "", resolve_host=None)
        # No user name or password: normalize_origin keeps host and path only.
        position["repo"] = origin or f"path-sha256:{hashlib.sha256(os.fsencode(repository)).hexdigest()}"
        head = run_git(cwd, "rev-parse", "--verify", "--quiet", "HEAD")
        if head is not None and head.returncode == 0:
            position["head"] = head.stdout.strip()
    except (ScopeError, ValueError):
        # The chain head matters more than where the code was.
        pass
    return position


def _new_seal(
    store_dir: Path, session_id: str, lines: Sequence[bytes], reason: str,
) -> dict[str, Any]:
    return {
        "schema": SEAL_SCHEMA,
        "session_id": session_id,
        "root_hash": _line_hash(lines[-1]),
        "total_events": len(lines),
        "sealed_at": time.time(),
        "reason": reason,
        "store": _store_id(store_dir),
    }


def seal_session(
    store: TraceStore,
    session_id: str,
    reason: str,
    *,
    cwd: str | Path | None = None,
    ended_at: float | None = None,
) -> bool:
    """Append a seal of the session's current chain head; return False when sealing is off.

    Raises SealError or OSError when sealing is on and no seal was written. A
    chain with a broken link is not sealed: a seal says that the links before
    its position held.
    """
    where = Path(cwd) if cwd else Path.cwd()
    if not sealing_enabled(store.base_dir, where):
        return False
    path = _require_outside(anchors_path(), store.base_dir, where)
    position = _code_position(where)
    # The store lock orders seals with tag_session, which rewrites the lines.
    with store.write_lock():
        events = store._session_file(session_id, "events.ndjson", "event stream")
        # Split as validate does, so both count the same lines.
        lines = [line for line in events.read_bytes().splitlines() if line.strip()]
        if not lines:
            return False
        broken_at = _chain_broken_at(lines)
        if broken_at is not None:
            raise SealError(f"the hash chain is broken at event #{broken_at}")
        seal = _new_seal(store.base_dir, session_id, lines, reason)
        if ended_at is not None:
            seal["ended_at"] = ended_at
        _append(path, {**seal, **position})
    return True


def _warn_not_resealed(session_id: str, exc: Exception) -> None:
    sys.stderr.write(
        f"agent-strace: no new seal for tagged session {inert(session_id)}; validate will "
        f"report it as {REWRITTEN}: {inert(str(exc))}\n"
    )


def reseal_tagged_session(
    store_dir: Path, session_id: str, before: Sequence[str], after: Sequence[str],
) -> None:
    """Seal the lines that tag_session is about to write, when the session has seals.

    Called under the store lock, before the lines are written, so a crash in
    between leaves a journal that repeats the tag and finds this seal. The
    session must match its seals first: a tag must not clear an edit. This
    does not consult the setting, since a sealed session would otherwise read
    as rewritten once sealing is turned off. A failure never stops the tag.
    """
    old = [line.encode("utf-8") for line in before]
    new = [line.encode("utf-8") for line in after]
    if not new or old == new:
        return
    try:
        path = anchors_path()
        if not path.exists():
            return
        _require_outside(path, store_dir, None)
        result = _load_seals(path, session_id).compare(store_dir, old, _chain_broken_at(old))
        if not result.matches:
            return
        seal = _new_seal(store_dir, session_id, new, REASON_TENANT_TAG)
        seal["replaces_root_hash"] = _line_hash(old[-1])
        _append(path, seal)
    except (OSError, RuntimeError, SealError) as exc:
        _warn_not_resealed(session_id, exc)


def undo_tag_seal(store_dir: Path, session_id: str, restored: Sequence[str]) -> None:
    """Seal the lines that a failed tag_session restored, if the tag was sealed."""
    if not restored:
        return
    lines = [line.encode("utf-8") for line in restored]
    try:
        path = anchors_path()
        if not path.exists():
            return
        _require_outside(path, store_dir, None)
        store_id = _store_id(store_dir)
        seals = [seal for seal in _read_seals(path, session_id) if seal.get("store") == store_id]
        if (
            not seals
            or seals[-1].get("reason") != REASON_TENANT_TAG
            or seals[-1].get("replaces_root_hash") != _line_hash(lines[-1])
        ):
            return
        seal = _new_seal(store_dir, session_id, lines, REASON_TENANT_TAG)
        seal["replaces_root_hash"] = seals[-1]["root_hash"]
        _append(path, seal)
    except (OSError, RuntimeError, SealError) as exc:
        _warn_not_resealed(session_id, exc)
