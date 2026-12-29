"""Seals of the chain head in a file outside the trace store, and how validate reads them."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import _no_telemetry  # noqa: F401
except ImportError:  # pragma: no cover - run as a package module
    from tests import _no_telemetry  # noqa: F401

from agent_trace import seal as seal_module
from agent_trace import store as store_module
from agent_trace.cli import build_parser
from agent_trace.hooks import hook_main
from agent_trace.store import TraceStore
from agent_trace.validation import cmd_validate, validate_trace_directory

SESSION = "0123456789abcdef"


def _relink(events):
    """Serialise *events* with every prev_hash rebuilt, as someone hiding an edit would."""
    lines, previous = [], b""
    for event in events:
        event = dict(event)
        event.pop("prev_hash", None)
        if previous:
            event["prev_hash"] = hashlib.sha256(previous).hexdigest()
        previous = json.dumps(event, separators=(",", ":")).encode()
        lines.append(previous)
    return b"\n".join(lines) + b"\n"


class SealCase(unittest.TestCase):
    enabled = True

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(os.path.realpath(temporary.name))
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.store_dir = self.repo / ".agent-traces"
        self.anchors = self.root / "state" / "agent-strace" / "anchors.ndjson"
        self.settings = self.root / "config" / "agent-trace" / "settings.json"
        environment = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("AGENT_STRACE_", "AGENT_TRACE_", "GIT_"))
            or key == "AGENT_STRACE_TELEMETRY"
        }
        environment.update({
            "AGENT_TRACE_DIR": str(self.store_dir),
            "XDG_STATE_HOME": str(self.root / "state"),
            "XDG_CONFIG_HOME": str(self.root / "config"),
        })
        patcher = patch.dict(os.environ, environment, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        if self.enabled:
            self.configure({"anchor": {"enabled": True}})

    def configure(self, settings):
        self.settings.parent.mkdir(parents=True, exist_ok=True)
        self.settings.write_text(
            settings if isinstance(settings, str) else json.dumps(settings), encoding="utf-8"
        )

    def hook(self, event, session_id=SESSION, **payload):
        payload = {"session_id": session_id, "cwd": str(self.repo), **payload}
        errors = io.StringIO()
        with patch("sys.stdin", io.StringIO(json.dumps(payload))), \
                contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.suppress(SystemExit):
            hook_main([event])
        return errors.getvalue()

    def turn(self, output="1 failed", session_id=SESSION):
        self.hook("user-prompt", session_id, prompt="run the tests")
        self.hook("pre-tool", session_id, tool_name="Bash", tool_use_id=output,
                  tool_input={"command": "pytest"})
        self.hook("post-tool", session_id, tool_name="Bash", tool_use_id=output,
                  tool_input={"command": "pytest"}, tool_response=output)
        return self.hook("stop", session_id, last_assistant_message="done")

    def session(self, session_id=SESSION):
        self.hook("session-start", session_id, source="startup")
        self.turn(session_id=session_id)
        self.hook("session-end", session_id)

    @property
    def events_path(self):
        return self.store_dir / SESSION / "events.ndjson"

    def events(self):
        return [json.loads(line) for line in self.events_path.read_bytes().splitlines()]

    def seals(self):
        if not self.anchors.exists():
            return []
        return [json.loads(line) for line in self.anchors.read_bytes().splitlines()]

    def edit(self, change):
        events = self.events()
        self.events_path.write_bytes(_relink(change(events) or events))

    def validate(self, target=None, **options):
        return validate_trace_directory(
            target or self.store_dir / SESSION, **{"use_anchors": True, **options}
        )

    def codes(self, report):
        return {finding.code for finding in report.findings if finding.severity == "error"}


def _pass_the_test(events):
    for event in events:
        if event["event_type"] == "tool_result":
            event["data"] = json.loads(json.dumps(event["data"]).replace("1 failed", "4 passed"))


class TestSealing(SealCase):
    def test_each_stop_and_the_session_end_write_a_seal(self):
        self.session()
        stop, end = self.seals()
        lines = self.events_path.read_bytes().splitlines()
        self.assertEqual([stop["reason"], end["reason"]], ["stop", "session_end"])
        self.assertEqual([stop["total_events"], end["total_events"]], [len(lines) - 1, len(lines)])
        self.assertEqual(stop["root_hash"], hashlib.sha256(lines[-2]).hexdigest())
        self.assertEqual(end["root_hash"], hashlib.sha256(lines[-1]).hexdigest())
        meta = json.loads((self.store_dir / SESSION / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(end["ended_at"], meta["ended_at"])
        self.assertNotIn("ended_at", stop)
        for record in (stop, end):
            self.assertEqual(record["schema"], "agent-strace-seal/v1")
            self.assertEqual(record["session_id"], SESSION)

    def test_seal_holds_no_content(self):
        self.session()
        text = self.anchors.read_text(encoding="utf-8")
        for value in ("pytest", "failed", "run the tests", "done", str(self.root)):
            self.assertNotIn(value, text)

    @unittest.skipIf(os.name == "nt", "POSIX file modes")
    def test_anchor_file_is_private(self):
        self.session()
        self.assertEqual(stat.S_IMODE(self.anchors.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.anchors.parent.stat().st_mode), 0o700)

    def test_repository_and_head_without_credentials(self):
        def git(*args):
            return subprocess.run(
                ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
                 "-c", "commit.gpgsign=false", *args],
                check=True, capture_output=True, text=True,
            ).stdout.strip()

        git("init", "-q")
        git("commit", "-q", "--allow-empty", "-m", "first")
        self.session()
        self.assertTrue(self.seals()[-1]["repo"].startswith("path-sha256:"))
        self.assertEqual(self.seals()[-1]["head"], git("rev-parse", "HEAD"))
        git("remote", "add", "origin", "https://user:hunter2@example.com/Org/repo.git")
        self.hook("session-start", source="resume")
        self.turn()
        self.assertEqual(self.seals()[-1]["repo"], "example.com/org/repo")
        self.assertNotIn("hunter2", self.anchors.read_text(encoding="utf-8"))

    def test_collector_sessions_are_not_sealed(self):
        with patch.dict(os.environ, {"AGENT_STRACE_ENDPOINT": "http://127.0.0.1:9"}), \
                patch("agent_trace.server.send_event_to_endpoint"), \
                patch("agent_trace.server.send_session_meta_to_endpoint"):
            self.hook("session-start", source="startup")
            self.assertEqual(self.turn(), "")
        self.assertFalse(self.anchors.exists())

    def test_broken_chain_is_not_sealed(self):
        self.hook("session-start", source="startup")
        self.turn()
        self.events_path.write_bytes(self.events_path.read_bytes().replace(b"1 failed", b"4 passed"))
        self.assertIn("hash chain is broken", self.turn("again"))
        self.assertEqual(len(self.seals()), 1)

    def test_a_failure_to_seal_keeps_the_event(self):
        self.anchors.mkdir(parents=True)
        self.hook("session-start", source="startup")
        self.assertIn("session not sealed", self.turn())
        self.assertEqual(self.events()[-1]["event_type"], "assistant_response")

    @unittest.skipIf(os.name == "nt", "needs symlinks")
    def test_symlinked_anchor_file_is_refused(self):
        self.anchors.parent.mkdir(parents=True)
        victim = self.root / "victim"
        victim.write_text("keep", encoding="utf-8")
        self.anchors.symlink_to(victim)
        self.session()
        self.assertEqual(victim.read_text(encoding="utf-8"), "keep")

    def test_a_cut_off_line_does_not_spoil_the_next_seal(self):
        self.anchors.parent.mkdir(parents=True)
        self.anchors.write_bytes(b'{"schema":"agent-strace-seal/v1","session_id":"' + SESSION.encode())
        self.hook("session-start", source="startup")
        self.turn()
        self.assertEqual(self.validate().anchor.seals, 1)
        self.assertEqual(self.validate().anchor.state, "anchored")


class TestSwitch(SealCase):
    enabled = False

    def test_off_by_default(self):
        self.session()
        self.assertFalse(self.anchors.exists())
        self.assertFalse(self.anchors.parent.exists())
        report = self.validate()
        self.assertEqual((report.status, report.anchor.state), ("valid", "unanchored"))

    def test_other_settings_leave_it_off(self):
        for settings in ({}, {"repos": {}}, {"anchor": {"enabled": False}}):
            with self.subTest(settings):
                self.configure(settings)
                self.assertEqual(self.turn(), "")
                self.assertFalse(self.anchors.exists())

    def test_unusable_settings_are_reported(self):
        for settings in ("{", "[]", {"anchor": True}, {"anchor": {"enabled": "yes"}}, {"anchor": {}}):
            with self.subTest(settings):
                self.configure(settings)
                self.assertIn("session not sealed", self.turn())
                self.assertFalse(self.anchors.exists())

    def test_settings_inside_the_repository_are_ignored(self):
        (self.repo / ".git").mkdir()
        self.settings = self.repo / "config" / "agent-trace" / "settings.json"
        self.configure({"anchor": {"enabled": True}})
        with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(self.repo / "config")}):
            self.assertIn("the recorded agent can write", self.turn())
        self.assertFalse(self.anchors.exists())

    def test_anchor_file_inside_the_repository_is_refused(self):
        (self.repo / ".git").mkdir()
        self.configure({"anchor": {"enabled": True}})
        self.session()
        inside = self.repo / "state"
        with patch.dict(os.environ, {"XDG_STATE_HOME": str(inside)}):
            self.assertIn("the recorded agent can write", self.turn())
            self.assertFalse(inside.exists())
            # Nor does validate believe a file the agent could have planted.
            shutil.copytree(self.root / "state", inside)
            report = self.validate(require_anchor=True)
        self.assertEqual(report.anchor.state, "unanchored")
        self.assertIn("anchor_missing", self.codes(report))

    @unittest.skipIf(os.name == "nt", "needs symlinks")
    def test_a_link_into_the_repository_is_refused(self):
        (self.repo / ".git").mkdir()
        self.configure({"anchor": {"enabled": True}})
        (self.repo / "state").mkdir()
        (self.root / "state").symlink_to(self.repo / "state")
        self.assertIn("the recorded agent can write", self.turn())
        self.assertEqual(list((self.repo / "state").iterdir()), [])


class TestValidate(SealCase):
    def test_untouched_session_is_anchored(self):
        self.session()
        report = self.validate(require_anchor=True)
        self.assertEqual((report.status, report.anchor.state), ("valid", "anchored"))
        self.assertEqual(report.anchor.sealed_events, len(self.events()))
        # The hash-chain state keeps its meaning.
        self.assertEqual(report.hash_chain["state"], "unanchored")

    def test_edit_with_a_rebuilt_chain_is_rewritten(self):
        self.session()
        self.edit(_pass_the_test)
        self.assertEqual(self.validate(use_anchors=False).status, "valid")
        report = self.validate()
        self.assertEqual((report.status, report.anchor.state), ("invalid", "rewritten"))
        self.assertIn("anchor_rewritten", self.codes(report))
        self.assertIn("tampered", report.labels)

    def test_edit_between_two_stops_is_rewritten(self):
        self.hook("session-start", source="startup")
        self.turn()
        self.edit(_pass_the_test)
        self.turn("second")
        self.hook("session-end")
        # The last seal matches; the first one does not.
        report = self.validate()
        self.assertEqual(report.anchor.sealed_events, len(self.events()))
        self.assertEqual(report.anchor.state, "rewritten")

    def test_edit_without_a_rebuilt_chain_is_rewritten(self):
        self.session()
        self.events_path.write_bytes(self.events_path.read_bytes().replace(b"1 failed", b"4 passed"))
        report = self.validate()
        self.assertEqual((report.hash_chain["state"], report.anchor.state), ("broken", "rewritten"))

    def test_events_deleted_from_the_end_are_truncated(self):
        self.session()
        lines = self.events_path.read_bytes().splitlines(keepends=True)
        self.events_path.write_bytes(b"".join(lines[:-1]))
        report = self.validate()
        self.assertEqual(report.anchor.state, "truncated")
        self.assertIn("anchor_truncated", self.codes(report))
        # The seal of the last Stop still vouches for what is left.
        self.assertEqual(report.anchor.sealed_events, len(lines) - 1)

    def test_replaced_tail_is_rewritten(self):
        self.session()
        self.edit(lambda events: events[:-1] + [dict(events[-1], data={"reason": "other"})])
        self.assertEqual(self.validate().anchor.state, "rewritten")

    def test_resumed_session_is_extended_until_its_next_seal(self):
        self.session()
        sealed = len(self.events())
        self.hook("session-start", source="resume")
        self.hook("user-prompt", prompt="more")
        report = self.validate(allow_active=True, require_anchor=True)
        self.assertEqual((report.anchor.state, report.anchor.sealed_events), ("extended", sealed))
        self.assertEqual(self.codes(report) & {"anchor_extended"}, set())
        self.assertIn("anchor_extended", self.codes(self.validate(require_anchor=True)))
        self.assertNotIn("anchor_extended", self.codes(self.validate()))
        self.hook("session-end")
        self.assertEqual(self.validate().anchor.state, "anchored")

    def test_deleted_seals_fail_only_when_required(self):
        self.session()
        self.anchors.unlink()
        self.assertEqual(self.validate().status, "valid")
        report = self.validate(require_anchor=True)
        self.assertEqual((report.status, report.anchor.state), ("invalid", "unanchored"))
        self.assertIn("anchor_missing", self.codes(report))

    def test_seals_of_another_session_do_not_count(self):
        self.session("fedcba9876543210")
        self.configure({})
        self.session()
        self.assertEqual(self.validate().anchor.state, "unanchored")

    def test_seal_written_while_validate_reads_is_not_a_deletion(self):
        self.hook("session-start", source="startup")
        self.turn()
        from agent_trace import validation

        read = validation._read_trace_files

        def read_then_append(root):
            result = read(root)
            self.turn("second")
            return result

        with patch.object(validation, "_read_trace_files", read_then_append):
            self.assertEqual(self.validate().anchor.state, "anchored")

    def test_moved_store_is_still_checked(self):
        self.session()
        moved = self.root / "moved"
        shutil.move(self.store_dir, moved)
        self.assertEqual(self.validate(moved / SESSION).anchor.state, "anchored")
        path = moved / SESSION / "events.ndjson"
        events = [json.loads(line) for line in path.read_bytes().splitlines()]
        _pass_the_test(events)
        path.write_bytes(_relink(events))
        self.assertEqual(self.validate(moved / SESSION).anchor.state, "rewritten")

    def test_one_session_id_in_two_stores(self):
        self.session()
        other = self.root / "other" / ".agent-traces"
        with patch.dict(os.environ, {"AGENT_TRACE_DIR": str(other)}):
            self.hook("session-start", source="startup")
            self.turn("another run")
            self.turn("and another")
        self.assertEqual(self.validate().anchor.state, "anchored")
        self.assertEqual(self.validate(other / SESSION).anchor.state, "anchored")

    def test_cli(self):
        self.session()

        def run(*args):
            out = io.StringIO()
            parsed = build_parser().parse_args(
                ["--trace-dir", str(self.store_dir), "validate", SESSION, *args]
            )
            with contextlib.redirect_stdout(out):
                return cmd_validate(parsed), out.getvalue()

        code, text = run("--require-anchor")
        count = len(self.events())
        self.assertEqual(code, 0)
        self.assertIn(f"Anchor: anchored ({count} of {count} events match a seal)", text)
        code, text = run("--format", "json")
        self.assertEqual(json.loads(text)["anchor"]["state"], "anchored")
        self.anchors.unlink()
        self.assertEqual(run()[0], 0)
        self.assertNotIn("Anchor:", run()[1])
        self.assertEqual(run("--require-anchor")[0], 1)

    def test_report_has_no_anchor_when_it_was_not_checked(self):
        self.session()
        self.assertNotIn("anchor", self.validate(use_anchors=False).to_dict())
        self.assertIn("anchor", self.validate().to_dict())
        self.events_path.write_bytes(b"not json\n")
        report = self.validate(require_anchor=True)
        self.assertEqual(report.status, "invalid")
        self.assertNotIn("anchor", report.to_dict())

    def test_corpus_does_not_read_anchors(self):
        with patch("agent_trace.validation.load_session_seals", side_effect=AssertionError), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cmd_validate(SimpleNamespace(corpus=True, format="text")), 0)


class TestTenantTag(SealCase):
    def tag(self):
        TraceStore(self.store_dir).tag_session(SESSION, "acme")

    def test_tag_writes_a_new_seal(self):
        self.session()
        before = self.seals()[-1]
        self.tag()
        seal = self.seals()[-1]
        self.assertEqual(
            (seal["reason"], seal["replaces_root_hash"]), ("tenant_tag", before["root_hash"])
        )
        self.assertEqual(self.validate().anchor.state, "anchored")
        self.edit(_pass_the_test)
        self.assertEqual(self.validate().anchor.state, "rewritten")

    def test_tag_does_not_clear_an_edit(self):
        self.session()
        count = len(self.seals())
        self.edit(_pass_the_test)
        self.tag()
        self.assertEqual(len(self.seals()), count)
        self.assertEqual(self.validate().anchor.state, "rewritten")

    def test_tag_does_not_clear_a_broken_chain(self):
        # Tagging rebuilds the links, so the chain itself no longer shows the edit.
        self.session()
        self.events_path.write_bytes(self.events_path.read_bytes().replace(b"1 failed", b"4 passed"))
        self.tag()
        report = self.validate()
        self.assertEqual((report.hash_chain["state"], report.anchor.state), ("unanchored", "rewritten"))

    def test_unsealed_session_gets_no_seal(self):
        self.configure({})
        self.session()
        self.tag()
        self.assertFalse(self.anchors.exists())

    def test_sealed_session_is_resealed_after_sealing_is_turned_off(self):
        self.session()
        self.configure({})
        self.tag()
        self.assertEqual(self.validate().anchor.state, "anchored")

    def test_tag_goes_on_when_the_seal_cannot_be_written(self):
        self.session()
        errors = io.StringIO()
        with patch.object(seal_module, "_append", side_effect=OSError("disk full")), \
                contextlib.redirect_stderr(errors):
            self.tag()
        self.assertIn("no new seal", errors.getvalue())
        self.assertEqual(TraceStore(self.store_dir).load_meta(SESSION).tenant_id, "acme")

    def _tag_failing_at(self, name, error):
        write = store_module._write_atomic

        def fail(path, *args, **kwargs):
            if Path(path).name == name:
                raise error
            return write(path, *args, **kwargs)

        with patch.object(store_module, "_write_atomic", fail), self.assertRaises(type(error)):
            self.tag()

    def test_rolled_back_tag_still_matches(self):
        self.session()
        before = self.events_path.read_bytes()
        self._tag_failing_at("meta.json", OSError("disk full"))
        self.assertEqual(self.events_path.read_bytes(), before)
        self.assertEqual(self.validate().anchor.state, "anchored")
        self.tag()
        self.assertEqual(self.validate().anchor.state, "anchored")

    def test_interrupted_tag_still_matches_once_recovered(self):
        # KeyboardInterrupt skips the rollback, as a killed process does.
        for name in ("events.ndjson", "meta.json"):
            with self.subTest(name):
                shutil.rmtree(self.root / "state", ignore_errors=True)
                shutil.rmtree(self.store_dir, ignore_errors=True)
                self.session()
                self._tag_failing_at(name, KeyboardInterrupt())
                self.assertEqual(TraceStore(self.store_dir).load_meta(SESSION).tenant_id, "acme")
                self.assertEqual(self.validate().anchor.state, "anchored")

    def test_planted_journal_does_not_clear_an_edit(self):
        self.session()
        self.edit(_pass_the_test)
        journal = self.store_dir / ".tenant-journal"
        journal.mkdir()
        (journal / "tag-planted.json").write_text(json.dumps({
            "operation": "tag_session", "operation_id": "planted", "session_id": SESSION,
            "tenant_id": "acme", "phase": "intent", "previous_terminal_hash": "",
        }), encoding="utf-8")
        self.hook("session-start", source="resume")
        self.assertEqual(TraceStore(self.store_dir).load_meta(SESSION).tenant_id, "acme")
        self.assertEqual(self.validate().anchor.state, "rewritten")


if __name__ == "__main__":
    unittest.main()
