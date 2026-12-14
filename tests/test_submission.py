"""Guard the handoff against mixed vintages, stale fits and accidental overwrites."""

import hashlib
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import submission


def test_stage_reuses_verified_data_and_never_replaces_other_bytes(tmp_path):
    source = tmp_path / "original"
    source.write_bytes(b"pinned")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "ingested" / "observations.parquet"
    submission.stage(source, destination, digest)
    submission.stage(source, destination, digest)
    destination.write_bytes(b"other")
    with pytest.raises(SystemExit, match="mismatch"):
        submission.stage(source, destination, digest)
    assert destination.read_bytes() == b"other"


def test_bad_vintage_stops_before_copy(tmp_path):
    wrong = tmp_path / "wrong"
    wrong.write_bytes(b"changed")
    with pytest.raises(SystemExit, match="mismatch"):
        submission.stage(wrong, tmp_path / "output", "0" * 64)
    assert not (tmp_path / "output").exists()


def test_refit_rejects_even_an_empty_output_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(submission, "ROOT", tmp_path)
    (tmp_path / submission.BUNDLE).mkdir(parents=True)
    with pytest.raises(SystemExit, match="Refusing to resume"):
        submission.core_run("refit", tmp_path, tmp_path / "audit", {})


def test_cache_check_reports_missing_case_payload(tmp_path):
    with pytest.raises(SystemExit, match="h3_credit1"):
        submission.check_cache(tmp_path, {"h3_credit1/complete.json": "0" * 64})


def test_core_pins_match_verified_environment():
    assert (submission.ROOT / "requirements.txt").read_text() == (
        submission.CORE / "environment.txt"
    ).read_text()
