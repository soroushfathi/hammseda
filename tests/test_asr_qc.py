import json
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from app.db import connect
from scripts.compare_asr_qc import compare_qc, read_labels
from scripts.evaluate_asr import evaluation_report
from .support import record_clip

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "compare_asr_qc.py"


def asr_report(clips, per_clip=True):
    return evaluation_report(clips, None, per_clip, "test-model", None)


def test_qc_comparison_counts_agreement_only_on_matched_decided_labels():
    reference = "این API هر روز کارمیکند"
    report = asr_report([
        ("correct", "همه چیز خوب است", "همه چیز خوب است"),
        ("incorrect", reference, "این هر روز کارمیکند"),
        ("correct-review", reference, ""),
        ("incorrect-review", reference, "سلام"),
        ("conflict", reference, reference),
        ("unsure", reference, ""),
        ("waiting", reference, reference),
        ("asr-only", reference, reference),
    ])
    labels = {
        "qc-only": "yes", "waiting": "pending", "incorrect-review": "no",
        "correct-review": "yes", "unsure": "needs_reviewer",
        "incorrect": "no", "conflict": "disagreement", "correct": "yes",
    }
    comparison = compare_qc(report, labels, per_clip=True)
    assert comparison["coverage"] == {
        "asr_clips": 8, "qc_rows": 8, "matched": 7,
        "asr_without_qc": 1, "qc_without_asr": 1, "matched_with_decided_labels": 4,
        "qc_label_counts": {"yes": 3, "no": 2, "disagreement": 1, "needs_reviewer": 1, "pending": 1},
        "matched_qc_label_counts": {"yes": 2, "no": 2, "disagreement": 1, "needs_reviewer": 1, "pending": 1},
    }
    baseline = comparison["rules"]["word_accuracy"]
    gated = comparison["rules"]["english_retention"]
    assert baseline["human_agreement_counts"] == {
        "correct_accepted": 1, "incorrect_accepted": 1,
        "correct_sent_to_review": 1, "incorrect_sent_to_review": 1,
    }
    assert baseline["auto_accept_rate_on_decided"] == 0.5
    assert baseline["incorrect_share_of_auto_accepted"] == 0.5
    assert baseline["share_of_incorrect_auto_accepted"] == 0.5
    assert gated["human_agreement_counts"]["incorrect_accepted"] == 0
    assert gated["human_agreement_counts"]["incorrect_sent_to_review"] == 2
    assert gated["auto_accept_rate_on_decided"] == 0.25
    assert gated["decisions_by_qc_label"]["disagreement"] == {"accept": 1, "review": 0}
    assert gated["decisions_by_qc_label"]["needs_reviewer"] == {"accept": 0, "review": 1}
    assert gated["decisions_by_qc_label"]["pending"] == {"accept": 1, "review": 0}
    clips = {clip["id"]: clip for clip in comparison["per_clip"]}
    assert clips["asr-only"]["reading_correct"] is None
    assert clips["incorrect"]["word_accuracy"] == 0.8
    assert clips["incorrect"]["word_accuracy_decision"] == "accept"
    assert clips["incorrect"]["english_retention_decision"] == "review"
    assert clips["correct"]["english_recall"] is None
    assert clips["correct"]["english_retention_decision"] == "accept"


def test_no_decided_matches_preserve_coverage_and_report_undefined_rates():
    report = asr_report([("only", "API", "API")])
    comparison = compare_qc(report, {"other": "no", "only": "pending"})
    assert "per_clip" not in comparison
    assert comparison["coverage"]["matched_with_decided_labels"] == 0
    assert comparison["coverage"]["matched_qc_label_counts"]["pending"] == 1
    for rule in comparison["rules"].values():
        assert rule["auto_accept_rate_on_decided"] is None
        assert rule["incorrect_share_of_auto_accepted"] is None
        assert rule["share_of_incorrect_auto_accepted"] is None


def test_no_words_route_to_review_even_at_zero_threshold():
    report = asr_report([("empty-prediction", "API", "؟"), ("empty-reference", "", "API")])
    result = compare_qc(report, {"empty-prediction": "no", "empty-reference": "yes"},
                        min_word_accuracy=0, min_english_recall=0)
    for rule in result["rules"].values():
        assert rule["human_agreement_counts"]["correct_sent_to_review"] == 1
        assert rule["human_agreement_counts"]["incorrect_sent_to_review"] == 1


def test_report_requires_valid_per_clip_data():
    clips = [("one", "API", "API")]
    with pytest.raises(ValueError, match="regenerate it with --per-clip"):
        compare_qc(asr_report(clips, per_clip=False), {})
    report = asr_report(clips)
    report["per_clip"][0]["id"] = "other"
    with pytest.raises(ValueError, match="regenerate it with --per-clip"):
        compare_qc(report, {})


@pytest.mark.parametrize(("data", "error"), [
    ('{"id":"one","reading_correct":"yes"}\n{"id":"one","reading_correct":"no"}', "duplicate recording id"),
    ('{"id":"one","reading_correct":"approved"}', "unknown reading_correct label"),
    ('{"id":" ","reading_correct":"pending"}', "expected a non-blank recording id"),
    ("{", "Expecting property name"),
])
def test_qc_export_validation(tmp_path, data, error):
    path = tmp_path / "qc.jsonl"
    path.write_text(data, encoding="utf-8-sig")
    with pytest.raises(ValueError, match=error):
        read_labels(path)


def test_cli_round_trip_with_qc_admin_export(client, tmp_path):
    approved_id = record_clip(client)
    pending_id = record_clip(client)
    data_dir = tmp_path / "var"
    with closing(connect(data_dir / "hamseda.sqlite3")) as db:
        for reviewer in ("first", "second"):
            db.execute("INSERT INTO qc_reviewers (username, password_hash) VALUES (?, '')", (reviewer,))
            db.execute("""
                INSERT INTO qc_tasks (reviewer, recording_id, token, answer, finished)
                VALUES (?, ?, ?, 'yes', 1)
            """, (reviewer, approved_id, reviewer))
        clips = [
            (row["id"], row["prompt_text"], row["prompt_text"])
            for row in db.execute("SELECT id, prompt_text FROM recordings")
        ]
    qc_export = tmp_path / "qc-reading.jsonl"
    with qc_export.open("wb") as stream:
        subprocess.run(
            [sys.executable, "-m", "app.qc_admin", "export"],
            cwd=ROOT, env={**os.environ, "HAMSEDA_DATA_DIR": str(data_dir)}, stdout=stream, check=True,
        )
    report_file = tmp_path / "asr.json"
    report_file.write_text(json.dumps(asr_report(clips)), encoding="utf-8")
    result_file = tmp_path / "comparison.json"
    args = [sys.executable, SCRIPT, "--report", report_file, "--qc-export", qc_export]
    subprocess.run([*args, "--output", result_file, "--per-clip", "--min-english-recall", "0.9"], check=True)
    result = json.loads(result_file.read_text(encoding="utf-8"))
    assert result["report_type"] == "qc_comparison"
    assert result["coverage"]["matched"] == 2
    assert result["coverage"]["matched_with_decided_labels"] == 1
    assert result["rules"]["english_retention"]["min_english_recall"] == 0.9
    assert result["rules"]["english_retention"]["human_agreement_counts"]["correct_accepted"] == 1
    assert {row["id"]: row["reading_correct"] for row in result["per_clip"]} == {
        approved_id: "yes", pending_id: "pending",
    }
    original = qc_export.read_bytes()
    error = subprocess.run([*args, "--output", qc_export], capture_output=True, text=True)
    assert error.returncode == 2
    assert qc_export.read_bytes() == original
