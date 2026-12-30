import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.evaluate_asr import evaluate, read_aliases, words

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_asr.py"


def test_persian_normalization_and_english_compounds():
    assert words("\ufeffيِك، API\u200cها؟ Fine-Tune / P2P ۱۲٣") == [
        "یک", "apiها", "fine-tune", "p2p", "123",
    ]
    assert words("می‌شود") == words("میشود")
    assert words("را") != words("رو")
    assert words("API‌ها") != words("API")


def test_corpus_rates_use_total_errors_and_total_reference_length():
    report = evaluate([
        ("one", "API", "CPU"),
        ("two", "این API درست است", "این API درست است"),
    ])
    assert report["wer"] == pytest.approx(1 / 5)
    assert report["cer"] == pytest.approx(2 / 16)
    assert report["sentence_accuracy"] == 0.5
    assert report["word_errors"] == {"substitutions": 1, "deletions": 0, "insertions": 0}
    assert report["english_terms"] == {
        "matched": 1, "reference": 2, "predicted": 2,
        "precision": 0.5, "recall": 0.5, "f1": 0.5,
    }


def test_english_terms_count_repetitions_and_order():
    report = evaluate([("one", "API PR API CI", "PR API PR SDK")])
    assert report["english_terms"]["matched"] == 2
    assert report["english_terms"]["f1"] == 0.5


def test_english_suffix_is_part_of_word_but_not_part_of_term():
    report = evaluate([("one", "API‌ها", "API")])
    assert report["wer"] == 1
    assert report["english_terms"]["recall"] == 1


def test_empty_reference_counts_insertions_and_undefined_denominators():
    report = evaluate([("one", "", "API PR")])
    assert report["word_errors"]["insertions"] == 2
    assert report["character_errors"] == 5
    assert report["wer"] is None
    assert report["cer"] is None
    assert report["english_terms"]["precision"] == 0
    assert report["english_terms"]["recall"] is None
    assert report["english_terms"]["f1"] == 0
    assert evaluate([("two", "سلام", "سلام")])["english_terms"]["f1"] is None


def test_wer_can_exceed_one():
    report = evaluate([("one", "API", "API API API")])
    assert report["wer"] == 2
    assert report["english_terms"]["precision"] == pytest.approx(1 / 3)


def test_transliteration_diagnostic_preserves_primary_score(tmp_path):
    path = tmp_path / "aliases.json"
    path.write_text('{"پایپ‌لاین":"Pipeline"}', encoding="utf-8")
    clips = [("one", "این pipeline است", "این پایپلاین است"),
             ("two", "این pipeline است", "این پایتون است"),
             ("three", "این pipeline است", "این است")]
    report = evaluate(clips, read_aliases(path), per_clip=True)
    assert report.pop("candidate_transliteration_substitutions") == 1
    assert [clip["candidate_transliteration_substitutions"] for clip in report.pop("per_clip")] == [1, 0, 0]
    assert report == evaluate(clips)


def test_cli_writes_report_and_preserves_input(tmp_path):
    source = tmp_path / "clips.jsonl"
    original = json.dumps({"id": "run-1", "reference": "سلام API", "prediction": "سلام"})
    source.write_text(original, encoding="utf-8-sig")
    output = tmp_path / "report.json"
    subprocess.run([sys.executable, SCRIPT, "--input", source, "--output", output, "--per-clip"], check=True)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["wer"] == 0.5
    assert report["per_clip"][0]["id"] == "run-1"
    result = subprocess.run(
        [sys.executable, SCRIPT, "--input", source, "--output", source], capture_output=True,
    )
    assert result.returncode == 2
    assert source.read_text(encoding="utf-8-sig") == original


@pytest.mark.parametrize(("content", "error"), [
    ("", "No clips"),
    ('{"id":"one","reference":"API"}', "id, reference and prediction"),
    ('{"id":"one","reference":"API","prediction":null}', "id, reference and prediction"),
    ("[]", "id, reference and prediction"),
    ("{", "Expecting property name"),
    ('{"id":"one","reference":"API","prediction":""}\n' * 2, "duplicate clip id"),
])
def test_cli_rejects_bad_input_without_replacing_report(tmp_path, content, error):
    source = tmp_path / "clips.jsonl"
    source.write_text(content, encoding="utf-8")
    output = tmp_path / "report.json"
    output.write_text("previous report", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, SCRIPT, "--input", source, "--output", output], capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert error in result.stderr
    assert output.read_text(encoding="utf-8") == "previous report"
