import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.evaluate_asr import compare_reports, evaluate, evaluation_report, read_aliases, words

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


def test_spacing_changes_word_boundaries_without_changing_cer():
    # Keep the canonical output auditable when the two metrics disagree.
    report = evaluate([("one", "این API‌ها را می‌فرستم", "این API ها را می فرستم")])
    assert report["wer"] == 1
    assert report["cer"] == 0
    assert report["english_terms"]["recall"] == 1


@pytest.mark.parametrize(("reference", "prediction", "precision", "recall"), [
    ("pull request ثبت شد", "pull command ثبت شد", 0.5, 0.5),
    ("این pipeline‌مون هر روز کار می‌کند", "این هر روز کار می‌کند", None, 0),
    ("همه چیز آماده است", "همه چیز API آماده است", 0, None),
    ("API و SDK آماده‌اند", "SDK و API آماده‌اند", 0.5, 0.5),
])
def test_english_token_retention(reference, prediction, precision, recall):
    report = evaluate([("one", reference, prediction)])
    assert report["english_terms"]["precision"] == precision
    assert report["english_terms"]["recall"] == recall


def test_aliases_apply_to_whole_aligned_words():
    report = evaluate(
        [("one", "pipeline‌مون آماده است", "پایپ‌لاین‌مون آماده است")],
        {"پایپلاین": "pipeline"},
    )
    assert report["word_errors"]["substitutions"] == 1
    assert report["english_terms"]["recall"] == 0
    assert report["candidate_transliteration_substitutions"] == 0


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
    assert report["report_type"] == "evaluation"
    assert report["report_version"] == 1
    assert report["scorer"]["normalization"] == "hammseda-v1"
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


def run_report(clips, *, aliases=None, per_clip=False):
    return evaluation_report(clips, aliases, per_clip, None, None)


def test_fingerprints_are_order_independent_and_distinguish_each_input_component():
    clips = [("a", "API", "API"), ("b", "سلام", "سالم")]
    original = run_report(clips)["input"]
    assert run_report(list(reversed(clips)))["input"] == original
    prediction_changed = run_report([("a", "API", "SDK"), clips[1]])["input"]
    assert prediction_changed["sha256"] != original["sha256"]
    assert prediction_changed["references_sha256"] == original["references_sha256"]
    reference_changed = run_report([("a", "API.", "API"), clips[1]])["input"]
    assert reference_changed["references_sha256"] != original["references_sha256"]
    assert reference_changed["clip_ids_sha256"] == original["clip_ids_sha256"]


def test_comparison_rejects_different_clip_ids_despite_equal_clip_counts():
    baseline = run_report([("one", "API", "API")], per_clip=True)
    candidate = run_report([("two", "API", "")], per_clip=True)
    with pytest.raises(ValueError, match="missing from candidate: 1 .*one.*missing from baseline: 1 .*two"):
        compare_reports(baseline, candidate)
    del candidate["per_clip"]
    with pytest.raises(ValueError, match="use --per-clip"):
        compare_reports(baseline, candidate)


def test_comparison_rejects_changed_reference_even_if_normalization_matches():
    baseline = run_report([("one", "API", "API")])
    candidate = run_report([("one", "API.", "API")])
    assert baseline["wer"] == candidate["wer"]
    with pytest.raises(ValueError, match="reference text differs"):
        compare_reports(baseline, candidate)


def test_comparison_rejects_incompatible_report_versions_and_scorer_policies():
    clips = [("one", "pipeline", "پایپ‌لاین")]
    baseline = run_report(clips)
    with pytest.raises(ValueError, match="versioned evaluation report"):
        compare_reports(baseline, evaluate(clips))
    with pytest.raises(ValueError, match="unsupported evaluation report version"):
        compare_reports(baseline, {**baseline, "report_version": 2})
    with pytest.raises(ValueError, match="scorer policies differ"):
        compare_reports(baseline, run_report(clips, aliases={"پایپلاین": "pipeline"}))


def test_cli_compares_scored_runs_with_reordered_rows_and_empty_predictions(tmp_path):
    reference = {"id": "one", "reference": "سلام API"}
    shared = {"id": "two", "reference": "سلام", "prediction": "سلام"}
    settings = tmp_path / "decoding.json"
    settings.write_text('{"beam_size":5}', encoding="utf-8")
    for label, rows in (
        ("baseline", [{**reference, "prediction": ""}, shared]),
        ("candidate", [shared, {**reference, "prediction": "سلام API"}]),
    ):
        source = tmp_path / f"{label}.jsonl"
        source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        subprocess.run(
            [sys.executable, SCRIPT, "--input", source, "--model", label,
             "--decoding-settings", settings, "--output", tmp_path / f"{label}.json"],
            check=True,
        )
    result = subprocess.run(
        [sys.executable, SCRIPT, "compare", "--baseline", tmp_path / "baseline.json",
         "--candidate", tmp_path / "candidate.json"],
        capture_output=True, check=True, text=True,
    )
    comparison = json.loads(result.stdout)
    assert comparison["report_version"] == 1
    assert comparison["report_type"] == "comparison"
    assert comparison["clips"] == 2
    assert comparison["baseline"]["model"] == "baseline"
    assert comparison["baseline"]["decoding_settings"] == {"beam_size": 5}
    assert comparison["metrics"]["wer"]["delta"] == pytest.approx(-2 / 3)
    assert comparison["metrics"]["english_precision"]["delta"] is None
    assert comparison["metrics"]["english_recall"]["delta"] == 1
    assert comparison["metrics"]["empty_predictions"] == {"baseline": 1, "candidate": 0, "delta": -1}
