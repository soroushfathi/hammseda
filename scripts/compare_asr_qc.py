#!/usr/bin/env python3
"""Compare offline ASR reading decisions with Hammseda's human QC export."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if __package__:
    from .evaluate_asr import check_output, fingerprint, ratio, read_object, report_clip_ids, validate_run, write_report
else:
    from evaluate_asr import check_output, fingerprint, ratio, read_object, report_clip_ids, validate_run, write_report

QC_LABELS = ("yes", "no", "disagreement", "needs_reviewer", "pending")


def read_labels(path: Path) -> dict[str, str]:
    labels = {}
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{location}: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a QC export object")
            recording_id = row.get("id")
            if not isinstance(recording_id, str) or not recording_id.strip():
                raise ValueError(f"{location}: expected a non-blank recording id")
            if recording_id in labels:
                raise ValueError(f"{location}: duplicate recording id {recording_id!r}")
            label = row.get("reading_correct")
            if label not in QC_LABELS:
                raise ValueError(f"{location}: unknown reading_correct label {label!r}")
            labels[recording_id] = label
    return labels


def counts(row: dict, keys: tuple[str, ...]) -> tuple[int, ...]:
    values = tuple(row.get(key) for key in keys)
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError(f"expected non-negative integer counts for {', '.join(keys)}")
    return values


def clip_scores(clip: dict) -> tuple[float | None, float | None, bool]:
    try:
        errors, terms = clip.get("word_errors"), clip.get("english_terms")
        if not isinstance(errors, dict) or not isinstance(terms, dict):
            raise ValueError("expected word_errors and english_terms objects")
        (reference_words,) = counts(clip, ("reference_words",))
        substitutions, deletions, insertions = counts(errors, ("substitutions", "deletions", "insertions"))
        matched, reference_terms, predicted_terms = counts(terms, ("matched", "reference", "predicted"))
        if substitutions + deletions > reference_words or matched > min(reference_terms, predicted_terms):
            raise ValueError("inconsistent word or term counts")
    except ValueError as error:
        raise ValueError(f"ASR clip {clip['id']!r}: {error}") from error
    word_accuracy = ratio(reference_words - substitutions - deletions - insertions, reference_words)
    english_recall = ratio(matched, reference_terms)
    has_prediction_words = reference_words - deletions + insertions > 0
    return word_accuracy, english_recall, has_prediction_words


def summarize_rule(by_label: dict[str, Counter]) -> dict:
    correct_accepted = by_label["yes"]["accept"]
    incorrect_accepted = by_label["no"]["accept"]
    correct_review = by_label["yes"]["review"]
    incorrect_review = by_label["no"]["review"]
    accepted = correct_accepted + incorrect_accepted
    decided = accepted + correct_review + incorrect_review
    return {
        "decisions_by_qc_label": {
            label: {"accept": by_label[label]["accept"], "review": by_label[label]["review"]}
            for label in QC_LABELS
        },
        "human_agreement_counts": {
            "correct_accepted": correct_accepted,
            "incorrect_accepted": incorrect_accepted,
            "correct_sent_to_review": correct_review,
            "incorrect_sent_to_review": incorrect_review,
        },
        "auto_accept_rate_on_decided": ratio(accepted, decided),
        "incorrect_share_of_auto_accepted": ratio(incorrect_accepted, accepted),
        "share_of_incorrect_auto_accepted": ratio(incorrect_accepted, incorrect_accepted + incorrect_review),
    }


def compare_qc(report: dict, labels: dict[str, str], min_word_accuracy: float = 0.8,
               min_english_recall: float = 1.0, per_clip: bool = False) -> dict:
    validate_run(report, "ASR report")
    clip_ids = report_clip_ids(report)
    if clip_ids is None:
        raise ValueError("ASR report needs valid per-clip scores; regenerate it with --per-clip")

    label_totals = Counter(labels.values())
    matched_totals = Counter(labels[clip_id] for clip_id in clip_ids & labels.keys())
    by_word_accuracy = {label: Counter() for label in QC_LABELS}
    by_english_retention = {label: Counter() for label in QC_LABELS}
    details = []
    for clip in sorted(report["per_clip"], key=lambda row: row["id"]):
        clip_id = clip["id"]
        label = labels.get(clip_id)
        word_accuracy, english_recall, has_prediction_words = clip_scores(clip)
        passes_words = has_prediction_words and word_accuracy is not None and word_accuracy >= min_word_accuracy
        passes_english = english_recall is None or english_recall >= min_english_recall
        word_decision = "accept" if passes_words else "review"
        english_decision = "accept" if passes_words and passes_english else "review"
        if label is not None:
            by_word_accuracy[label][word_decision] += 1
            by_english_retention[label][english_decision] += 1
        if per_clip:
            details.append({
                "id": clip_id, "reading_correct": label,
                "word_accuracy": word_accuracy, "english_recall": english_recall,
                "word_accuracy_decision": word_decision, "english_retention_decision": english_decision,
            })

    result = {
        "report_type": "qc_comparison",
        "report_version": 1,
        "asr_run": {key: report[key] for key in ("model", "decoding_settings", "scorer", "input") if key in report},
        "qc_labels_sha256": fingerprint(labels),
        "coverage": {
            "asr_clips": report["clips"],
            "qc_rows": len(labels),
            "matched": sum(matched_totals.values()),
            "asr_without_qc": len(clip_ids - labels.keys()),
            "qc_without_asr": len(labels.keys() - clip_ids),
            "matched_with_decided_labels": matched_totals["yes"] + matched_totals["no"],
            "qc_label_counts": {label: label_totals[label] for label in QC_LABELS},
            "matched_qc_label_counts": {label: matched_totals[label] for label in QC_LABELS},
        },
        "rules": {
            "word_accuracy": {
                "min_word_accuracy": min_word_accuracy,
                **summarize_rule(by_word_accuracy),
            },
            "english_retention": {
                "min_word_accuracy": min_word_accuracy,
                "min_english_recall": min_english_recall,
                **summarize_rule(by_english_retention),
            },
        },
    }
    if per_clip:
        result["per_clip"] = details
    return result


def threshold(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a number from 0 to 1") from error
    if not 0 <= parsed <= 1:
        raise argparse.ArgumentTypeError("expected a number from 0 to 1")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="Evaluation report with per-clip scores")
    parser.add_argument("--qc-export", type=Path, required=True, help="JSONL from app.qc_admin export")
    parser.add_argument("--min-word-accuracy", type=threshold, default=0.8, help="Inclusive cutoff (default: 0.8)")
    parser.add_argument("--min-english-recall", type=threshold, default=1.0, help="Inclusive cutoff (default: 1.0)")
    parser.add_argument("--per-clip", action="store_true", help="Include recording IDs and individual decisions")
    parser.add_argument("--output", type=Path, help="Save JSON to this file (default: stdout)")
    args = parser.parse_args(argv)
    try:
        check_output(args.output, args.report, args.qc_export)
        result = compare_qc(
            read_object(args.report), read_labels(args.qc_export),
            args.min_word_accuracy, args.min_english_recall, args.per_clip,
        )
        write_report(result, args.output)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
