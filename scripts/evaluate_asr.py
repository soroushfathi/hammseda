#!/usr/bin/env python3
"""Evaluate Persian–English ASR transcripts from a UTF-8 JSONL file."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

REPORT_VERSION = 1
SCORER_VERSION = 1
NORMALIZATION_POLICY = "hammseda-v1"

PERSIAN_FOLD = str.maketrans(
    "يكى٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "یکی01234567890123456789",
    "\u200c\u200d\u0640",
)
ENGLISH_TERM = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")
LATIN_HYPHEN = re.compile(r"(?<=[a-z0-9])-(?=[a-z0-9])")


def words(text: str) -> list[str]:
    """Keep lexical content and ignore casing, punctuation and join controls."""
    text = unicodedata.normalize("NFC", text).translate(PERSIAN_FOLD).lower()
    hyphens = {match.start() for match in LATIN_HYPHEN.finditer(text)}
    cleaned = []
    for index, character in enumerate(text):
        category = unicodedata.category(character)
        if category.startswith(("L", "N")) or index in hyphens:
            cleaned.append(character)
        elif not category.startswith("M") and category != "Cf":
            cleaned.append(" ")
    return "".join(cleaned).split()


def english_terms(tokens: Sequence[str]) -> list[str]:
    return [term for token in tokens for term in ENGLISH_TERM.findall(token)]


def edit_rows(reference: Sequence[str], prediction: Sequence[str]) -> Iterator[list[int]]:
    previous = list(range(len(prediction) + 1))
    yield previous
    for index, expected in enumerate(reference, 1):
        row = [index]
        for column, actual in enumerate(prediction, 1):
            row.append(min(
                previous[column] + 1,
                row[-1] + 1,
                previous[column - 1] + (expected != actual),
            ))
        yield row
        previous = row


def edit_distance(reference: Sequence[str], prediction: Sequence[str]) -> int:
    # Keep the rolling row as short as possible.
    if len(prediction) > len(reference):
        reference, prediction = prediction, reference
    for row in edit_rows(reference, prediction):
        distance = row[-1]
    return distance


def word_errors(reference: list[str], prediction: list[str], aliases: dict[str, str]) -> Counter:
    """Backtrace one minimum-edit alignment, giving exact matches priority."""
    rows = list(edit_rows(reference, prediction))
    i, j = len(reference), len(prediction)
    counts = Counter(substitutions=0, deletions=0, insertions=0, transliterations=0)
    while i or j:
        if i and j and reference[i - 1] == prediction[j - 1]:
            i, j = i - 1, j - 1
        elif i and j and rows[i][j] == rows[i - 1][j - 1] + 1:
            counts["substitutions"] += 1
            if aliases.get(prediction[j - 1]) == reference[i - 1]:
                counts["transliterations"] += 1
            i, j = i - 1, j - 1
        elif i and rows[i][j] == rows[i - 1][j] + 1:
            counts["deletions"] += 1
            i -= 1
        else:
            counts["insertions"] += 1
            j -= 1
    return counts


def ordered_matches(reference: list[str], prediction: list[str]) -> int:
    """Count the longest common subsequence of English terms."""
    if len(prediction) > len(reference):
        reference, prediction = prediction, reference
    previous = [0] * (len(prediction) + 1)
    for expected in reference:
        row = [0]
        for column, actual in enumerate(prediction, 1):
            if expected == actual:
                row.append(previous[column - 1] + 1)
            else:
                row.append(max(previous[column], row[-1]))
        previous = row
    return previous[-1]


def score(reference: str, prediction: str, aliases: dict[str, str]) -> Counter:
    expected, actual = words(reference), words(prediction)
    expected_characters, actual_characters = "".join(expected), "".join(actual)
    expected_terms, actual_terms = english_terms(expected), english_terms(actual)
    counts = word_errors(expected, actual, aliases)
    counts.update({
        "clips": 1,
        "empty_predictions": int(not prediction.strip()),
        "exact_matches": int(expected == actual),
        "reference_words": len(expected),
        "reference_characters": len(expected_characters),
        "character_errors": edit_distance(expected_characters, actual_characters),
        "reference_english_terms": len(expected_terms),
        "predicted_english_terms": len(actual_terms),
        "matched_english_terms": ordered_matches(expected_terms, actual_terms),
    })
    return counts


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize(counts: Counter, show_transliterations: bool) -> dict:
    errors = counts["substitutions"] + counts["deletions"] + counts["insertions"]
    matched = counts["matched_english_terms"]
    report = {
        "clips": counts["clips"],
        "empty_predictions": counts["empty_predictions"],
        "sentence_accuracy": ratio(counts["exact_matches"], counts["clips"]),
        "word_errors": {
            "substitutions": counts["substitutions"],
            "deletions": counts["deletions"],
            "insertions": counts["insertions"],
        },
        "reference_words": counts["reference_words"],
        "wer": ratio(errors, counts["reference_words"]),
        "reference_characters": counts["reference_characters"],
        "character_errors": counts["character_errors"],
        "cer": ratio(counts["character_errors"], counts["reference_characters"]),
        "english_terms": {
            "matched": matched,
            "reference": counts["reference_english_terms"],
            "predicted": counts["predicted_english_terms"],
            "precision": ratio(matched, counts["predicted_english_terms"]),
            "recall": ratio(matched, counts["reference_english_terms"]),
            "f1": ratio(2 * matched, counts["reference_english_terms"] + counts["predicted_english_terms"]),
        },
    }
    if show_transliterations:
        report["candidate_transliteration_substitutions"] = counts["transliterations"]
    return report


def read_clips(path: Path) -> Iterator[tuple[str, str, str]]:
    seen = set()
    with path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{location}: {error.msg}") from error
            fields = ("id", "reference", "prediction")
            if not isinstance(item, dict) or any(not isinstance(item.get(key), str) for key in fields):
                raise ValueError(f"{location}: expected string id, reference and prediction")
            clip_id = item["id"]
            if not clip_id.strip() or clip_id in seen:
                raise ValueError(f"{location}: blank or duplicate clip id {clip_id!r}")
            seen.add(clip_id)
            yield clip_id, item["reference"], item["prediction"]


def read_aliases(path: Path) -> dict[str, str]:
    """Read Persian spellings mapped to their expected single Latin term."""
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected an object mapping Persian spellings to Latin terms")
    aliases = {}
    for source, target in raw.items():
        spelling = words(source)
        term = words(target) if isinstance(target, str) else []
        if (len(spelling) != 1 or english_terms(spelling)
                or not any("ARABIC LETTER" in unicodedata.name(ch, "") for ch in spelling[0])
                or len(term) != 1 or not ENGLISH_TERM.fullmatch(term[0])):
            raise ValueError(f"{path}: expected a single Persian token and a single Latin term for {source!r}")
        if spelling[0] in aliases and aliases[spelling[0]] != term[0]:
            raise ValueError(f"{path}: conflicting aliases for {source!r}")
        aliases[spelling[0]] = term[0]
    return aliases


def evaluate(clips: Iterable[tuple[str, str, str]], aliases: dict[str, str] | None = None,
             per_clip: bool = False) -> dict:
    total = Counter()
    details = []
    for clip_id, reference, prediction in clips:
        counts = score(reference, prediction, aliases or {})
        total.update(counts)
        if per_clip:
            details.append({"id": clip_id, **summarize(counts, aliases is not None)})
    if not total["clips"]:
        raise ValueError("No clips to evaluate")
    report = summarize(total, aliases is not None)
    if per_clip:
        report["per_clip"] = details
    return report


def fingerprint(value: object) -> str:
    canonical = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def evaluation_report(clips: list[tuple[str, str, str]], aliases: dict[str, str] | None,
                      per_clip: bool, model: str | None, decoding_settings: dict | None) -> dict:
    scores = evaluate(clips, aliases, per_clip)
    ordered = sorted(clips)
    return {
        "report_version": REPORT_VERSION,
        "report_type": "evaluation",
        "scorer": {
            "version": SCORER_VERSION,
            "normalization": NORMALIZATION_POLICY,
            "unicode_version": unicodedata.unidata_version,
            "aliases_sha256": fingerprint(aliases) if aliases is not None else None,
        },
        "input": {
            "clip_ids_sha256": fingerprint([clip_id for clip_id, _, _ in ordered]),
            "references_sha256": fingerprint([(clip_id, reference) for clip_id, reference, _ in ordered]),
            "sha256": fingerprint(ordered),
        },
        "model": model,
        "decoding_settings": decoding_settings,
        **scores,
    }


def read_object(path: Path) -> dict:
    try:
        content = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}:{error.lineno}: {error.msg}") from error
    if not isinstance(content, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return content


def validate_run(report: dict, label: str) -> None:
    if report.get("report_type") != "evaluation" or type(report.get("report_version")) is not int:
        raise ValueError(f"{label}: expected a versioned evaluation report")
    if report["report_version"] != REPORT_VERSION:
        raise ValueError(f"{label}: unsupported evaluation report version {report['report_version']}")
    inputs = report.get("input")
    if not isinstance(inputs, dict) or any(
        not isinstance(inputs.get(key), str) or not re.fullmatch(r"[a-f0-9]{64}", inputs[key])
        for key in ("clip_ids_sha256", "references_sha256", "sha256")
    ):
        raise ValueError(f"{label}: missing or invalid input fingerprints")
    if not isinstance(report.get("scorer"), dict) or not {
        "version", "normalization", "unicode_version", "aliases_sha256",
    }.issubset(report["scorer"]):
        raise ValueError(f"{label}: missing scorer information")
    if type(report.get("clips")) is not int or report["clips"] < 1:
        raise ValueError(f"{label}: invalid clip count")
    empty = report.get("empty_predictions")
    if type(empty) is not int or not 0 <= empty <= report["clips"]:
        raise ValueError(f"{label}: invalid empty prediction count")


def report_clip_ids(report: dict) -> set[str] | None:
    details = report.get("per_clip")
    if not isinstance(details, list):
        return None
    if any(not isinstance(clip, dict) or not isinstance(clip.get("id"), str) for clip in details):
        return None
    ids = {clip["id"] for clip in details}
    if len(ids) == len(details) == report["clips"] and fingerprint(sorted(ids)) == report["input"]["clip_ids_sha256"]:
        return ids
    return None


def clip_mismatch(baseline: dict, candidate: dict) -> str:
    message = f"clip IDs differ (baseline: {baseline['clips']}, candidate: {candidate['clips']})"
    baseline_ids, candidate_ids = report_clip_ids(baseline), report_clip_ids(candidate)
    if baseline_ids is None or candidate_ids is None:
        return message + "; use --per-clip when scoring both runs to list missing clip IDs"
    for label, missing in (("candidate", baseline_ids - candidate_ids), ("baseline", candidate_ids - baseline_ids)):
        if missing:
            examples = ", ".join(ascii(clip_id) for clip_id in sorted(missing)[:5])
            message += f"; missing from {label}: {len(missing)} ({examples})"
    return message


def comparison_metrics(report: dict, label: str) -> dict:
    terms = report.get("english_terms")
    if not isinstance(terms, dict) or not {"precision", "recall", "f1"}.issubset(terms):
        raise ValueError(f"{label}: missing English-term metrics")
    if not {"wer", "cer", "sentence_accuracy"}.issubset(report):
        raise ValueError(f"{label}: missing corpus metrics")
    metrics = {key: report[key] for key in ("wer", "cer", "sentence_accuracy", "empty_predictions")}
    metrics.update({f"english_{key}": terms[key] for key in ("precision", "recall", "f1")})
    for key, value in metrics.items():
        if value is not None and (
            type(value) not in (int, float) or (isinstance(value, float) and not math.isfinite(value))
        ):
            raise ValueError(f"{label}: invalid {key}")
    return metrics


def compare_reports(baseline: dict, candidate: dict) -> dict:
    validate_run(baseline, "baseline")
    validate_run(candidate, "candidate")
    if (baseline["clips"] != candidate["clips"]
            or baseline["input"]["clip_ids_sha256"] != candidate["input"]["clip_ids_sha256"]):
        raise ValueError(clip_mismatch(baseline, candidate))
    if baseline["input"]["references_sha256"] != candidate["input"]["references_sha256"]:
        raise ValueError("reference text differs for the same clip IDs")
    if baseline["scorer"] != candidate["scorer"]:
        raise ValueError("scorer policies differ; score both runs with the same evaluator and aliases")
    baseline_metrics = comparison_metrics(baseline, "baseline")
    candidate_metrics = comparison_metrics(candidate, "candidate")
    changes = {}
    for key, before in baseline_metrics.items():
        after = candidate_metrics[key]
        changes[key] = {"baseline": before, "candidate": after,
                        "delta": after - before if before is not None and after is not None else None}

    return {
        "report_version": REPORT_VERSION,
        "report_type": "comparison",
        "clips": baseline["clips"],
        "references_sha256": baseline["input"]["references_sha256"],
        "scorer": baseline["scorer"],
        "baseline": {key: baseline[key] for key in ("model", "decoding_settings", "input") if key in baseline},
        "candidate": {key: candidate[key] for key in ("model", "decoding_settings", "input") if key in candidate},
        "metrics": changes,
    }


def check_output(output: Path | None, *sources: Path | None) -> None:
    if output and any(
        output.resolve() == source.resolve()
        or (output.exists() and source.exists() and output.samefile(source))
        for source in sources if source is not None
    ):
        raise ValueError("--output must be a different file from its inputs")


def write_report(report: dict, output: Path | None) -> None:
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if output:
        output.write_text(content, encoding="utf-8")
    else:
        print(content, end="")


def compare_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog=f"{Path(sys.argv[0]).name} compare",
        description="Compare two reports scored on the same clip IDs and reference text.",
    )
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline evaluation report")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate evaluation report")
    parser.add_argument("--output", type=Path, help="Save JSON to this file (default: stdout)")
    args = parser.parse_args(argv)
    try:
        check_output(args.output, args.baseline, args.candidate)
        write_report(compare_reports(read_object(args.baseline), read_object(args.candidate)), args.output)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["compare"]:
        return compare_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__, epilog="Use compare --help to compare two saved reports.")
    parser.add_argument("--input", type=Path, required=True, help="JSONL with id, reference and prediction")
    parser.add_argument("--output", type=Path, help="Save JSON to this file (default: stdout)")
    parser.add_argument("--aliases", type=Path, help="JSON dictionary of curated transliteration aliases")
    parser.add_argument("--per-clip", action="store_true", help="Include clip IDs and per-clip scores")
    parser.add_argument("--model", help="Model name or revision to record")
    parser.add_argument("--decoding-settings", type=Path, help="JSON object of decoding settings to record")
    args = parser.parse_args(argv)
    try:
        check_output(args.output, args.input, args.aliases, args.decoding_settings)
        aliases = read_aliases(args.aliases) if args.aliases else None
        decoding_settings = read_object(args.decoding_settings) if args.decoding_settings else None
        report = evaluation_report(list(read_clips(args.input)), aliases, args.per_clip, args.model, decoding_settings)
        write_report(report, args.output)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
