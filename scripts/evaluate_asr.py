#!/usr/bin/env python3
"""Evaluate Persian–English ASR transcripts from a UTF-8 JSONL file."""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL with id, reference and prediction")
    parser.add_argument("--output", type=Path, help="Save JSON to this file (default: stdout)")
    parser.add_argument("--aliases", type=Path, help="JSON dictionary of curated transliteration aliases")
    parser.add_argument("--per-clip", action="store_true", help="Include clip IDs and per-clip scores")
    args = parser.parse_args(argv)
    try:
        if args.output and any(
            args.output.resolve() == source.resolve()
            or (args.output.exists() and source.exists() and args.output.samefile(source))
            for source in (args.input, args.aliases) if source
        ):
            raise ValueError("--output must be a different file from --input and --aliases")
        aliases = read_aliases(args.aliases) if args.aliases else None
        report = evaluate(read_clips(args.input), aliases, args.per_clip)
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
