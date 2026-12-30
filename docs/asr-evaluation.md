# Persian–English ASR evaluation

The evaluator compares reference and predicted transcripts from any ASR system.
It runs offline with Python 3.11 or later and uses the standard library.

## Run a comparison

From the repository root, save the following as `clips.jsonl` in UTF-8.
Use a unique `id` per clip, even when several speakers read the same prompt.
Use an empty string when the model produces no transcript.

```jsonl
{"id":"clip-01","reference":"این pipeline آماده است.","prediction":"این پایپ‌لاین آماده است."}
{"id":"clip-02","reference":"این API کار می‌کند.","prediction":"این API کار ميكند"}
```

```sh
python scripts/evaluate_asr.py --input clips.jsonl --output report.json --per-clip
```

In this example, the corpus WER is 0.125 and English-term precision and recall
are 1.0 and 0.5. Omit `--output` to print the JSON. Omit `--per-clip` for corpus
totals only. Reports include counts and optional clip IDs. Transcripts stay
in the input file.

To compare models, use the same clip IDs and independently verified
references for each run. Use a held-out set and keep speakers and prompt
families separate from training. For reading-quality evaluation, the displayed
prompt can serve as the reference if the question is whether it was read as
written. Model evaluation needs a reference that reflects what was said.

## Compare saved runs

Score each model's JSONL with the same evaluator settings. Add `--model` to
record a model name or revision. You can also pass `--decoding-settings`
with a JSON object such as `{"beam_size": 5}`.

```sh
python scripts/evaluate_asr.py --input baseline.jsonl --output baseline.json --model baseline --per-clip
python scripts/evaluate_asr.py --input candidate.jsonl --output candidate.json --model candidate --per-clip
python scripts/evaluate_asr.py compare --baseline baseline.json --candidate candidate.json --output comparison.json
```

The comparison reports candidate minus baseline for WER, CER, sentence
accuracy, English-term precision, recall and F1, and empty prediction count.
For example, a WER delta of `-0.05` is a five-percentage-point reduction.
A delta is `null` when either run's metric is undefined.

The comparison requires the same clip IDs, exact reference text, and
scorer settings. Row order is flexible. A missing row causes a clip-set
error. If both reports include `--per-clip`, the error includes missing
ID counts and up to five examples per run. An empty or whitespace-only
prediction remains a scored clip and contributes to `empty_predictions`.
Regenerate older reports from their JSONL to get comparison metadata.

### Report versions and fingerprints

Evaluation reports retain the corpus metrics at the top level and add
`report_type`, `report_version`, `scorer`, and `input`. The scorer metadata
records the scoring version, normalization policy, Unicode database version,
and fingerprint of the effective alias dictionary when supplied.

The input fingerprints cover the sorted clip IDs, the sorted ID and reference
pairs, and the sorted ID, reference, and prediction triples. Each fingerprint
is SHA-256 over compact JSON with ASCII escaping and sorted object keys.
This keeps comparisons stable across row order, file encoding with or without
a UTF-8 BOM, and JSON formatting changes. The report version tracks schema
compatibility. Increment the scorer version when metric semantics change.

## Compare decisions with human QC

Export labels from the installation that contains the reviewed recordings.
Make the ASR JSONL `id` the recording ID used by the QC export. Use the
stored `recordings.prompt_text` as the reference for reading quality. It is
the prompt shown at recording time. Supply the ASR transcript as
`prediction` and keep the prompt text out of the model's input.

```sh
docker compose exec -T app python -m app.qc_admin export > var/qc-reading.jsonl
python scripts/evaluate_asr.py --input var/readings.jsonl --output var/asr-readings.json --per-clip
python scripts/compare_asr_qc.py --report var/asr-readings.json --qc-export var/qc-reading.jsonl --output var/asr-qc.json
```

The adapter compares two proposed rules. The first accepts clips with
normalized word accuracy of at least `0.8`. The second also requires
English-term recall of at least `1.0` when the prompt contains English
terms. Set `--min-word-accuracy` and `--min-english-recall` to try
different inclusive cutoffs. Clips with zero normalized reference or
prediction words go to review. Here, word accuracy is one minus WER.

The output includes coverage for both sides of the join and the counts for
all five QC labels. Agreement counts and rates use the matched clips with
a final `yes` or `no` label. The remaining labels each have their own
accept and review counts. The QC export covers approved and pending
recordings outside reviewer training. Interpret the agreement rates in the
context of that sample. The agreement section reports:

* **Auto-accept rate on decided clips.** Accepted clips divided by all
  matched clips with a `yes` or `no` label.
* **Incorrect share of auto-accepted clips.** Accepted clips with a `no`
  label divided by accepted clips with a final label.
* **Share of incorrect clips auto-accepted.** Accepted clips with a `no`
  label divided by all matched `no` clips.

Rates with zero denominators are `null`. Add the adapter's `--per-clip`
flag to include recording IDs and individual decisions in the output.
The adapter runs from local files and writes a JSON report. Use the
[QC workflow](qc.md) to understand the sampling and review decisions behind
the labels.

## How scoring works

* **Normalization.** Apply Unicode NFC, lowercase text, fold Arabic yeh and
  kaf to their Persian forms and fold Arabic and Persian decimal digits to
  ASCII. Ignore combining marks, tatweel and join controls. Turn punctuation
  and symbols into word boundaries. Preserve internal ASCII hyphens between
  ASCII letters or digits, as in `fine-tune`. A typed space remains a word
  boundary. Colloquial words and number words keep their spelling.
* **Word and character error rates.** Add minimum edit counts across all
  clips and divide by the total normalized reference words or characters.
  CER excludes all whitespace. WER can exceed 1.0 because of insertions.
  The word breakdown counts substitutions, deletions and insertions. If
  multiple alignments cost the same, the backtrace prefers an exact match,
  then substitution, deletion and insertion.
* **English terms.** Extract ASCII letter sequences with optional trailing
  digits and internal hyphens from each normalized word. `API‌ها` counts as
  one word for WER and contributes `api` for English scoring. `pull request`
  contributes two terms. Each occurrence may match at most once in order
  within a clip. Precision is matched terms divided by predicted terms.
  Recall is matched terms divided by reference terms. F1 divides twice the
  matched count by the combined reference and prediction count.
* **Sentence accuracy.** Divide the number of exact normalized word
  sequences by the number of clips.

All rates are fractions. A zero denominator yields JSON `null`. Clips with
empty references still contribute insertion errors and predicted terms to
the corpus totals.

## Inspect possible transliterations

Hammseda's [prompt guidelines](text-guidelines.md) use Latin spelling for
English technical terms. Supply a curated dictionary to count likely script
variants among word substitutions. For the example above, save this as
`aliases.json`.

```json
{"پایپ‌لاین": "pipeline", "دیپلوی": "deploy", "دپلوی": "deploy"}
```

```sh
python scripts/evaluate_asr.py --input clips.jsonl --aliases aliases.json --per-clip
```

The report includes one candidate transliteration substitution and the same
primary scores. Each alias maps one Persian token to one Latin term. This
diagnostic uses the word alignment, so multiword spellings and attached
suffixes may need manual review. A match is a cue to check the audio.

## Reproduce the prompt stress test

Run this Python snippet from the repository root with the prompt corpus from
commit `375d0e6`. The output is `860 / 1015`. It counts synthetic
transcripts that clear an inclusive 80% word-accuracy cutoff after deleting
every normalized word containing an English term.

```python
import json
from pathlib import Path

from scripts.evaluate_asr import edit_distance, english_terms, words

passed = mixed = 0
for source in sorted(Path("data/prompts").glob("*.jsonl")):
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        reference = words(json.loads(line)["text"])
        if english_terms(reference):
            mixed += 1
            prediction = [word for word in reference if not english_terms([word])]
            passed += 5 * edit_distance(reference, prediction) <= len(reference)
print(f"{passed} / {mixed}")
```

This simulates a specific deletion pattern. Estimating how often it happens
in practice requires actual model predictions and reviewed audio.
