"""Screen target-character tone contexts, without inferring recorded pronunciation.

Run: python analysis/tone_sandhi/audit_tone_contexts.py
Reads canonical processed trials and the CLD word dictionary. Writes a JSON
item audit and Markdown summary beside this script. Python standard library only.
"""

import csv
import json
from collections import Counter
from pathlib import Path

# Configuration: inputs, output directory, and screening categories.
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
DATASETS = ("huang", "wang_small", "wang_full")
DICT_PATH = DATA_DIR / "word_centric_dict.json"
HALF_THIRD_FOLLOWING_TONES = {"1", "2", "4"}
# These CLD 3+3 forms need separate lexical/recording review, not silent recoding.
READING_REVIEW = {"宝宝": "Repeated target; second syllable may be neutral.",
                  "卵子": "Suffix 子 may be neutral rather than CLD zi3."}


# Read item identities without weighting frequent items by participant counts.
def read_items(dataset):
    with (DATA_DIR / f"{dataset}_trials.csv").open(encoding="utf-8-sig") as f:
        identities = {(r["item"], r["Character"], r["Word"]) for r in csv.DictReader(f)}
    items = sorted(identities, key=lambda r: int(r[0]))
    if len({r[0] for r in items}) != len(items):
        raise ValueError(f"Conflicting item identities in {dataset}")
    return items


# Screen two-syllable within-word contexts; word boundaries remain unknown.
def screen_item(dataset, identity, dictionary):
    item, target, word = identity
    result = dict(dataset=dataset, item=item, target=target, word=word,
                  review=READING_REVIEW.get(word, ""))
    if word not in dictionary:
        return dict(result, status="missing_word", pinyin=[], positions=[], flags=[])
    chars = sorted(dictionary[word]["characters"], key=lambda c: c["position"])
    if len(chars) != 2 or "".join(c["char"] for c in chars) != word:
        raise ValueError(f"Expected aligned disyllable: {word}")
    pinyin = [c["pinyin"] for c in chars]
    tones = [p[-1:] for p in pinyin]
    if not all(t in "12345" and t for t in tones):
        raise ValueError(f"Invalid tone annotation: {word}: {pinyin}")
    positions = [i for i, c in enumerate(chars) if c["char"] == target]
    if not positions:
        raise ValueError(f"Target absent: {target}, {word}")
    flags = []
    if tones == ["3", "3"]:
        flags.append("word_33")
        if 0 in positions:
            flags.append("target_33_candidate")
            if len(positions) == 1 and not result["review"]:
                flags.append("target_33_unambiguous_in_CLD")
    if 0 in positions and tones[0] == "3":
        if tones[1] in HALF_THIRD_FOLLOWING_TONES:
            flags.append("target_half_third_context")
        elif tones[1] == "5":
            flags.append("target_3_before_neutral_review")
    if word[0] == "一" and tones[1] in "1234":
        flags.append("word_yi_candidate")
        if 0 in positions:
            flags.append("target_yi_candidate")
    if word[0] == "不" and tones[1] == "4":
        flags.append("word_bu_candidate")
        if 0 in positions:
            flags.append("target_bu_candidate")
    if any(tones[i] == "5" for i in positions):
        flags.append("target_neutral_in_CLD")
    return dict(result, status="matched", pinyin=pinyin,
                positions=[i + 1 for i in positions], flags=flags)


# Save all rows, including missing matches, and transparent count summaries.
def main():
    dictionary = json.loads(DICT_PATH.read_text(encoding="utf-8"))
    rows = [screen_item(ds, item, dictionary)
            for ds in DATASETS for item in read_items(ds)]
    summary = {}
    for dataset in DATASETS:
        subset = [r for r in rows if r["dataset"] == dataset]
        counts = Counter(flag for r in subset for flag in r["flags"])
        summary[dataset] = dict(items=len(subset),
            matched=sum(r["status"] == "matched" for r in subset), **counts)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "tone_context_audit.json").write_text(
        json.dumps(dict(summary=summary, items=rows), ensure_ascii=False, indent=2),
        encoding="utf-8")
    lines = ["# Within-word tone-context screening", "",
             "Rule-based CLD screening, not acoustic confirmation. Counts are items, not trials.",
             "Missing words are unresolved, never negative classifications.", "",
             "```json", json.dumps(summary, ensure_ascii=False, indent=2), "```", "",
             "## Target 3+3 candidates and unresolved words", "",
             "| Dataset | Item | Target | Word | CLD pinyin | Target position | Review |",
             "|---|---:|---|---|---|---|---|"]
    for r in rows:
        if "target_33_candidate" in r["flags"] or r["status"] != "matched":
            lines.append(f"| {r['dataset']} | {r['item']} | {r['target']} | {r['word']} | "
                         f"{' '.join(r['pinyin'])} | {r['positions']} | {r['review'] or r['status']} |")
    (OUTPUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
