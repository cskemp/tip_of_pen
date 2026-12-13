"""Estimate within-word tone-alternation exposure in the CLD training corpus.

Run: python analysis/tone_sandhi/audit_cld_tone_contexts.py
Reads the canonical word dictionary and both local embedding dictionaries.
Writes summary Markdown and flagged-position JSON in output/. No model training.
Requires existing numpy and torch installations; nothing is installed automatically.
"""

import json
import math
from collections import Counter
from pathlib import Path

# Configuration: match the main training scripts' deterministic exposure rule.
ROOT = Path(__file__).resolve().parents[2]
DICT_PATH = ROOT / "data/processed/word_centric_dict.json"
EMBEDDING_DIR = ROOT / "data/embeddings"
EMBEDDING_FILES = ("word_meaning_embeddings.pt", "word_pinyin_embeddings.pt")
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
ALPHA = 0.75
MIN_OCCURRENCES = 1
HALF_THIRD_FOLLOWING_TONES = {"1", "2", "4"}
CATEGORIES = ("third_before_third", "yi_before_full_tone", "bu_before_fourth",
              "categorical_union", "half_third_context", "third_before_neutral",
              "neutral_in_CLD", "three_or_more_thirds", "ordinal_yi_review",
              "reduplication_yi_bu_review", "yi_bu_nonbase_in_CLD",
              "union_excluding_ordinal_yi")


# Check dependencies and embedding coverage without running the network.
def training_words(dictionary):
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("Missing dependency: torch. Install it before running.") from exc
    retained = set(dictionary)
    coverage = {}
    for filename in EMBEDDING_FILES:
        data = torch.load(EMBEDDING_DIR / filename, map_location="cpu", weights_only=True)
        coverage[filename] = len(data)
        retained &= set(data)
        for word in retained:
            expected = dictionary[word]["characters"]
            actual = data[word]["characters"]
            if [(c["char"], c["position"]) for c in expected] != [
                    (c["char"], c["position"]) for c in actual]:
                raise ValueError(f"Embedding position mismatch: {filename}: {word}")
        del data
    return retained, coverage


# Mark local conditions, retaining lexical and prosodic ambiguities explicitly.
def classify_positions(word, chars):
    tones = [c["pinyin"][-1:] for c in chars]
    if any(t not in {"1", "2", "3", "4", "5"} for t in tones):
        raise ValueError(f"Missing/invalid tone: {word}")
    if "".join(c["char"] for c in chars) != word:
        raise ValueError(f"Word alignment mismatch: {word}")
    has_long_run = "333" in "".join(tones)
    for i, char in enumerate(chars):
        flags = []
        tone = tones[i]
        following = tones[i + 1] if i + 1 < len(tones) else None
        if tone == "3" and following == "3":
            flags.append("third_before_third")
            if has_long_run:
                flags.append("three_or_more_thirds")
        if char["char"] == "一" and tone == "1" and following in {"1", "2", "3", "4"}:
            flags.append("yi_before_full_tone")
            if i > 0 and chars[i - 1]["char"] == "第":
                flags.append("ordinal_yi_review")
        if char["char"] == "不" and tone == "4" and following == "4":
            flags.append("bu_before_fourth")
        if any(f in flags for f in CATEGORIES[:3]):
            flags.append("categorical_union")
            if "ordinal_yi_review" not in flags:
                flags.append("union_excluding_ordinal_yi")
        if (char["char"] == "一" and tone != "1") or (char["char"] == "不" and tone != "4"):
            flags.append("yi_bu_nonbase_in_CLD")
        if char["char"] in {"一", "不"} and 0 < i < len(chars) - 1:
            if chars[i - 1]["char"] == chars[i + 1]["char"]:
                flags.append("reduplication_yi_bu_review")
        if tone == "3" and following in HALF_THIRD_FOLLOWING_TONES:
            flags.append("half_third_context")
        if tone == "3" and following == "5":
            flags.append("third_before_neutral")
        if tone == "5":
            flags.append("neutral_in_CLD")
        yield i, flags


# Aggregate word types, position types, unique characters, and epoch exposures.
def summarize(rows, words, copies):
    denominator = len(rows)
    exposures = sum(copies[r["word"]] for r in rows)
    result = {}
    for category in CATEGORIES:
        selected = [r for r in rows if category in r["flags"]]
        word_count = len({r["word"] for r in selected})
        exposure_count = sum(copies[r["word"]] for r in selected)
        result[category] = dict(words=word_count, word_percent=100 * word_count / len(words),
            positions=len(selected), position_percent=100 * len(selected) / denominator,
            unique_characters=len({r["char"] for r in selected}),
            epoch_exposures=exposure_count, exposure_percent=100 * exposure_count / exposures)
    return dict(words=len(words), positions=denominator,
                unique_characters=len({r["char"] for r in rows}),
                epoch_exposures=exposures, categories=result)


# Reconstruct integer repetition counts with the same operations as training.
def main():
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Missing dependency: numpy. Install it before running.") from exc
    dictionary = json.loads(DICT_PATH.read_text(encoding="utf-8"))
    retained, coverage = training_words(dictionary)
    words = [w for w in dictionary if w in retained]
    weights = np.array([math.pow(dictionary[w]["frequency"], ALPHA) for w in words])
    if not np.all(np.isfinite(weights)) or np.min(weights) <= 0:
        raise ValueError("Training weights must be positive and finite.")
    repeats = np.ceil(weights * (MIN_OCCURRENCES / np.min(weights))).astype(int)
    copies = dict(zip(words, map(int, repeats)))
    rows = []
    for word in words:
        chars = dictionary[word]["characters"]
        for i, flags in classify_positions(word, chars):
            rows.append(dict(word=word, char=chars[i]["char"], position=i + 1,
                length=len(chars), pinyin=[c["pinyin"] for c in chars],
                epoch_copies=copies[word], flags=flags))
    summary = summarize(rows, words, copies)
    summary["coverage"] = dict(dictionary_words=len(dictionary), embeddings=coverage,
        excluded_words=sorted(set(dictionary) - retained))
    summary["word_lengths"] = dict(Counter(len(dictionary[w]["characters"]) for w in words))
    summary["by_length"] = {}
    for length in sorted(summary["word_lengths"]):
        subset = [r for r in rows if r["length"] == length]
        length_words = {r["word"] for r in subset}
        summary["by_length"][length] = summarize(subset, length_words, copies)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "cld_tone_context_audit.json").write_text(json.dumps(
        dict(summary=summary, flagged_positions=[r for r in rows if r["flags"]]),
        ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# CLD training tone-context screening", "",
        f"Words: {summary['words']:,}; positions: {summary['positions']:,}; "
        f"unique characters: {summary['unique_characters']:,}; "
        f"reconstructed exposures per epoch: {summary['epoch_exposures']:,}.", "",
        "Local rule candidates only, not verified surface pronunciations. All word lengths are included.",
        "Exposure counts reproduce ceil(frequency**0.75 / min(frequency**0.75)); no training was run.",
        "Ordinal 一, reduplication, neutral-tone readings and prosodic domains require review.", "",
        "| Category | Words | Word % | Positions | Position % | Characters | Epoch exposures | Exposure % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for category, s in summary["categories"].items():
        lines.append(f"| {category} | {s['words']} | {s['word_percent']:.3f} | "
            f"{s['positions']} | {s['position_percent']:.3f} | {s['unique_characters']} | "
            f"{s['epoch_exposures']} | {s['exposure_percent']:.3f} |")
    (OUTPUT_DIR / "cld_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_length"}, indent=2))


if __name__ == "__main__":
    main()
