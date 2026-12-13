"""Synthetic preparation checks; never reads canonical research data.

Run: python -m unittest discover -s analysis/mixed_effects_logits/tests -p "test_*.py" -v
"""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

# ---- Configuration and small synthetic model inventory ----------------------
ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "preprocessing/after_training/merge_logit_measures.py"
spec = importlib.util.spec_from_file_location("merge_measures", SCRIPT)
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


class PreparationTests(unittest.TestCase):
    def setUp(self):
        for name, value in (("EXPECTED_POSITIONS", 6), ("EXPECTED_CONTEXTS", 5), ("EXPECTED_CHARACTERS", 3)):
            mock = patch.object(prep, name, value)
            mock.start()
            self.addCleanup(mock.stop)
        self.expected_items = {dataset: (3, 2) for dataset in prep.DATASETS}
        mock = patch.object(prep, "EXPECTED_ITEMS", self.expected_items)
        mock.start()
        self.addCleanup(mock.stop)
        targets = np.array([2, 2, 0, 1, 0, 2])
        candidates = np.array(["天", "地", "宝"])
        base = np.array([[0, 1, 3], [4, 0, 1], [2, 5, -1], [0, 4, 4], [5, -2, 1], [1, 1, 1]], dtype=float)
        frames, expectations = [], []
        for number, seed in enumerate(prep.SEEDS):
            logits = base * (number + 1) + number * 10
            logits[0, 2] += number**2
            target = logits[np.arange(6), targets]
            others = [np.delete(row, index) for row, index in zip(logits, targets)]
            deficit = np.array([value - other.mean() for value, other in zip(target, others)])
            blocking = np.array([value - other.max() for value, other in zip(target, others)])
            frame = pd.DataFrame({
                "seed": seed, "Character": candidates[targets],
                "Word": ["宝宝", "宝宝", "天地", "天地", "天宝", "天宝"],
                "Position": [0, 1, 0, 1, 0, 1], "target_id": targets,
                "target_logit": target, "deficit_z": (deficit - deficit.mean()) / deficit.std(ddof=1),
                "blocking_z": (blocking - blocking.mean()) / blocking.std(ddof=1),
            })
            frames.append(frame)
            target_z = (target - target.mean()) / target.std(ddof=1)
            check = frame[prep.KEYS].copy()
            check["expected"] = target_z
            expectations.append(check.groupby(prep.KEYS).expected.mean())
        self.positions = pd.concat(frames, ignore_index=True)
        grouped = self.positions.groupby(["seed", *prep.KEYS]).agg(
            deficit_measure=("deficit_z", "mean"), blocking_measure=("blocking_z", "mean"),
            n_positions=("Position", "size"),
        ).reset_index().groupby(prep.KEYS)
        self.summary = grouped.agg(deficit_measure=("deficit_measure", "mean"),
                                   blocking_measure=("blocking_measure", "mean"),
                                   n_positions=("n_positions", "first"), n_seeds=("seed", "size")).reset_index()
        self.expected_target = pd.concat(expectations, axis=1).mean(axis=1)
        self.source = pd.DataFrame({
            "subject": ["2", "1", "1", "3"], "item": ["01", "02", "03", "01"],
            "Character": ["天", "宝", "天", "天"], "Word": ["天地", "宝宝", "天外", "天地"],
            "top_binary": ["0.0", "1.0", "1.0", "0.0"], "top_eligible": ["True"] * 4,
            "rt": ["500.000", "", "700", "800"], "log_freq": ["1.0000", "2.50", "3", "1.0000"],
            "entropy": ["0.4", "0.5", "", "0.4"],
        })

    def test_standardization_order_and_context_preservation(self):
        result, records = prep.build_item_measures(self.summary, self.positions)
        np.testing.assert_allclose(result.set_index(prep.KEYS).target_logit_measure,
                                   self.expected_target.reindex(pd.MultiIndex.from_frame(result[prep.KEYS])),
                                   rtol=1e-14, atol=1e-14)
        self.assertEqual(len(records), 10)
        self.assertEqual(result.loc[result.Word.eq("宝宝"), "n_positions"].item(), 2)
        self.assertEqual(len(result.loc[result.Character.eq("天")]), 2)
        pd.testing.assert_frame_equal(result.set_index(prep.KEYS)[["deficit_measure", "blocking_measure"]],
                                      self.summary.set_index(prep.KEYS)[["deficit_measure", "blocking_measure"]])
        # Averaging raw logits first then z-scoring produces another predictor.
        raw = self.positions.groupby([*prep.KEYS, "Position"]).target_logit.mean()
        wrong = ((raw - raw.mean()) / raw.std(ddof=1)).groupby(prep.KEYS).mean()
        self.assertFalse(np.allclose(result.set_index(prep.KEYS).target_logit_measure, wrong))

    def test_left_join_preserves_literals_and_missing_context(self):
        measures, _ = prep.build_item_measures(self.summary, self.positions)
        result, coverage, absent = prep.merge_trials("wang_full", self.source, measures)
        pd.testing.assert_frame_equal(result[self.source.columns], self.source, check_exact=True)
        self.assertEqual(coverage["n_matched_items"], 2)
        self.assertEqual(absent[prep.KEYS].to_dict("records"), [{"Character": "天", "Word": "天外"}])
        self.assertTrue(result.loc[result.Word.eq("天外"), prep.METRICS].isna().all().all())
        self.assertEqual(result["item"].tolist(), ["01", "02", "03", "01"])

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            prep.build_item_measures(self.summary, self.positions.loc[self.positions.seed.ne(7)])
        bad = self.positions.copy()
        bad.loc[bad.seed.eq(7), "target_logit"] = 3
        with self.assertRaisesRegex(ValueError, "SD"):
            prep.build_item_measures(self.summary, bad)
        bad = self.summary.copy()
        bad.loc[0, "deficit_measure"] += 0.1
        with self.assertRaisesRegex(ValueError, "reproduced"):
            prep.build_item_measures(bad, self.positions)
        measures, _ = prep.build_item_measures(self.summary, self.positions)
        with self.assertRaises(ValueError):
            prep.merge_trials("huang", self.source, pd.concat([measures, measures.iloc[[0]]]))
        bad = self.source.copy()
        bad.loc[0, "entropy"] = ""
        with self.assertRaisesRegex(ValueError, "coverage"):
            prep.merge_trials("huang", bad, measures)

    def test_synthetic_file_roundtrip_manifest_and_failure_marker(self):
        with tempfile.TemporaryDirectory(prefix=".synthetic_merge_", dir=SCRIPT.parent) as folder:
            root = Path(folder)
            model, data, audit = root / "model", root / "data", root / "audit"
            model.mkdir()
            data.mkdir()
            self.summary.to_csv(model / "character_word_measures.csv", index=False, encoding=prep.CSV_ENCODING,
                                float_format=prep.CSV_FLOAT_FORMAT)
            self.positions.to_csv(model / "position_metrics_by_seed.csv", index=False, encoding=prep.CSV_ENCODING,
                                  float_format=prep.CSV_FLOAT_FORMAT)
            for dataset in prep.DATASETS:
                self.source.to_csv(data / f"{dataset}_trials_with_entropy.csv", index=False, encoding=prep.CSV_ENCODING)
            with patch.object(prep, "MODEL_DIR", model), patch.object(prep, "DATA_DIR", data), \
                    patch.object(prep, "AUDIT_DIR", audit), contextlib.redirect_stdout(io.StringIO()):
                prep.main()
                manifest = pd.read_csv(audit / "output_manifest.csv")
                metadata = json.loads((audit / "run_metadata.json").read_text(encoding="utf-8"))
                self.assertEqual((audit / "completed_run.txt").read_text().strip(), metadata["run_id"])
                for _, row in manifest.iterrows():
                    output = Path(row.path)
                    self.assertEqual(prep.file_hash(output, "md5"), row.md5)
                    self.assertEqual(prep.file_hash(output), row.sha256)
                    restored = pd.read_csv(output, dtype=str, keep_default_na=False, encoding=prep.CSV_ENCODING)
                    pd.testing.assert_frame_equal(restored[self.source.columns], self.source, check_exact=True)
                before = {row.path: row.sha256 for row in manifest.itertuples()}
                bad = self.summary.copy()
                bad.loc[0, "blocking_measure"] += 0.2
                bad.to_csv(model / "character_word_measures.csv", index=False)
                with self.assertRaises(ValueError):
                    prep.main()
                self.assertFalse((audit / "completed_run.txt").exists())
                self.assertTrue(all(prep.file_hash(Path(path)) == digest for path, digest in before.items()))


if __name__ == "__main__":
    unittest.main()
