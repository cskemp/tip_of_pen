"""Synthetic checks only; never reads the research NPZ archives.

Run: python -m unittest discover -s models/twolayers_10-random-seeds/tests -v
Requires NumPy and pandas. Temporary test files are removed automatically.
"""

import argparse
import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

# ---- Configuration and tiny fixtures ---------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parents[1]
SCRIPT_PATH = SCRIPT_DIR / "compute_logit_measures.py"
TEST_ROWS = 6
TEST_CANDIDATES = 3
TEST_CONTEXTS = 5
spec = importlib.util.spec_from_file_location("logit_measures", SCRIPT_PATH)
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


class LogitMeasureTests(unittest.TestCase):
    def setUp(self):
        # Use a workspace temporary directory: Windows sandbox temp locations
        # can deny rename even when writing/reading the files is permitted.
        self.temporary = tempfile.TemporaryDirectory(prefix=".metric_test_", dir=SCRIPT_DIR)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.input_dir = self.root / "full_logit"
        self.input_dir.mkdir()
        for name, value in (("EXPECTED_POSITIONS", TEST_ROWS), ("EXPECTED_CANDIDATES", TEST_CANDIDATES),
                            ("EXPECTED_CHARACTER_WORDS", TEST_CONTEXTS), ("CHUNK_ROWS", 2)):
            mock = patch.object(metrics, name, value)
            mock.start()
            self.addCleanup(mock.stop)
        self.indices = {
            "candidate_chars": np.array(["天", "地", "宝"]),
            "context_words": np.array(["宝宝", "宝宝", "天地", "天地", "天宝", "天宝"]),
            "target_chars": np.array(["宝", "宝", "天", "地", "天", "宝"]),
            "positions": np.array([0, 1, 0, 1, 0, 1], dtype=np.int64),
            "target_ids": np.array([2, 2, 0, 1, 0, 2], dtype=np.int64),
        }
        self.base = np.array([[0, 1, 3], [4, 0, 1], [2, 5, -1], [0, 4, 4],
                              [5, -2, 1], [1, 1, 1]], dtype=np.float32)

    def archive_path(self, seed):
        return self.input_dir / f"logits_hidden22_epoch11_seed{seed}.npz"

    def write_archive(self, seed, logits, **changes):
        fields = dict(self.indices, logits=logits, hidden_dim=np.array(22),
                      epoch=np.array(11), seed=np.array(seed))
        fields.update(changes)
        np.savez(self.archive_path(seed), **fields)

    def frame(self, logits, seed=7):
        with contextlib.redirect_stdout(io.StringIO()):
            return metrics.compute_position_metrics(logits, self.indices, seed)

    # ---- Explicit formulas, ties, signs and the normalization axis ------------
    def test_formulas_ties_shift_and_zscore(self):
        frame = self.frame(self.base)
        raw_d, raw_b = [], []
        for row, target_id in zip(self.base, self.indices["target_ids"]):
            others = np.delete(row.astype(np.float64), target_id)
            raw_d.append(float(row[target_id]) - others.mean())
            raw_b.append(float(row[target_id]) - others.max())
        np.testing.assert_array_equal(frame.deficit_raw, raw_d)
        np.testing.assert_array_equal(frame.blocking_raw, raw_b)
        self.assertEqual(frame.blocking_raw.iloc[3], 0)  # Tied strongest competitor.
        self.assertLess(frame.blocking_raw.iloc[1], 0)
        self.assertGreater(frame.blocking_raw.iloc[0], 0)
        for name, raw in (("deficit", np.array(raw_d)), ("blocking", np.array(raw_b))):
            np.testing.assert_allclose(frame[f"{name}_z"], (raw - raw.mean()) / raw.std(ddof=1))
        # Each input may have its own additive shift; differences stay invariant.
        shifted = self.frame(self.base + np.arange(TEST_ROWS, dtype=np.float32)[:, None] * 10)
        np.testing.assert_array_equal(frame[["deficit_raw", "blocking_raw"]],
                                      shifted[["deficit_raw", "blocking_raw"]])
        # Row-wise standardization before differences would yield other values.
        row_sd = self.base.std(axis=1, ddof=1)
        self.assertFalse(np.allclose(frame.deficit_raw.iloc[:5], np.array(raw_d)[:5] / row_sd[:5]))

    def test_zero_sd_and_nonfinite_rejected(self):
        with self.assertRaisesRegex(ValueError, "standard deviation"):
            metrics.z_score(np.ones(TEST_ROWS), "constant", report=False)
        corrupted = self.base.copy()
        corrupted[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            self.frame(corrupted)

    # ---- Entire ten-seed CSV pipeline, with independent aggregation ----------
    def test_roundtrip_aggregation_and_publication(self):
        expected_frames = []
        for number, seed in enumerate(metrics.SEEDS):
            logits = self.base.copy()
            logits[0, 0] += number * 0.5
            logits[4, 2] -= number * 0.25
            self.write_archive(seed, logits)
            expected_frames.append(self.frame(logits, seed))
        output = self.root / "logit_measures"
        args = argparse.Namespace(input_dir=self.input_dir, output_dir=output)
        with patch.object(metrics, "parse_args", return_value=args), contextlib.redirect_stdout(io.StringIO()):
            metrics.main()
            with self.assertRaises(FileExistsError):
                metrics.main()
        self.assertEqual({p.name for p in output.iterdir()},
                         {metrics.POSITION_FILENAME, metrics.SUMMARY_FILENAME})
        detail = metrics.read_position_csv(output / metrics.POSITION_FILENAME, self.indices)
        pd.testing.assert_frame_equal(detail, pd.concat(expected_frames, ignore_index=True), check_exact=True)
        summary = pd.read_csv(output / metrics.SUMMARY_FILENAME, float_precision="round_trip")
        # Hand-check equal seed weighting after collapsing duplicate positions.
        for _, row in summary.iterrows():
            values_d, values_b = [], []
            for frame in expected_frames:
                selected = frame.loc[frame.Character.eq(row.Character) & frame.Word.eq(row.Word)]
                values_d.append(selected.deficit_z.mean())
                values_b.append(selected.blocking_z.mean())
            self.assertAlmostEqual(row.deficit_measure, np.mean(values_d))
            self.assertAlmostEqual(row.blocking_measure, np.mean(values_b))
            self.assertEqual(row.n_seeds, 10)
        duplicate = summary.loc[summary.Word.eq("宝宝")].iloc[0]
        self.assertEqual(duplicate.n_positions, 2)
        self.assertEqual(len(summary.loc[summary.Character.eq("天")]), 2)  # Contexts stay separate.
        self.assertFalse(np.isclose(summary.deficit_measure.std(ddof=1), 1))
        for path in output.iterdir():
            self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))
        # Altering a saved z-score must be detected on readback.
        detail.loc[0, "deficit_z"] += 0.1
        detail.to_csv(output / metrics.POSITION_FILENAME, index=False, encoding=metrics.CSV_ENCODING,
                      float_format=metrics.CSV_FLOAT_FORMAT)
        with self.assertRaisesRegex(ValueError, "normalization mismatch"):
            metrics.read_position_csv(output / metrics.POSITION_FILENAME, self.indices)

    # ---- Invalid identities and incomplete jobs must fail visibly ------------
    def test_archive_identity_and_seed_order_rejected(self):
        self.write_archive(7, self.base)
        with np.load(self.archive_path(7), allow_pickle=False) as archive:
            metrics.validate_archive(archive, 7, None)
            with self.assertRaisesRegex(ValueError, "identifier"):
                metrics.validate_archive(archive, 42, None)
            changed = {key: value.copy() for key, value in self.indices.items()}
            changed["candidate_chars"] = changed["candidate_chars"][::-1]
            with self.assertRaisesRegex(ValueError, "Cross-seed"):
                metrics.validate_archive(archive, 7, changed)
        bad_targets = self.indices["target_ids"].copy()
        bad_targets[0] = 0
        self.write_archive(7, self.base, target_ids=bad_targets)
        with np.load(self.archive_path(7), allow_pickle=False) as archive:
            with self.assertRaisesRegex(ValueError, "Target character"):
                metrics.validate_archive(archive, 7, None)

    def test_missing_inputs_cleanup_and_lock(self):
        output = self.root / "logit_measures"
        args = argparse.Namespace(input_dir=self.input_dir, output_dir=output)
        lock = self.root / ".logit_measures.lock"
        with patch.object(metrics, "parse_args", return_value=args):
            with self.assertRaises(FileNotFoundError):
                metrics.main()
            self.assertFalse(output.exists())
            self.assertFalse(lock.exists())
            self.assertEqual(list(self.root.iterdir()), [self.input_dir])
            lock.write_text("another job", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                metrics.main()
            self.assertEqual(lock.read_text(), "another job")


if __name__ == "__main__":
    unittest.main()
