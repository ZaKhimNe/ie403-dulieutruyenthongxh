"""Tests for src/metrics.py - scoring functions matching the official BTC script.

Run: pytest tests/test_metrics.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics import HATE_CLASSES, confusion, f1_per_class, macro_f1, macro_f1_by_lang


class TestMacroF1:
    """Tests for the main macro-F1 scoring function."""

    def test_btc_example(self):
        """Official example from BTC script: should return 0.6000."""
        y_true = ["no", "yes_explicit", "yes_implicit", "no"]
        y_pred = ["no", "yes_explicit", "no", "no"]
        score = macro_f1(y_true, y_pred)
        assert abs(score - 0.6) < 1e-6, f"Expected 0.6, got {score}"

    def test_perfect_score(self):
        """All predictions correct should give 1.0."""
        y_true = ["no", "yes_explicit", "yes_implicit"]
        y_pred = ["no", "yes_explicit", "yes_implicit"]
        assert macro_f1(y_true, y_pred) == 1.0

    def test_all_wrong(self):
        """All predictions wrong (but each class appears in both true and pred) should give low score."""
        y_true = ["no", "yes_explicit", "yes_implicit"]
        y_pred = ["yes_explicit", "yes_implicit", "no"]
        # Each class has 0 TP, so F1 = 0 for each class
        assert macro_f1(y_true, y_pred) == 0.0

    def test_missing_class_in_pred(self):
        """Model never predicts one class - that class gets F1=0 (zero_division=0)."""
        y_true = ["no", "yes_explicit", "yes_implicit", "no"]
        y_pred = ["no", "no", "no", "no"]  # never predicts explicit or implicit
        score = macro_f1(y_true, y_pred)
        # F1_no = 2*2/(2*2+2+0) = 4/6 = 0.667, F1_explicit = 0, F1_implicit = 0
        # macro = (0.667 + 0 + 0) / 3 = 0.222
        assert abs(score - 2 / 9) < 1e-6

    def test_empty_inputs(self):
        """Input rỗng: phải xử lý y hệt script BTC (sklearn >= 1.x báo ValueError, bản cũ trả 0.0)."""
        from sklearn.metrics import f1_score
        try:
            expected = f1_score([], [], labels=HATE_CLASSES, average="macro", zero_division=0)
        except ValueError:
            with pytest.raises(ValueError):
                macro_f1([], [])
        else:
            assert macro_f1([], []) == expected

    def test_single_class_data(self):
        """Data with only one class."""
        y_true = ["no", "no", "no"]
        y_pred = ["no", "no", "no"]
        # F1_no = 1.0, F1_explicit = 0 (not in data), F1_implicit = 0 (not in data)
        # macro = 1/3
        score = macro_f1(y_true, y_pred)
        assert abs(score - 1 / 3) < 1e-6

    def test_numpy_arrays(self):
        """Should work with numpy arrays."""
        y_true = np.array(["no", "yes_explicit"])
        y_pred = np.array(["no", "yes_explicit"])
        score = macro_f1(y_true, y_pred)
        # F1_no = 1.0, F1_explicit = 1.0, F1_implicit = 0 (not in data)
        # macro = 2/3
        assert abs(score - 2 / 3) < 1e-6


class TestF1PerClass:
    """Tests for per-class F1 scores."""

    def test_all_classes_present(self):
        """Check F1 for each class individually."""
        y_true = ["no", "yes_explicit", "yes_implicit", "no"]
        y_pred = ["no", "yes_explicit", "no", "no"]
        result = f1_per_class(y_true, y_pred)

        assert set(result.keys()) == set(HATE_CLASSES)
        # F1_no: TP=3, FP=1, FN=0 -> P=3/4, R=1, F1=2*0.75*1/1.75
        # F1_explicit: TP=1, FP=0, FN=0 -> F1=1.0
        # F1_implicit: TP=0, FP=0, FN=1 -> F1=0
        assert result["yes_explicit"] == 1.0
        assert result["yes_implicit"] == 0.0

    def test_class_order_matches_hate_classes(self):
        """Result dict keys should match HATE_CLASSES order."""
        y_true = ["no", "yes_explicit", "yes_implicit"]
        y_pred = ["no", "yes_explicit", "yes_implicit"]
        result = f1_per_class(y_true, y_pred)
        assert list(result.keys()) == HATE_CLASSES


class TestMacroF1ByLang:
    """Tests for per-language macro-F1."""

    def test_basic(self):
        """Score by language."""
        y_true = ["no", "yes_explicit", "no", "yes_implicit"]
        y_pred = ["no", "yes_explicit", "no", "no"]
        langs = ["EN", "EN", "IT", "IT"]
        result = macro_f1_by_lang(y_true, y_pred, langs)

        assert "EN" in result
        assert "IT" in result
        # EN: true=[no, explicit], pred=[no, explicit] -> F1 for 2 classes present = 2/3
        # IT: true=[no, implicit], pred=[no, no] -> F1_no high, F1_implicit=0

    def test_missing_lang(self):
        """Language not in data should not appear in result."""
        y_true = ["no", "yes_explicit"]
        y_pred = ["no", "yes_explicit"]
        langs = ["EN", "EN"]
        result = macro_f1_by_lang(y_true, y_pred, langs)

        assert "EN" in result
        assert "FA" not in result
        assert "IT" not in result
        assert "NL" not in result


class TestConfusion:
    """Tests for confusion matrix."""

    def test_shape(self):
        """Confusion matrix should be 3x3."""
        y_true = ["no", "yes_explicit", "yes_implicit"]
        y_pred = ["no", "yes_explicit", "yes_implicit"]
        cm = confusion(y_true, y_pred)
        assert len(cm) == 3
        assert all(len(row) == 3 for row in cm)

    def test_diagonal_for_perfect(self):
        """Perfect predictions should have counts only on diagonal."""
        y_true = ["no", "no", "yes_explicit", "yes_implicit"]
        y_pred = ["no", "no", "yes_explicit", "yes_implicit"]
        cm = confusion(y_true, y_pred)

        # Row 0 (true=no): [2, 0, 0]
        # Row 1 (true=explicit): [0, 1, 0]
        # Row 2 (true=implicit): [0, 0, 1]
        assert cm[0] == [2, 0, 0]
        assert cm[1] == [0, 1, 0]
        assert cm[2] == [0, 0, 1]

    def test_misclassification(self):
        """Check off-diagonal elements for misclassification."""
        y_true = ["yes_implicit"]
        y_pred = ["no"]
        cm = confusion(y_true, y_pred)

        # Row 2 (true=implicit), Col 0 (pred=no) should be 1
        assert cm[2][0] == 1
        # All others should be 0
        assert cm[0] == [0, 0, 0]
        assert cm[1] == [0, 0, 0]
        assert cm[2][1] == 0
        assert cm[2][2] == 0


class TestRandomizedAgainstOfficial:
    """Compare our implementation against the official BTC script on random data."""

    def test_random_cases(self):
        """Generate random cases and verify our implementation matches BTC."""
        # Import official function
        import contextlib
        import importlib.util
        import io

        official_path = Path(__file__).resolve().parents[1] / "evaluation" / "task_b_evaluation.py"
        if not official_path.exists():
            pytest.skip("Official evaluation script not found")

        spec = importlib.util.spec_from_file_location("task_b_evaluation", official_path)
        mod = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(mod)
        official_fn = mod.evaluate_task_b_macro_f1

        rng = np.random.default_rng(42)
        for _ in range(100):
            n = int(rng.integers(1, 50))
            y_true = rng.choice(HATE_CLASSES, n).tolist()
            # Sometimes use subset of classes in predictions (simulates model collapse)
            num_pred_classes = int(rng.integers(1, 4))
            y_pred = rng.choice(HATE_CLASSES[:num_pred_classes], n).tolist()

            our_score = macro_f1(y_true, y_pred)
            official_score = official_fn(y_true, y_pred)

            assert abs(our_score - official_score) < 1e-12, \
                f"Mismatch: ours={our_score}, official={official_score}"
