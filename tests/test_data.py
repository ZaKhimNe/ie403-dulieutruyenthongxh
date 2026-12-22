"""Tests for src/data.py - data loading and input construction.

Run: pytest tests/test_data.py -v

Note: Some tests require data files that are not in the repository.
These tests are skipped when data is not available.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import CONTEXTS, TRAIN_LANGS, get_inputs, parse_list

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"


class TestParseList:
    """Tests for the parse_list utility function."""

    def test_basic_string(self):
        """Parse comma-separated string of integers."""
        result = parse_list("0,1,2", int)
        assert result == [0, 1, 2]

    def test_string_cast(self):
        """Parse as strings (default)."""
        result = parse_list("EN,IT,NL")
        assert result == ["EN", "IT", "NL"]

    def test_whitespace_handling(self):
        """Whitespace around values should be stripped."""
        result = parse_list(" 0 , 1 , 2 ", int)
        assert result == [0, 1, 2]

    def test_empty_string(self):
        """Empty string should return empty list."""
        result = parse_list("")
        assert result == []

    def test_single_value(self):
        """Single value without comma."""
        result = parse_list("42", int)
        assert result == [42]

    def test_trailing_comma(self):
        """Trailing comma should be handled (empty element ignored)."""
        result = parse_list("0,1,", int)
        assert result == [0, 1]


class TestGetInputs:
    """Tests for the get_inputs function."""

    def test_invalid_context_raises(self):
        """Invalid context value should raise ValueError."""
        import pandas as pd

        df = pd.DataFrame({"yt_comment": ["hello"]})
        with pytest.raises(ValueError, match="context phải là một trong"):
            get_inputs(df, "invalid_context")

    def test_context_none(self):
        """Context 'none' should return comments and None."""
        import pandas as pd

        df = pd.DataFrame({"yt_comment": ["hello", "world"]})
        comments, ctx = get_inputs(df, "none")

        assert comments == ["hello", "world"]
        assert ctx is None

    def test_context_title(self):
        """Context 'ctx_title' should return comments and titles."""
        import pandas as pd

        df = pd.DataFrame({
            "yt_comment": ["hello", "world"],
            "ctx_title": ["title1", "title2"]
        })
        comments, ctx = get_inputs(df, "ctx_title")

        assert comments == ["hello", "world"]
        assert ctx == ["title1", "title2"]

    def test_context_title_desc(self):
        """Context 'ctx_title_desc' should return comments and combined context."""
        import pandas as pd

        df = pd.DataFrame({
            "yt_comment": ["hello", "world"],
            "ctx_title_desc": ["title1 | desc1", "title2 | desc2"]
        })
        comments, ctx = get_inputs(df, "ctx_title_desc")

        assert comments == ["hello", "world"]
        assert ctx == ["title1 | desc1", "title2 | desc2"]

    def test_all_contexts_valid(self):
        """All values in CONTEXTS should be accepted."""
        import pandas as pd

        df = pd.DataFrame({
            "yt_comment": ["test"],
            "ctx_title": ["title"],
            "ctx_title_desc": ["title | desc"]
        })
        for context in CONTEXTS:
            # Should not raise
            comments, ctx = get_inputs(df, context)
            assert comments == ["test"]


class TestConstants:
    """Tests for module constants."""

    def test_contexts_values(self):
        """CONTEXTS should contain expected values."""
        assert "none" in CONTEXTS
        assert "ctx_title" in CONTEXTS
        assert "ctx_title_desc" in CONTEXTS
        assert len(CONTEXTS) == 3

    def test_train_langs_values(self):
        """TRAIN_LANGS should contain EN, IT, NL."""
        assert TRAIN_LANGS == ("EN", "IT", "NL")


@pytest.mark.skipif(
    not (DATA_DIR / "train.csv").exists(),
    reason="Data files not available (run notebooks/02_chuan_bi_du_lieu.ipynb first)"
)
class TestDataLoading:
    """Tests that require actual data files."""

    def test_load_train_basic(self):
        """Basic test that load_train works."""
        from data import load_train

        df = load_train()
        assert len(df) > 0
        assert "yt_comment" in df.columns
        assert "label_B" in df.columns
        assert "fold" in df.columns
        assert "lang" in df.columns

    def test_load_train_langs_filter(self):
        """Filter by languages."""
        from data import load_train

        df_en = load_train(langs=["EN"])
        assert (df_en["lang"] == "EN").all()

        df_all = load_train(langs=None)
        assert set(df_all["lang"].unique()) == {"EN", "IT", "NL"}

    def test_load_train_invalid_lang(self):
        """Invalid language should raise assertion."""
        from data import load_train

        with pytest.raises(AssertionError, match="ngôn ngữ train không hợp lệ"):
            load_train(langs=["XX"])

    def test_load_fa_dev(self):
        """Test FA dev loading."""
        from data import load_fa_dev

        df = load_fa_dev()
        assert len(df) > 0
        assert "yt_comment" in df.columns
        assert (df["lang"] == "FA").all() if "lang" in df.columns else True

    def test_folds_csv_matches(self):
        """Verify folds.csv matches train.csv."""
        from data import load_folds, load_train

        df = load_train()
        folds = load_folds()

        # Same IDs
        assert set(df["StereoQueerEval_id"]) == set(folds["StereoQueerEval_id"])

    def test_id2label_mapping(self):
        """Test label mapping."""
        from data import id2label

        mapping = id2label()
        assert mapping[0] == "no"
        assert mapping[1] == "yes_implicit"
        assert mapping[2] == "yes_explicit"
