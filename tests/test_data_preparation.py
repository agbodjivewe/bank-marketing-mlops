"""Tests du nettoyage, de la séparation stratifiée et de la préparation complète."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.data_preparation import clean_dataframe, prepare_dataset, split_dataset
from src.data.data_versioning import compute_sha256


# ==============================================================================
# Données synthétiques
# ==============================================================================
def make_df(n: int = 100, n_yes: int = 20) -> pd.DataFrame:
    """Dataset synthétique simple : n lignes uniques dont n_yes 'yes'."""
    return pd.DataFrame(
        {
            "row_id": range(n),
            "age": [20 + i % 50 for i in range(n)],
            "duration": [100 + i for i in range(n)],
            "y": ["yes"] * n_yes + ["no"] * (n - n_yes),
        }
    )


def make_bank_df(n: int = 50, n_yes: int = 10) -> pd.DataFrame:
    """Dataset synthétique respectant le schéma complet de bank-full.csv."""
    return pd.DataFrame(
        {
            "age": [25 + i % 40 for i in range(n)],
            "job": ["management"] * n,
            "marital": ["single"] * n,
            "education": ["tertiary"] * n,
            "default": ["no"] * n,
            "balance": [100 * i for i in range(n)],
            "housing": ["yes"] * n,
            "loan": ["no"] * n,
            "contact": ["cellular"] * n,
            "day": [1 + i % 28 for i in range(n)],
            "month": ["may"] * n,
            "duration": [60 + i for i in range(n)],
            "campaign": [1] * n,
            "pdays": [-1] * n,
            "previous": [0] * n,
            "poutcome": ["unknown"] * n,
            "y": ["yes"] * n_yes + ["no"] * (n - n_yes),
        }
    )


@pytest.fixture
def raw_csv(tmp_path: Path) -> Path:
    """Écrit un faux bank-full.csv (séparateur ';') dans un dossier temporaire."""
    path = tmp_path / "bank-full.csv"
    make_bank_df().to_csv(path, sep=";", index=False)
    return path


# ==============================================================================
# A-3.1 : nettoyage
# ==============================================================================
def test_leakage_column_removed() -> None:
    cleaned, report = clean_dataframe(make_df())
    assert "duration" not in cleaned.columns
    assert {"row_id", "age", "y"} <= set(cleaned.columns)
    assert report.dropped_columns == ["duration"]


def test_duplicates_removed_and_original_untouched() -> None:
    df = make_df()
    df_with_dup = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)

    cleaned, report = clean_dataframe(df_with_dup)

    assert report.n_rows_before == 102
    assert report.duplicates_removed == 2
    assert report.n_rows_after == 100
    assert len(cleaned) == 100
    # Le DataFrame d'origine n'a pas été modifié
    assert len(df_with_dup) == 102
    assert "duration" in df_with_dup.columns


def test_no_duplicates_keeps_all_rows() -> None:
    cleaned, report = clean_dataframe(make_df())
    assert report.duplicates_removed == 0
    assert len(cleaned) == 100


# ==============================================================================
# A-3.1 : séparation stratifiée
# ==============================================================================
def test_split_sizes_and_stratification() -> None:
    train, test = split_dataset(make_df(n=100, n_yes=20), test_size=0.2)
    assert len(train) == 80
    assert len(test) == 20
    # Même proportion de 'yes' (20 %) dans les deux jeux
    assert (train["y"] == "yes").mean() == pytest.approx(0.20)
    assert (test["y"] == "yes").mean() == pytest.approx(0.20)


def test_split_has_no_overlap() -> None:
    df = make_df()
    train, test = split_dataset(df)
    train_ids, test_ids = set(train["row_id"]), set(test["row_id"])
    assert train_ids.isdisjoint(test_ids)
    assert train_ids | test_ids == set(df["row_id"])


def test_split_is_reproducible() -> None:
    df = make_df()
    train_a, test_a = split_dataset(df, random_state=42)
    train_b, test_b = split_dataset(df, random_state=42)
    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(test_a, test_b)


def test_split_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        split_dataset(make_df().drop(columns=["y"]))
    with pytest.raises(ValueError):
        split_dataset(make_df(), test_size=1.5)


# ==============================================================================
# A-3.2 : préparation complète (fichiers + métadonnées)
# ==============================================================================
def test_prepare_dataset_writes_files_and_metadata(raw_csv: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    metadata = prepare_dataset(raw_csv, output_dir=out)

    raw_sha = compute_sha256(raw_csv)
    assert metadata["raw"]["sha256"] == raw_sha
    folder = out / raw_sha
    for name in ("train.csv", "test.csv", "metadata.json", "data_report.json"):
        assert (folder / name).is_file()

    assert metadata["files"]["train"]["n_rows"] == 40
    assert metadata["files"]["test"]["n_rows"] == 10
    assert "duration" not in metadata["feature_columns"]
    assert "duration" not in pd.read_csv(folder / "train.csv").columns


def test_prepare_dataset_file_hashes_match(raw_csv: Path, tmp_path: Path) -> None:
    metadata = prepare_dataset(raw_csv, output_dir=tmp_path / "out")
    folder = tmp_path / "out" / metadata["raw"]["sha256"]
    for name in ("train", "test"):
        assert compute_sha256(folder / f"{name}.csv") == metadata["files"][name]["sha256"]


def test_prepare_dataset_is_reproducible(raw_csv: Path, tmp_path: Path) -> None:
    meta_a = prepare_dataset(raw_csv, output_dir=tmp_path / "a")
    meta_b = prepare_dataset(raw_csv, output_dir=tmp_path / "b")
    assert meta_a["files"]["train"]["sha256"] == meta_b["files"]["train"]["sha256"]
    assert meta_a["files"]["test"]["sha256"] == meta_b["files"]["test"]["sha256"]


def test_prepare_dataset_rejects_invalid_data(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    make_bank_df().drop(columns=["y"]).to_csv(bad, sep=";", index=False)
    with pytest.raises(ValueError):
        prepare_dataset(bad, output_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()