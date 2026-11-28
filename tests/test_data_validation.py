"""Tests unitaires et d'intégration pour le module de validation des données.

Ces tests utilisent des DataFrames synthétiques et des fichiers temporaires,
sans dépendance au dataset réel ni téléchargement réseau.
"""

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from src.data.data_validation import (
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    REQUIRED_COLUMNS,
    ValidationResult,
    detect_separator,
    load_csv,
    main,
    validate_csv,
    validate_dataframe,
)


@pytest.fixture
def valid_sample_dict() -> Dict[str, Any]:
    """Dictionnaire synthétique conforme au schéma du dataset Bank Marketing."""
    return {
        "age": [35, 52, 28],
        "job": ["management", "technician", "blue-collar"],
        "marital": ["single", "married", "single"],
        "education": ["tertiary", "secondary", "primary"],
        "default": ["no", "no", "no"],
        "balance": [2143, 450, 120],
        "housing": ["yes", "no", "yes"],
        "loan": ["no", "yes", "no"],
        "contact": ["cellular", "telephone", "cellular"],
        "day": [5, 18, 22],
        "month": ["may", "aug", "nov"],
        "duration": [261, 150, 310],
        "campaign": [1, 2, 1],
        "pdays": [-1, 180, -1],
        "previous": [0, 2, 0],
        "poutcome": ["unknown", "success", "unknown"],
        "y": ["no", "yes", "no"],
    }


@pytest.fixture
def valid_dataframe(valid_sample_dict: Dict[str, Any]) -> pd.DataFrame:
    """Fixture retournant un DataFrame pandas valide."""
    return pd.DataFrame(valid_sample_dict)


# ==============================================================================
# 1. Un DataFrame valide
# ==============================================================================
def test_valid_dataframe(valid_dataframe: pd.DataFrame) -> None:
    """Vérifie qu'un DataFrame valide est correctement validé."""
    result = validate_dataframe(valid_dataframe)

    assert result.valid is True
    assert result.is_valid is True
    assert result.status == "valid"
    assert len(result.errors) == 0
    assert result.n_rows == 3
    assert result.n_cols == 17
    assert result.total_missing == 0
    assert len(result.missing_columns) == 0
    assert len(result.duplicate_columns) == 0


# ==============================================================================
# 2. Un DataFrame vide
# ==============================================================================
def test_empty_dataframe() -> None:
    """Vérifie le rejet d'un DataFrame vide (0 ligne ou 0 colonne)."""
    # DataFrame totalement vide
    df_empty = pd.DataFrame()
    res1 = validate_dataframe(df_empty)
    assert res1.valid is False
    assert any("vide" in err.lower() for err in res1.errors)

    # DataFrame avec colonnes mais sans ligne
    df_no_rows = pd.DataFrame(columns=REQUIRED_COLUMNS)
    res2 = validate_dataframe(df_no_rows)
    assert res2.valid is False
    assert any("vide" in err.lower() for err in res2.errors)


# ==============================================================================
# 3. Des colonnes obligatoires manquantes
# ==============================================================================
def test_missing_required_columns(valid_dataframe: pd.DataFrame) -> None:
    """Vérifie la détection de colonnes obligatoires manquantes."""
    df_missing = valid_dataframe.drop(columns=["age", "duration", "y"])
    result = validate_dataframe(df_missing)

    assert result.valid is False
    assert "age" in result.missing_columns
    assert "duration" in result.missing_columns
    assert "y" in result.missing_columns
    assert any("manquantes" in err.lower() for err in result.errors)


# ==============================================================================
# 4. Des colonnes dupliquées
# ==============================================================================
def test_duplicate_columns(valid_dataframe: pd.DataFrame) -> None:
    """Vérifie la détection de noms de colonnes dupliqués."""
    # Création d'un DataFrame avec une colonne dupliquée
    df_dup = pd.concat([valid_dataframe, valid_dataframe[["balance"]]], axis=1)
    result = validate_dataframe(df_dup)

    assert result.valid is False
    assert "balance" in result.duplicate_columns
    assert any("dupliqu" in err.lower() for err in result.errors)


# ==============================================================================
# 5. Des valeurs manquantes (NaN)
# ==============================================================================
def test_missing_values(valid_dataframe: pd.DataFrame) -> None:
    """Vérifie la détection des valeurs manquantes (NaN)."""
    df_na = valid_dataframe.copy()
    df_na.loc[0, "balance"] = np.nan
    df_na.loc[1, "job"] = np.nan

    result = validate_dataframe(df_na)

    assert result.valid is False
    assert "balance" in result.missing_values
    assert "job" in result.missing_values
    assert result.missing_values["balance"] == 1
    assert result.missing_values["job"] == 1
    assert result.total_missing == 2
    assert any("manquantes" in err.lower() for err in result.errors)


# ==============================================================================
# 6. Une cible 'y' contenant une valeur invalide
# ==============================================================================
def test_invalid_target_value(valid_dataframe: pd.DataFrame) -> None:
    """Vérifie qu'une valeur invalide dans la cible 'y' est rejetée sans modifier les données."""
    df_invalid_y = valid_dataframe.copy()
    df_invalid_y.loc[0, "y"] = "maybe"
    df_invalid_y.loc[1, "y"] = "oui"

    result = validate_dataframe(df_invalid_y)

    assert result.valid is False
    assert any("cible" in err.lower() and "'y'" in err for err in result.errors)
    # Vérifie que les données d'origine n'ont pas été modifiées silencieusement
    assert df_invalid_y.loc[0, "y"] == "maybe"
    assert df_invalid_y.loc[1, "y"] == "oui"


# ==============================================================================
# 7. Des valeurs non numériques dans une colonne numérique
# ==============================================================================
def test_non_numeric_values_in_numeric_column(valid_dataframe: pd.DataFrame) -> None:
    """Vérifie la détection de valeurs textuelles dans une colonne numérique."""
    df_bad_type = valid_dataframe.copy()
    # Conversion en object avant assignation textuelle pour compatibilité pandas
    df_bad_type["age"] = df_bad_type["age"].astype(object)
    df_bad_type["duration"] = df_bad_type["duration"].astype(object)
    df_bad_type.loc[0, "age"] = "trente-cinq"
    df_bad_type.loc[1, "duration"] = "invalid_duration"

    result = validate_dataframe(df_bad_type)

    assert result.valid is False
    assert any("age" in err and "non numérique" in err.lower() for err in result.errors)
    assert any("duration" in err and "non numérique" in err.lower() for err in result.errors)


# ==============================================================================
# 8. Des valeurs infinies (+inf / -inf)
# ==============================================================================
def test_infinite_values(valid_dataframe: pd.DataFrame) -> None:
    """Vérifie la détection de valeurs infinies dans les colonnes numériques."""
    df_inf = valid_dataframe.copy()
    # Conversion en float pour permettre l'insertion de np.inf sans avertissement de cast
    df_inf["balance"] = df_inf["balance"].astype(float)
    df_inf["pdays"] = df_inf["pdays"].astype(float)
    df_inf.loc[0, "balance"] = np.inf
    df_inf.loc[1, "pdays"] = -np.inf

    result = validate_dataframe(df_inf)

    assert result.valid is False
    assert any("balance" in err and "infinie" in err.lower() for err in result.errors)
    assert any("pdays" in err and "infinie" in err.lower() for err in result.errors)


# ==============================================================================
# 9. Un CSV séparé par des points-virgules
# ==============================================================================
def test_csv_semicolon_separated(tmp_path: Path, valid_dataframe: pd.DataFrame) -> None:
    """Vérifie le chargement et la validation d'un CSV séparé par des points-virgules."""
    csv_file = tmp_path / "bank_semicolon.csv"
    valid_dataframe.to_csv(csv_file, sep=";", index=False)

    # Détection automatique du séparateur
    sep = detect_separator(csv_file)
    assert sep == ";"

    # Chargement
    loaded_df = load_csv(csv_file)
    assert loaded_df.shape == valid_dataframe.shape
    assert list(loaded_df.columns) == list(valid_dataframe.columns)

    # Validation directe du fichier
    result = validate_csv(csv_file)
    assert result.valid is True
    assert result.n_rows == len(valid_dataframe)


# ==============================================================================
# 10. Un fichier inexistant
# ==============================================================================
def test_nonexistent_file() -> None:
    """Vérifie la gestion des erreurs lorsqu'un fichier n'existe pas."""
    nonexistent = "path/to/nonexistent_dataset.csv"

    # load_csv lève FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_csv(nonexistent)

    # validate_csv retourne un ValidationResult invalide sans lever d'exception non gérée
    result = validate_csv(nonexistent)
    assert result.valid is False
    assert len(result.errors) > 0
    assert any("n'existe pas" in err.lower() for err in result.errors)


# ==============================================================================
# 11. Un fichier vide ou mal formé
# ==============================================================================
def test_empty_or_malformed_file(tmp_path: Path) -> None:
    """Vérifie la gestion des fichiers vides, contenant uniquement des espaces ou mal formés."""
    # Fichier vide de 0 octet
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError) as exc1:
        load_csv(empty_file)
    assert "vide" in str(exc1.value).lower()

    res_empty = validate_csv(empty_file)
    assert res_empty.valid is False
    assert any("vide" in err.lower() for err in res_empty.errors)

    # Fichier avec uniquement des espaces
    spaces_file = tmp_path / "spaces.csv"
    spaces_file.write_text("   \n\t\n  \n", encoding="utf-8")

    with pytest.raises(ValueError) as exc2:
        load_csv(spaces_file)
    assert "vide" in str(exc2.value).lower()

    # Fichier mal formé (lignes au format cassé / colonnes incohérentes)
    malformed_file = tmp_path / "malformed.csv"
    malformed_file.write_text(
        'age;job;balance\n30;"management";1000\n40;technician;200;extra;excess\n',
        encoding="utf-8",
    )
    res_malformed = validate_csv(malformed_file)
    assert res_malformed.valid is False


# ==============================================================================
# 12. Un dataset contenant des valeurs 'unknown'
# ==============================================================================
def test_dataset_with_unknown_values(tmp_path: Path, valid_dataframe: pd.DataFrame) -> None:
    """Vérifie que 'unknown' est préservé, comptabilisé et ne rend pas le dataset invalide."""
    df_unknown = valid_dataframe.copy()
    df_unknown.loc[0, "job"] = "unknown"
    df_unknown.loc[0, "education"] = "unknown"
    df_unknown.loc[1, "contact"] = "unknown"
    df_unknown.loc[:, "poutcome"] = ["unknown", "success", "failure"]

    csv_file = tmp_path / "unknown_sample.csv"
    df_unknown.to_csv(csv_file, sep=";", index=False)

    # Chargement sans conversion en NaN
    loaded_df = load_csv(csv_file)
    assert (loaded_df["job"] == "unknown").sum() == 1
    assert (loaded_df["education"] == "unknown").sum() == 1
    assert loaded_df["job"].isna().sum() == 0
    assert loaded_df["education"].isna().sum() == 0

    # Validation : ne doit PAS être rejeté (valide avec avertissements)
    result = validate_dataframe(loaded_df)
    assert result.valid is True
    assert result.unknown_values.get("job") == 1
    assert result.unknown_values.get("education") == 1
    assert result.unknown_values.get("contact") == 1
    assert result.unknown_values.get("poutcome") == 1
    assert len(result.warnings) >= 4
    assert any("unknown" in warn.lower() for warn in result.warnings)


# ==============================================================================
# Tests complémentaires : Métier, CLI, Formats
# ==============================================================================
def test_business_edge_cases_accepted(valid_dataframe: pd.DataFrame) -> None:
    """Vérifie que les valeurs métier légitimes (pdays=-1, duration=0) ne sont pas rejetées."""
    df_edge = valid_dataframe.copy()
    df_edge.loc[0, "duration"] = 0
    df_edge.loc[0, "pdays"] = -1
    df_edge.loc[0, "balance"] = -500  # Solde bancaire négatif (découvert légitime)

    result = validate_dataframe(df_edge)
    assert result.valid is True
    assert len(result.errors) == 0


def test_non_dataframe_input() -> None:
    """Vérifie le comportement si l'entrée n'est pas un DataFrame pandas."""
    result = validate_dataframe([{"age": 30}])  # type: ignore[arg-type]
    assert result.valid is False
    assert any("dataframe" in err.lower() for err in result.errors)


def test_comma_separated_csv(tmp_path: Path, valid_dataframe: pd.DataFrame) -> None:
    """Vérifie le fonctionnement avec un CSV séparé par des virgules."""
    csv_file = tmp_path / "bank_comma.csv"
    valid_dataframe.to_csv(csv_file, sep=",", index=False)

    sep = detect_separator(csv_file)
    assert sep == ","

    result = validate_csv(csv_file)
    assert result.valid is True
    assert result.n_rows == 3


def test_validation_result_serialization(valid_dataframe: pd.DataFrame) -> None:
    """Vérifie les méthodes summary() et to_dict() de ValidationResult."""
    result = validate_dataframe(valid_dataframe)

    d = result.to_dict()
    assert isinstance(d, dict)
    assert d["status"] == "valid"
    assert d["valid"] is True
    assert d["n_rows"] == 3
    assert d["n_cols"] == 17

    summary = result.summary()
    assert "[VALIDE]" in summary
    assert "3 ligne(s)" in summary


def test_cli_execution(tmp_path: Path, valid_dataframe: pd.DataFrame) -> None:
    """Vérifie le code de retour du point d'entrée CLI main()."""
    # 1. Fichier valide -> code 0
    valid_file = tmp_path / "cli_valid.csv"
    valid_dataframe.to_csv(valid_file, sep=";", index=False)
    exit_code_valid = main(["--path", str(valid_file), "--separator", ";"])
    assert exit_code_valid == 0

    # 2. Fichier invalide -> code 1
    invalid_file = tmp_path / "cli_invalid.csv"
    invalid_df = valid_dataframe.drop(columns=["age"])
    invalid_df.to_csv(invalid_file, sep=";", index=False)
    exit_code_invalid = main(["--path", str(invalid_file)])
    assert exit_code_invalid == 1




def test_duplicate_rows_detected(valid_dataframe: pd.DataFrame) -> None:
    """Une ligne dupliquée est signalée en avertissement, sans bloquer."""
    assert validate_dataframe(valid_dataframe).duplicate_rows == 0

    df = pd.concat([valid_dataframe, valid_dataframe.iloc[[0]]], ignore_index=True)
    result = validate_dataframe(df)
    assert result.valid is True
    assert result.duplicate_rows == 1
    assert result.to_dict()["duplicate_rows"] == 1
    assert any("dupliqu" in w.lower() for w in result.warnings)