"""Préparation des données Bank Marketing : nettoyage, séparation stratifiée,
écriture des fichiers préparés et de leurs métadonnées.

Aucun encodage ni normalisation ici : ces transformations sont apprises
uniquement sur le jeu d'entraînement, dans le Pipeline scikit-learn de
l'Agent Training, pour éviter toute fuite de données.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.data_validation import TARGET_COLUMN, load_csv, validate_dataframe
from src.data.data_versioning import compute_sha256

# Colonnes connues seulement après l'appel : fuite de données si conservées
LEAKAGE_COLUMNS: List[str] = ["duration"]
DEFAULT_TEST_SIZE: float = 0.2
DEFAULT_RANDOM_STATE: int = 42

# Format des fichiers produits (identique sur Windows et Linux => même SHA-256)
METADATA_SCHEMA_VERSION: str = "1.0"
OUTPUT_SEPARATOR: str = ","
OUTPUT_ENCODING: str = "utf-8"
OUTPUT_LINE_TERMINATOR: str = "\n"


@dataclass
class CleaningReport:
    """Trace de ce que le nettoyage a modifié."""

    n_rows_before: int
    n_rows_after: int
    duplicates_removed: int
    dropped_columns: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def clean_dataframe(
    df: pd.DataFrame,
    leakage_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, CleaningReport]:
    """Supprime les lignes dupliquées et les colonnes à risque de fuite.

    Le DataFrame d'origine n'est jamais modifié : une copie nettoyée est renvoyée.
    """
    if leakage_columns is None:
        leakage_columns = LEAKAGE_COLUMNS

    n_before = len(df)
    cleaned = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = n_before - len(cleaned)

    dropped = [col for col in leakage_columns if col in cleaned.columns]
    cleaned = cleaned.drop(columns=dropped)

    report = CleaningReport(
        n_rows_before=n_before,
        n_rows_after=len(cleaned),
        duplicates_removed=duplicates_removed,
        dropped_columns=dropped,
    )
    return cleaned, report


def split_dataset(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sépare le dataset en train/test en conservant la proportion de la cible.

    Raises:
        ValueError: si la cible est absente ou si test_size n'est pas dans ]0, 1[.
    """
    if target_column not in df.columns:
        raise ValueError(f"La colonne cible '{target_column}' est absente du DataFrame.")
    if not 0 < test_size < 1:
        raise ValueError(f"test_size doit être strictement entre 0 et 1 (reçu : {test_size}).")

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_column],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def _target_distribution(df: pd.DataFrame, target_column: str) -> Dict[str, int]:
    """Nombre d'exemples par classe de la cible."""
    return {str(k): int(v) for k, v in df[target_column].value_counts().items()}


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    """Écrit un JSON lisible, en UTF-8, avec des fins de ligne Unix."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def prepare_dataset(
    raw_path: Union[str, Path],
    output_dir: Union[str, Path] = "artifacts/data",
    separator: Optional[str] = ";",
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Dict[str, Any]:
    """Valide, versionne, nettoie et sépare le dataset brut, puis écrit les fichiers.

    Fichiers produits dans <output_dir>/<sha256 du fichier brut>/ :
    train.csv, test.csv, metadata.json, data_report.json.

    Returns:
        Le dictionnaire des métadonnées (identique au contenu de metadata.json).

    Raises:
        FileNotFoundError: si le fichier brut n'existe pas.
        ValueError: si le fichier est illisible ou si la validation échoue.
    """
    raw_path = Path(raw_path)

    # 1. Chargement et validation (une erreur bloquante arrête tout)
    df = load_csv(raw_path, separator=separator)
    validation = validate_dataframe(df)
    if not validation.valid:
        raise ValueError("Dataset invalide : " + " | ".join(validation.errors))

    # 2. Versionnement du fichier brut
    raw_sha256 = compute_sha256(raw_path)

    # 3. Nettoyage puis séparation stratifiée
    cleaned, cleaning_report = clean_dataframe(df)
    train_df, test_df = split_dataset(
        cleaned, test_size=test_size, random_state=random_state
    )

    # 4. Écriture des fichiers préparés
    out_dir = Path(output_dir) / raw_sha256
    out_dir.mkdir(parents=True, exist_ok=True)

    files: Dict[str, Dict[str, Any]] = {}
    for name, part in (("train", train_df), ("test", test_df)):
        file_path = out_dir / f"{name}.csv"
        part.to_csv(
            file_path,
            index=False,
            sep=OUTPUT_SEPARATOR,
            encoding=OUTPUT_ENCODING,
            lineterminator=OUTPUT_LINE_TERMINATOR,
        )
        files[name] = {
            "path": file_path.name,
            "sha256": compute_sha256(file_path),
            "n_rows": int(len(part)),
            "target_distribution": _target_distribution(part, TARGET_COLUMN),
        }

    # 5. Métadonnées (contrat avec les autres agents)
    metadata: Dict[str, Any] = {
        "schema_version": METADATA_SCHEMA_VERSION,
        "dataset_name": "bank-marketing",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw": {
            "file_name": raw_path.name,
            "sha256": raw_sha256,
            "n_rows": int(validation.n_rows),
            "n_cols": int(validation.n_cols),
            "target_distribution": _target_distribution(df, TARGET_COLUMN),
        },
        "validation": {
            "valid": validation.valid,
            "n_warnings": len(validation.warnings),
            "duplicate_rows": validation.duplicate_rows,
            "unknown_values": dict(validation.unknown_values),
        },
        "cleaning": cleaning_report.to_dict(),
        "split": {
            "method": "stratified_train_test_split",
            "stratify_column": TARGET_COLUMN,
            "test_size": test_size,
            "random_state": random_state,
        },
        "target_column": TARGET_COLUMN,
        "feature_columns": [c for c in cleaned.columns if c != TARGET_COLUMN],
        "format": {
            "separator": OUTPUT_SEPARATOR,
            "encoding": OUTPUT_ENCODING,
            "line_terminator": "LF",
        },
        "files": files,
    }

    _write_json(out_dir / "metadata.json", metadata)
    _write_json(out_dir / "data_report.json", validation.to_dict())
    return metadata


def main(argv: Optional[List[str]] = None) -> int:
    """Point d'entrée en ligne de commande.

    Usage:
        python -m src.data.data_preparation [--path PATH] [--output-dir DIR]
    """
    parser = argparse.ArgumentParser(description="Préparation du dataset Bank Marketing.")
    parser.add_argument("--path", default="data/raw/bank-full.csv")
    parser.add_argument("--separator", "-s", default=";")
    parser.add_argument("--output-dir", default="artifacts/data")
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    args = parser.parse_args(argv)

    try:
        metadata = prepare_dataset(
            args.path,
            output_dir=args.output_dir,
            separator=args.separator,
            test_size=args.test_size,
            random_state=args.random_state,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ECHEC] {exc}", file=sys.stderr)
        return 1

    out_dir = Path(args.output_dir) / metadata["raw"]["sha256"]
    print(f"[OK] Fichiers écrits dans : {out_dir}")
    print(json.dumps(
        {
            "raw_sha256": metadata["raw"]["sha256"],
            "train": metadata["files"]["train"],
            "test": metadata["files"]["test"],
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())