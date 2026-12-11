"""Module de validation des données pour Bank Marketing MLOps.

Fournit des fonctions pour le chargement sécurisé, la validation du schéma,
la détection d'anomalies (valeurs manquantes, infinies, types, doublons)
et l'édition d'un rapport structuré pour le pipeline MLOps et CI/CD.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Set, Union

import numpy as np
import pandas as pd


# Schéma attendu pour le dataset Bank Marketing (UCI / bank-full.csv)
REQUIRED_COLUMNS: List[str] = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "y",
]

NUMERIC_COLUMNS: List[str] = [
    "age",
    "balance",
    "day",
    "duration",
    "campaign",
    "pdays",
    "previous",
]

CATEGORICAL_COLUMNS: List[str] = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
    "y",
]

TARGET_COLUMN: str = "y"
VALID_TARGET_VALUES: Set[str] = {"yes", "no"}

# Valeurs courantes de référence pour avertissements non bloquants
KNOWN_CATEGORICAL_VALUES: Dict[str, Set[str]] = {
    "default": {"yes", "no", "unknown"},
    "housing": {"yes", "no", "unknown"},
    "loan": {"yes", "no", "unknown"},
    "contact": {"cellular", "telephone", "unknown"},
    "month": {
        "jan", "feb", "mar", "apr", "may", "jun",
        "jul", "aug", "sep", "oct", "nov", "dec"
    },
    "marital": {"married", "single", "divorced", "unknown"},
    "education": {"primary", "secondary", "tertiary", "unknown"},
    "poutcome": {"success", "failure", "other", "unknown"},
}


@dataclass
class ValidationResult:
    """Résultat structuré d'une étape de validation de données."""

    valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    n_rows: int = 0
    n_cols: int = 0
    missing_values: Dict[str, int] = field(default_factory=dict)
    missing_columns: List[str] = field(default_factory=list)
    duplicate_columns: List[str] = field(default_factory=list)
    unknown_values: Dict[str, int] = field(default_factory=dict)
    duplicate_rows: int = 0

    @property
    def is_valid(self) -> bool:
        """Alias booléen indiquant si la validation a réussi."""
        return self.valid

    @property
    def status(self) -> str:
        """Statut textuel de la validation : 'valid' ou 'invalid'."""
        return "valid" if self.valid else "invalid"

    @property
    def total_missing(self) -> int:
        """Nombre total de valeurs manquantes (NaN / Null)."""
        return sum(self.missing_values.values())

    def to_dict(self) -> Dict[str, Any]:
        """Convertit le résultat en dictionnaire sérialisable."""
        return {
            "status": self.status,
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "missing_values": dict(self.missing_values),
            "total_missing": self.total_missing,
            "missing_columns": list(self.missing_columns),
            "duplicate_columns": list(self.duplicate_columns),
            "unknown_values": dict(self.unknown_values),
            "duplicate_rows": self.duplicate_rows,
            
        }

    def summary(self) -> str:
        """Produit un rapport lisible et formaté de la validation."""
        sep_line = "=" * 70
        sub_sep = "-" * 70
        status_symbol = "[VALIDE]" if self.valid else "[INVALIDE]"

        lines = [
            sep_line,
            "RAPPORT DE VALIDATION DES DONNEES - BANK MARKETING",
            sep_line,
            f"Statut global          : {status_symbol} ({self.status})",
            f"Dimensions             : {self.n_rows} ligne(s) x {self.n_cols} colonne(s)",
            f"Valeurs manquantes NaN : {self.total_missing}",
            f"Lignes dupliquees      : {self.duplicate_rows}",
            f"Erreurs bloquantes     : {len(self.errors)}",
            f"Avertissements         : {len(self.warnings)}",
        ]

        if self.missing_columns:
            lines.append(f"Colonnes manquantes    : {', '.join(self.missing_columns)}")
        if self.duplicate_columns:
            lines.append(f"Colonnes dupliquees    : {', '.join(self.duplicate_columns)}")

        if self.errors:
            lines.append(sub_sep)
            lines.append("ERREURS BLOQUANTES :")
            for err in self.errors:
                lines.append(f"  * {err}")

        if self.warnings:
            lines.append(sub_sep)
            lines.append("AVERTISSEMENTS :")
            for warn in self.warnings:
                lines.append(f"  * {warn}")

        if self.unknown_values:
            lines.append(sub_sep)
            lines.append("VALEURS 'UNKNOWN' DETECTEES (CATEGORIES VALIDES) :")
            for col, count in self.unknown_values.items():
                pct = (count / self.n_rows * 100) if self.n_rows > 0 else 0.0
                lines.append(f"  * {col}: {count} ({pct:.2f}%)")

        lines.append(sep_line)
        return "\n".join(lines)


def detect_separator(
    file_path: Union[str, Path],
    encoding: str = "utf-8",
    sample_size: int = 8192,
) -> str:
    """Détecte prudemment le séparateur d'un fichier CSV.

    Vérifie la cohérence du séparateur sur les premières lignes pour éviter
    de deviner silencieusement un format incorrect.

    Args:
        file_path: Chemin du fichier CSV.
        encoding: Encodage du fichier (défaut: utf-8).
        sample_size: Taille maximale en octets de l'échantillon analysé.

    Returns:
        Le séparateur détecté (ex: ';' ou ',').

    Raises:
        FileNotFoundError: Si le fichier n'existe pas.
        ValueError: Si le fichier est vide ou si aucun séparateur fiable n'est trouvé.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Le fichier '{file_path}' n'existe pas.")
    if not path.is_file():
        raise ValueError(f"Le chemin '{file_path}' n'est pas un fichier régulier.")

    try:
        with open(path, "r", encoding=encoding, errors="replace") as f:
            sample = f.read(sample_size)
    except Exception as exc:
        raise ValueError(f"Impossible de lire le fichier '{file_path}': {exc}") from exc

    if not sample or not sample.strip():
        raise ValueError(f"Le fichier '{file_path}' est vide ou ne contient que des espaces.")

    # Candidats usuels
    candidates = [";", ",", "\t", "|"]

    # 1. Tentative avec csv.Sniffer
    sniffer_delim: Optional[str] = None
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=";,\t|")
        sniffer_delim = dialect.delimiter
    except Exception:
        sniffer_delim = None

    # 2. Validation de cohérence ligne par ligne
    lines = [line.strip() for line in sample.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Le fichier '{file_path}' ne contient aucune ligne valide.")

    def count_delim_columns(delimiter: str) -> List[int]:
        """Retourne le nombre de colonnes par ligne avec le délimiteur donné."""
        counts: List[int] = []
        for line in lines[:10]:
            try:
                reader = csv.reader([line], delimiter=delimiter)
                row = next(reader)
                counts.append(len(row))
            except Exception:
                return []
        return counts

    # Vérification prioritaire du délimiteur trouvé par sniffer
    if sniffer_delim and sniffer_delim in candidates:
        counts = count_delim_columns(sniffer_delim)
        if len(counts) >= 1 and counts[0] > 1 and len(set(counts)) == 1:
            return sniffer_delim

    # Évaluation de chaque candidat
    viable: List[tuple[str, int]] = []
    for cand in candidates:
        counts = count_delim_columns(cand)
        if counts and len(set(counts)) == 1 and counts[0] > 1:
            viable.append((cand, counts[0]))

    if len(viable) == 1:
        return viable[0][0]

    if len(viable) > 1:
        # Trier par nombre de colonnes décroissant (souvent le bon délimiteur)
        viable.sort(key=lambda x: x[1], reverse=True)
        # S'il y a un gagnant clair en nombre de colonnes
        if viable[0][1] > viable[1][1]:
            return viable[0][0]

    raise ValueError(
        f"Impossible de déterminer le séparateur CSV de manière fiable pour '{file_path}'. "
        "Veuillez spécifier explicitement le séparateur (ex: separator=';' ou separator=',')."
    )


def load_csv(
    file_path: Union[str, Path],
    separator: Optional[str] = None,
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """Charge un fichier CSV avec pandas de manière sécurisée et sans altération.

    Args:
        file_path: Chemin du fichier CSV local.
        separator: Séparateur explicite (ex: ';' ou ','). Si None, une détection
            prudente est effectuée.
        encoding: Encodage du fichier (défaut: utf-8).

    Returns:
        pd.DataFrame: Les données chargées avec les valeurs 'unknown' conservées.

    Raises:
        FileNotFoundError: Si le fichier n'existe pas.
        ValueError: Si le fichier est vide, illisible, mal formé ou présente un format incohérent.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Le fichier '{file_path}' n'existe pas.")
    if not path.is_file():
        raise ValueError(f"Le chemin '{file_path}' n'est pas un fichier régulier.")

    if path.stat().st_size == 0:
        raise ValueError(f"Le fichier '{file_path}' est vide (0 octet).")

    sep = separator
    if sep is None:
        sep = detect_separator(path, encoding=encoding)

    try:
        # keep_default_na=True pour détecter les vrais NaN,
        # na_values=None pour ne jamais convertir 'unknown' en NaN
        df = pd.read_csv(
            path,
            sep=sep,
            encoding=encoding,
            keep_default_na=True,
            na_values=None,
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Le fichier CSV '{file_path}' est vide.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Le fichier CSV '{file_path}' est mal formé : {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Erreur lors de la lecture du fichier '{file_path}': {exc}") from exc

    if df.empty or df.shape[0] == 0:
        raise ValueError(f"Le fichier CSV '{file_path}' ne contient aucune ligne de données.")

    # Détection de séparation erronée (ex: 1 seule colonne contenant des séparateurs non découpés)
    if df.shape[1] == 1 and (";" in df.columns[0] or "," in df.columns[0]):
        raise ValueError(
            f"Le fichier CSV '{file_path}' a été chargé avec une seule colonne ({df.columns[0]}). "
            f"Le séparateur utilisé ('{sep}') est probablement incorrect."
        )

    return df


def validate_dataframe(
    df: Any,
    required_columns: Optional[List[str]] = None,
    numeric_columns: Optional[List[str]] = None,
    categorical_columns: Optional[List[str]] = None,
    target_column: str = TARGET_COLUMN,
    valid_target_values: Optional[Set[str]] = None,
) -> ValidationResult:
    """Valide la structure, le schéma et le contenu d'un DataFrame.

    Effectue des vérifications exhaustives et non destructives :
    - Présence des colonnes obligatoires
    - Absence de colonnes dupliquées
    - Détection des valeurs manquantes (NaN)
    - Détection des valeurs non numériques et infinies dans les colonnes numériques
    - Intégrité de la variable cible 'y' (doit être 'yes' ou 'no')
    - Comptabilisation des valeurs 'unknown' (signalées sans altération)

    Args:
        df: DataFrame pandas à valider.
        required_columns: Liste des colonnes obligatoires (défaut: REQUIRED_COLUMNS).
        numeric_columns: Liste des colonnes numériques attendues (défaut: NUMERIC_COLUMNS).
        categorical_columns: Liste des colonnes catégorielles attendues (défaut: CATEGORICAL_COLUMNS).
        target_column: Nom de la colonne cible (défaut: 'y').
        valid_target_values: Valeurs valides pour la cible (défaut: {'yes', 'no'}).

    Returns:
        ValidationResult: Résultat structuré contenant erreurs et avertissements.
    """
    if required_columns is None:
        required_columns = REQUIRED_COLUMNS
    if numeric_columns is None:
        numeric_columns = NUMERIC_COLUMNS
    if categorical_columns is None:
        categorical_columns = CATEGORICAL_COLUMNS
    if valid_target_values is None:
        valid_target_values = VALID_TARGET_VALUES

    errors: List[str] = []
    warnings: List[str] = []
    missing_values: Dict[str, int] = {}
    unknown_values: Dict[str, int] = {}

    # 1. Vérification du type d'objet
    if not isinstance(df, pd.DataFrame):
        return ValidationResult(
            valid=False,
            errors=[f"L'objet fourni n'est pas un DataFrame pandas (type reçu : {type(df).__name__})."],
            warnings=[],
            n_rows=0,
            n_cols=0,
        )

    n_rows, n_cols = df.shape

    # 2. Vérification que le DataFrame n'est pas vide
    if n_rows == 0 or n_cols == 0:
        return ValidationResult(
            valid=False,
            errors=[f"Le DataFrame est vide (lignes: {n_rows}, colonnes: {n_cols})."],
            warnings=[],
            n_rows=n_rows,
            n_cols=n_cols,
        )

    # 3. Vérification des colonnes dupliquées
    duplicate_cols = [str(c) for c in df.columns[df.columns.duplicated()].unique()]
    if duplicate_cols:
        errors.append(f"Noms de colonnes dupliqués détectés : {duplicate_cols}")

    # 4. Vérification de la présence des colonnes obligatoires
    existing_cols_set = set(df.columns)
    missing_columns = [col for col in required_columns if col not in existing_cols_set]
    if missing_columns:
        errors.append(f"Colonnes obligatoires manquantes : {missing_columns}")

    # 5. Détection des valeurs manquantes (NaN / None)
    for col in df.columns.unique():
        col_data = df[col]
        if isinstance(col_data, pd.DataFrame):
            n_na = int(col_data.isna().sum().sum())
        else:
            n_na = int(col_data.isna().sum())

        if n_na > 0:
            missing_values[str(col)] = n_na

    if missing_values:
        errors.append(
            f"Valeurs manquantes (NaN) détectées dans {len(missing_values)} colonne(s) : {missing_values}"
        )
    # 5 bis. Détection des lignes entièrement dupliquées (non bloquant)
    duplicate_rows = 0
    if not duplicate_cols:
        duplicate_rows = int(df.duplicated().sum())
        if duplicate_rows > 0:
            pct = duplicate_rows / n_rows * 100
            warnings.append(
                f"{duplicate_rows} ligne(s) entièrement dupliquée(s) détectée(s) ({pct:.2f}%). "
                "Elles seront supprimées lors du nettoyage."
            )
    # 6. Vérification des colonnes numériques
    for col in numeric_columns:
        if col in existing_cols_set and col not in duplicate_cols:
            series = df[col]
            # Vérifier que les valeurs non-nulles sont bien convertibles en numérique
            non_null = series.dropna()
            numeric_conv = pd.to_numeric(non_null, errors="coerce")
            non_numeric_mask = numeric_conv.isna()

            if non_numeric_mask.any():
                count_invalid = int(non_numeric_mask.sum())
                samples = non_null[non_numeric_mask].iloc[:3].tolist()
                errors.append(
                    f"La colonne numérique '{col}' contient {count_invalid} valeur(s) non numérique(s) "
                    f"(exemples : {samples})."
                )
            else:
                # Vérifier la présence de valeurs infinies
                inf_mask = np.isinf(numeric_conv)
                if inf_mask.any():
                    count_inf = int(inf_mask.sum())
                    errors.append(
                        f"La colonne numérique '{col}' contient {count_inf} valeur(s) infinie(s) (+inf / -inf)."
                    )

    # 7. Vérification de la variable cible 'y'
    if target_column in existing_cols_set and target_column not in duplicate_cols:
        target_series = df[target_column]
        target_non_null = target_series.dropna()
        unique_targets = set(target_non_null.unique())
        invalid_targets = unique_targets - valid_target_values

        if invalid_targets:
            errors.append(
                f"La variable cible '{target_column}' contient des valeurs invalides : "
                f"{sorted(list(str(v) for v in invalid_targets))}. "
                f"Valeurs autorisées : {sorted(list(valid_target_values))}."
            )

    # 8. Analyse des colonnes catégorielles et détection des valeurs 'unknown'
    for col in df.columns.unique():
        if col in duplicate_cols:
            continue
        series = df[col]
        # Recherche des valeurs 'unknown'
        if isinstance(series, pd.Series):
            try:
                unknown_count = int((series == "unknown").sum())
                if unknown_count > 0:
                    unknown_values[str(col)] = unknown_count
                    pct = (unknown_count / n_rows * 100) if n_rows > 0 else 0.0
                    warnings.append(
                        f"La colonne '{col}' contient {unknown_count} valeur(s) 'unknown' ({pct:.2f}%)."
                    )
            except Exception:
                pass

    # Avertissements sur catégories inattendues (sans blocage arbitraire)
    for col, expected_cats in KNOWN_CATEGORICAL_VALUES.items():
        if col in existing_cols_set and col not in duplicate_cols and col != target_column:
            series = df[col].dropna()
            try:
                unique_vals = set(series.unique())
                unexpected = unique_vals - expected_cats
                if unexpected:
                    warnings.append(
                        f"La colonne catégorielle '{col}' comporte des valeurs inhabituelles : "
                        f"{sorted(list(str(v) for v in unexpected))}."
                    )
            except Exception:
                pass

    # Statut global : valide si aucune erreur bloquante
    is_valid = len(errors) == 0

    return ValidationResult(
        valid=is_valid,
        errors=errors,
        warnings=warnings,
        n_rows=n_rows,
        n_cols=n_cols,
        missing_values=missing_values,
        missing_columns=missing_columns,
        duplicate_columns=duplicate_cols,
        unknown_values=unknown_values,
        duplicate_rows=duplicate_rows,
    )


def validate_csv(
    file_path: Union[str, Path],
    separator: Optional[str] = None,
    encoding: str = "utf-8",
) -> ValidationResult:
    """Charge et valide un fichier CSV Bank Marketing.

    Capture les erreurs de lecture pour retourner un ValidationResult
    structuré sans faire crasher l'exécution.

    Args:
        file_path: Chemin du fichier CSV.
        separator: Séparateur explicite ou None pour auto-détection.
        encoding: Encodage du fichier (défaut: utf-8).

    Returns:
        ValidationResult: Résultat complet de la validation.
    """
    try:
        df = load_csv(file_path, separator=separator, encoding=encoding)
    except Exception as exc:
        return ValidationResult(
            valid=False,
            errors=[f"Échec du chargement du fichier CSV '{file_path}': {exc}"],
            warnings=[],
            n_rows=0,
            n_cols=0,
            missing_values={},
            missing_columns=[],
            duplicate_columns=[],
            unknown_values={},
        )

    return validate_dataframe(df)


def main(argv: Optional[List[str]] = None) -> int:
    """Point d'entrée exécutable en ligne de commande pour CI/CD et pipelines.

    Usage:
        python -m src.data.data_validation [--path PATH] [--separator SEP]

    Returns:
        0 si la validation réussit, 1 en cas d'erreur bloquante.
    """
    parser = argparse.ArgumentParser(
        description="Validation du dataset Bank Marketing pour pipeline MLOps."
    )
    parser.add_argument(
        "--path",
        type=str,
        default="data/raw/bank-full.csv",
        help="Chemin vers le fichier CSV (défaut: data/raw/bank-full.csv)",
    )
    parser.add_argument(
        "--separator",
        "-s",
        type=str,
        default=None,
        help="Séparateur CSV explicite (ex: ';'). Si omis, auto-détection prudente.",
    )
    args = parser.parse_args(argv)

    result = validate_csv(file_path=args.path, separator=args.separator)
    print(result.summary())

    return 0 if result.valid else 1


if __name__ == "__main__":
    sys.exit(main())
