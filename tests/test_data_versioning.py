"""Tests du versionnement SHA-256."""

from pathlib import Path

import pytest

from src.data.data_versioning import compute_sha256


def test_known_sha256(tmp_path: Path) -> None:
    """Vecteur de test officiel : SHA-256("abc")."""
    f = tmp_path / "abc.txt"
    f.write_bytes(b"abc")
    assert compute_sha256(f) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_hash_is_deterministic_and_sensitive(tmp_path: Path) -> None:
    """Même contenu => même hash ; un octet modifié => hash différent."""
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    c = tmp_path / "c.csv"
    a.write_bytes(b"age;y\n30;no\n")
    b.write_bytes(b"age;y\n30;no\n")
    c.write_bytes(b"age;y\n31;no\n")
    assert compute_sha256(a) == compute_sha256(b)
    assert compute_sha256(a) != compute_sha256(c)


def test_chunk_size_does_not_change_hash(tmp_path: Path) -> None:
    """La lecture par blocs ne doit pas influencer le résultat."""
    f = tmp_path / "data.bin"
    f.write_bytes(b"x" * 10_000)
    assert compute_sha256(f, chunk_size=7) == compute_sha256(f)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        compute_sha256(tmp_path / "absent.csv")