"""Le jeu simulé respecte le schéma de bank-full.csv et passe la validation de l'Agent Data."""

from src.data.data_validation import validate_dataframe
from src.data.simulated_dataset import simulate


def test_simulated_dataset_has_the_real_schema_and_is_reproducible() -> None:
    df = simulate(n=500, seed=1)
    assert list(df.columns)[-1] == "y"
    assert set(df["y"]) == {"yes", "no"}
    assert df.equals(simulate(n=500, seed=1))


def test_simulated_dataset_passes_data_validation() -> None:
    result = validate_dataframe(simulate(n=500, seed=1))
    assert result.valid is True, result.errors
