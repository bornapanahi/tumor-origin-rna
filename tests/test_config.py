from pathlib import Path

import pytest

from tumor_origin.config import ConfigError, CVConfig, config_from_dict, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_default_config_loads() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "default.toml", base_dir=REPO_ROOT)
    assert cfg.seed == 42
    assert cfg.data.expected_n_samples == 801
    assert cfg.data.expected_n_genes == 20531
    assert cfg.data.expected_classes == ("BRCA", "COAD", "KIRC", "LUAD", "PRAD")
    assert cfg.data.expression_path.is_absolute()
    assert cfg.cv.outer_folds == 5
    assert cfg.data.expected_class_counts is not None
    assert sum(cfg.data.expected_class_counts.values()) == 801
    assert cfg.data.labels_sha256 is not None


def test_relative_paths_resolve_against_base(tmp_path: Path) -> None:
    cfg = config_from_dict(
        {"data": {"expression_path": "a.csv", "labels_path": "b.csv"}}, base_dir=tmp_path
    )
    assert cfg.data.expression_path == tmp_path / "a.csv"


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"data": {"labels_path": "b.csv"}},
        {"data": {"expression_path": "a.csv", "labels_path": "b.csv"}, "seed": -3},
        {"data": {"expression_path": "a.csv", "labels_path": "b.csv", "expected_n_genes": 0}},
        {"data": {"expression_path": "a.csv", "labels_path": "b.csv", "labels_sha256": "xyz"}},
        {
            "data": {
                "expression_path": "a.csv",
                "labels_path": "b.csv",
                "expected_class_counts": {"BRCA": -1},
            }
        },
    ],
)
def test_invalid_configs_raise(raw: dict[str, object]) -> None:
    with pytest.raises(ConfigError):
        config_from_dict(raw)


def test_cv_folds_must_be_at_least_two() -> None:
    with pytest.raises(ConfigError):
        CVConfig(outer_folds=1)


def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.toml")
