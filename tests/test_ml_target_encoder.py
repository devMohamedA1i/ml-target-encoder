import json

from ml_target_encoder import FrequencyEncoder, TargetEncoder
from ml_target_encoder.cli import main


def test_smoothing_shrinks_rare_categories():
    categories = ["rare"] + ["common"] * 99
    targets = [1.0] + [0.0] * 99
    encoder = TargetEncoder(smoothing=10).fit(categories, targets)
    # global mean 0.01; rare category shrinks strongly toward it
    assert encoder.transform(["rare"])[0] < 0.2
    assert encoder.transform(["unseen"])[0] == encoder.global_mean_


def test_oof_differs_from_full_fit():
    categories = ["a", "b"] * 5
    targets = [1, 0] * 5
    encoder = TargetEncoder(smoothing=1, n_splits=5)
    oof = encoder.fit_transform_oof(categories, targets)
    full = encoder.transform(categories)
    assert oof != full
    assert all(0.0 <= v <= 1.0 for v in oof)


def test_frequency():
    freq = FrequencyEncoder().fit(["a", "a", "b"])
    assert freq.transform(["a", "missing"]) == [2 / 3, 0.0]


def test_cli(tmp_path, capsys):
    data = tmp_path / "d.jsonl"
    data.write_text(
        "\n".join(
            json.dumps({"category": "a" if i % 2 else "b", "target": i % 2}) for i in range(6)
        )
    )
    assert main([str(data), "--format", "json"]) == 0
    assert '"global_mean"' in capsys.readouterr().out
