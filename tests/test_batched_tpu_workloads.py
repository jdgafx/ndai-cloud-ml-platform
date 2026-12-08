import json
import os
import subprocess
import sys

import numpy as np
import pytest

from cloud_ml_platform.balance_fuzzer import fuzz
from cloud_ml_platform.neural_ik_trainer import train as train_ik
from cloud_ml_platform.rl_league_6v6 import train as train_league
from cloud_ml_platform.sh_light_baker import bake


def assert_finite_tree(value):
    if isinstance(value, dict):
        for child in value.values():
            assert_finite_tree(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            assert_finite_tree(child)
    elif isinstance(value, (float, np.floating)):
        assert np.isfinite(value)


def test_sh_light_baker_real_bfloat16_jit_vmap_schema():
    result = bake(probe_count=12, seed=7)
    assert result["schema"] == "blocktopia-sh-probes-v1"
    assert result["precision"] == "bfloat16"
    assert result["grid_shape"] == [12, 3, 9]
    assert len(result["quantized_grid"]) == 12 * 3 * 9
    assert len(result["probes"]) == 12
    assert_finite_tree(result)
    assert len(json.dumps(result)) > 100
    with pytest.raises(ValueError):
        bake(probe_count=7)


def test_6v6_league_real_bfloat16_jit_vmap_and_compact_policy():
    result = train_league(games=48, seed=11)
    assert result["schema"] == "blocktopia-6v6-policy-league-v1"
    assert result["precision"] == "bfloat16"
    assert result["roster_size"] == 6
    assert result["roles"] == ["brawler", "flanker", "defender", "sniper"]
    assert len(result["opponent_styles"]) >= 4
    assert result["policy"]["shape"] == [6, 4]
    assert len(result["policy"]["agent_roles"]) == 6
    assert sum(result["wins"]) == 48
    assert len(json.dumps(result, separators=(",", ":")).encode()) <= 80 * 1024
    assert_finite_tree(result)


def test_100k_balance_fuzzer_real_bfloat16_jit_vmap():
    result = fuzz(seed=13)
    assert result["schema"] == "blocktopia-balance-patch-v1"
    assert result["precision"] == "bfloat16"
    assert result["matches"] == 100_000
    assert set(result["weapon_patch"]) == {"pulse", "scatter", "rail", "arc", "burst", "blade"}
    assert set(result["spawn_trap"]) >= {"observed_rate", "flagged"}
    assert set(result["ttk_seconds_by_weapon"]) == {"pulse", "scatter", "rail", "arc", "burst", "blade"}
    assert {row["weapon"] for row in result["ttk_outliers"]} <= set(result["weapon_patch"])
    assert .42 <= result["aggregate_win_rate"] <= .58
    assert_finite_tree(result)
    with pytest.raises(ValueError):
        fuzz(matches=999)


def test_neural_ik_real_bfloat16_jit_training_and_size():
    result = train_ik(samples=256, epochs=20, seed=19)
    assert result["schema"] == "blocktopia-neural-ik-v1"
    assert result["precision"] == "bfloat16"
    assert result["hidden_units"] == 24
    assert len(result["parameters"]) == 4
    assert result["serialized_bytes"] < 25 * 1024
    assert result["training_mse"] >= 0
    assert_finite_tree(result)


def test_all_workload_clis_write_real_artifacts(tmp_path):
    root = os.path.dirname(os.path.dirname(__file__))
    cases = [
        ("sh_light_baker.py", "baked_sh_probes.json", ["--probe-count", "8"]),
        ("rl_league_6v6.py", "league_policies_6v6.json", ["--games", "32"]),
        ("balance_fuzzer.py", "balance_patch.json", []),
        ("neural_ik_trainer.py", "neural_ik_weights.json", ["--samples", "128", "--epochs", "2"]),
    ]
    env = {**os.environ, "PYTHONPATH": os.path.join(root, "src")}
    for script, artifact, extra in cases:
        out_dir = tmp_path / script.removesuffix(".py")
        subprocess.run([sys.executable, os.path.join(root, "src", "cloud_ml_platform", script),
                        "--out-dir", str(out_dir), *extra], cwd=root, env=env,
                       check=True, capture_output=True, text=True, timeout=180)
        payload = json.loads((out_dir / artifact).read_text(encoding="utf-8"))
        assert payload["precision"] == "bfloat16"
        assert_finite_tree(payload)
