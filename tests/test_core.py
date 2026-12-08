import json
import sqlite3

import numpy as np
import pytest

from cloud_ml_platform.index import SQLiteIndex
from cloud_ml_platform.rl_policy import train as train_policy
from cloud_ml_platform.tpu_burst import build_plan
from cloud_ml_platform.vectors import cosine_similarity, normalize
from cloud_ml_platform.walkforward import train as train_walkforward


def test_vector_math():
    assert np.allclose(normalize([3, 4]), [0.6, 0.8])
    assert cosine_similarity([1, 0], [0.5, 0.5]) == pytest.approx(2**-0.5)
    with pytest.raises(ValueError):
        normalize([0, 0])


def test_sqlite_incremental_upsert_and_search(tmp_path):
    index = SQLiteIndex(tmp_path / "index.sqlite")
    assert index.upsert("a", "alpha", [1, 0]) is True
    assert index.upsert("a", "alpha", [1, 0]) is False
    assert index.upsert("b", "beta", [0, 1]) is True
    assert index.search([1, 0], 1)[0][:2] == ("a", "alpha")
    with sqlite3.connect(index.path) as db:
        assert db.execute("select count(*) from records").fetchone()[0] == 2


def test_tpu_dry_run_plan_safety(tmp_path):
    script = tmp_path / "train.py"
    script.write_text("print('training')\n")
    plan = build_plan(script, "v5litepod-8", "us-central1-a", 30)
    assert "--spot" in plan
    assert "--max-run-duration" in plan
    assert plan[plan.index("--accelerator-type") + 1] == "v5litepod-8"
    for accel, zone, mins in [("bad", "us-central1-a", 30), ("v5litepod-1", "bad/zone", 30), ("v5litepod-1", "us-central1-a", 61)]:
        with pytest.raises(ValueError):
            build_plan(script, accel, zone, mins)


def test_double_cleanup_requirement_is_documented():
    text = open("docs/TPU_V5E_RUNBOOK.md", encoding="utf-8").read().lower()
    assert "local process trap" in text and "remote deadline" in text and "verify deletion" in text


def test_walkforward_uses_explicit_series_and_holdout():
    prices = [100 + i * 0.7 + (i % 4) * 0.15 for i in range(80)]
    result = train_walkforward(prices)
    assert result["rows"] == 80
    assert result["holdout_observations"] > 0
    assert result["selected_window"] in (3, 5, 10)
    assert json.loads(json.dumps(result))["algorithm"] == "moving-average-regime-sweep-v1"


def test_policy_fit_uses_supplied_episode_rows():
    rows = [{"distance": float(i), "threat": float((i * 3) % 7), "reward": float(2 * i - (i * 3) % 7)} for i in range(12)]
    result = train_policy(rows)
    assert result["observations"] == len(rows)
    assert result["training_mse"] < 1e-20
    with pytest.raises(ValueError):
        train_policy(rows[:2])
