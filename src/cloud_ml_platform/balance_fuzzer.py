"""100,000-match deterministic JAX weapon, skill, and spawn balance fuzzer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

WEAPONS = ("pulse", "scatter", "rail", "arc", "burst", "blade")


def _simulate_one(ids: jax.Array, skill: jax.Array, spawn: jax.Array, seed: jax.Array) -> jax.Array:
    # damage, fire interval, effective range, skill synergy; normalized time-to-kill proxy
    stats = jnp.asarray([[24, .20, 1.0, .10], [17, .62, .58, .22], [82, 1.05, 1.4, -.08],
                         [31, .34, .82, .15], [14, .13, .72, .05], [46, .42, .44, .30]], dtype=jnp.bfloat16)
    selected = stats[ids]
    dps = selected[..., 0] / selected[..., 1] * (1 + selected[..., 3] * skill)
    spawn_cover = jnp.asarray([.88, .97, 1.04, 1.12], dtype=jnp.bfloat16)[spawn]
    skill_noise = jax.random.normal(jax.random.PRNGKey(seed), (2,), dtype=jnp.bfloat16) * .055
    effective = dps * spawn_cover * selected[..., 2] * (1 + skill_noise)
    ttk = (100.0 / (selected[..., 0] * (1 + selected[..., 3] * skill) * spawn_cover)) * selected[..., 1]
    win_probability = jax.nn.sigmoid((effective[0].mean() - effective[1].mean()) / 22)
    winner = jax.random.bernoulli(jax.random.PRNGKey(seed + 913), win_probability).astype(jnp.bfloat16)
    return jnp.concatenate((effective, jnp.asarray([win_probability, winner], dtype=jnp.bfloat16), ttk))


@jax.jit
def _run_fuzzer(ids: jax.Array, skill: jax.Array, spawn: jax.Array, seeds: jax.Array) -> jax.Array:
    return jax.vmap(_simulate_one)(ids, skill, spawn, seeds)


def fuzz(matches: int = 100_000, seed: int = 31) -> dict:
    if matches != 100_000:
        raise ValueError("the production balance suite runs exactly 100000 matches")
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(WEAPONS), size=(matches, 2), dtype=np.int32)
    skills = rng.uniform(-1, 1, size=(matches, 2)).astype(np.float32)
    spawns = rng.integers(0, 4, size=(matches, 2), dtype=np.int32)
    output = np.asarray(_run_fuzzer(jnp.asarray(ids), jnp.asarray(skills, jnp.bfloat16),
                                    jnp.asarray(spawns), jnp.arange(matches, dtype=jnp.uint32) + seed), dtype=np.float32)
    if not np.isfinite(output).all():
        raise ValueError("balance fuzzer produced non-finite match outcomes")
    outcomes = output[:, 3]
    win_rate = float(outcomes.mean())
    weapon_dps = np.asarray([24/.20, 17/.62, 82/1.05, 31/.34, 14/.13, 46/.42])
    baseline = float(weapon_dps.mean())
    patches = {}
    ttk_outliers = []
    ttk_stats = {}
    for weapon_id, name in enumerate(WEAPONS):
        ttk = np.concatenate((output[ids[:, 0] == weapon_id, 4], output[ids[:, 1] == weapon_id, 5]))
        mean_ttk = float(ttk.mean())
        ttk_stats[name] = round(mean_ttk, 5)
        if mean_ttk < .45 or mean_ttk > 2.5:
            ttk_outliers.append({"weapon": name, "mean_ttk_seconds": round(mean_ttk, 5)})
        patches[name] = {"dps_multiplier": round(float(np.clip(baseline / weapon_dps[weapon_id], .85, 1.15)), 4),
                         "ttk_multiplier": round(float(np.clip(mean_ttk / 1.25, .85, 1.15)), 4)}
    spawn_trap_rate = float(np.mean((spawns[:, 0] == 0) & (spawns[:, 1] == 3)))
    outliers = []
    for weapon_id, name in enumerate(WEAPONS):
        selected = (ids[:, 0] == weapon_id) | (ids[:, 1] == weapon_id)
        if selected.any():
            wr = float(outcomes[selected].mean())
            if wr > .58 or wr < .42:
                outliers.append({"weapon": name, "win_rate": round(wr, 5)})
    return {"schema": "blocktopia-balance-patch-v1", "algorithm": "jax-bfloat16-vmap-100k-balance-fuzzer-v1",
            "precision": "bfloat16", "matches": matches, "aggregate_win_rate": round(win_rate, 6),
            "broken_win_rate_outlier_thresholds": {"low": .42, "high": .58}, "weapon_outliers": outliers,
            "ttk_seconds_by_weapon": ttk_stats, "broken_ttk_thresholds_seconds": {"low": .45, "high": 2.5},
            "ttk_outliers": ttk_outliers,
            "spawn_trap": {"hotspot": "spawn-0-to-spawn-3", "observed_rate": round(spawn_trap_rate, 6),
                           "flagged": spawn_trap_rate > .08},
            "weapon_patch": patches}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--matches", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=31)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "balance_patch.json"
    out.write_text(json.dumps(fuzz(args.matches, args.seed), separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
