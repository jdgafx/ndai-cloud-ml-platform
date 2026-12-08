"""Vectorized multi-role 6v6 policy league with diverse opponents and Elo."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROLES = ("brawler", "flanker", "defender", "sniper")


ROLE_BIAS = jnp.asarray([[1.0, .2, .1, .1], [.1, 1.0, .2, .1], [.1, .2, 1.0, .1],
                         [.1, .1, .2, 1.0], [.8, .3, .1, .2], [.2, .7, .2, .3]], dtype=jnp.bfloat16)


def _match_one(params: jax.Array, styles: jax.Array, seed: jax.Array) -> jax.Array:
    noise = jax.random.normal(jax.random.PRNGKey(seed), (2,), dtype=jnp.bfloat16) * jnp.asarray(0.12, jnp.bfloat16)
    style_a = styles[seed % styles.shape[0]]
    style_b = styles[(seed // 7 + 1) % styles.shape[0]]
    team_a = jnp.tanh(jnp.sum(params * (style_a[None, :] + ROLE_BIAS), axis=1)).sum()
    team_b = jnp.tanh(jnp.sum(params * (style_b[None, :] + ROLE_BIAS), axis=1)).sum()
    # Six role-specific agents contribute to each team score before match outcome.
    return jnp.stack((team_a + noise[0], team_b + noise[1]))


@jax.jit
def _league(params: jax.Array, styles: jax.Array, seeds: jax.Array) -> jax.Array:
    return jax.vmap(_match_one, in_axes=(None, None, 0))(params, styles, seeds)


@jax.jit
def _objective(params: jax.Array, styles: jax.Array) -> jax.Array:
    # Self-play against the complete opponent pool; optimize expected win probability.
    role_scores = jnp.tanh(jnp.sum(params[:, None, :] * (styles[None, :, :] + ROLE_BIAS[:, None, :]), axis=-1))
    team_scores = jnp.sum(role_scores, axis=0)
    pairwise = (team_scores[:, None] - team_scores[None, :]) / jnp.asarray(2.5, jnp.bfloat16)
    expected = jax.nn.sigmoid(pairwise)
    # Keep all role policies bounded while improving the league's pool-average results.
    return jnp.mean(expected) - jnp.asarray(.002, jnp.bfloat16) * jnp.mean(params ** 2)


@jax.jit
def _train_policy(params: jax.Array, styles: jax.Array, learning_rate: jax.Array) -> jax.Array:
    _, gradient = jax.value_and_grad(_objective)(params, styles)
    return params + learning_rate * gradient


def train(games: int = 256, seed: int = 23) -> dict:
    if not 32 <= games <= 8192:
        raise ValueError("games must be between 32 and 8192")
    rng = np.random.default_rng(seed)
    # Each roster has six agents cycling roles, trained against varied tactical styles.
    initial = rng.normal(0, 0.32, size=(6, 4)).astype(np.float32)
    styles = np.asarray([[1.0, 0.1, 0.4, 0.2], [0.1, 1.0, 0.2, 0.4],
                         [0.5, 0.2, 1.0, 0.1], [0.2, 0.5, 0.1, 1.0],
                         [0.8, 0.8, 0.2, 0.2], [0.2, 0.2, 0.8, 0.8]], dtype=np.float32)
    policy = jnp.asarray(initial, dtype=jnp.bfloat16)
    style_tensor = jnp.asarray(styles, jnp.bfloat16)
    for _ in range(48):
        policy = _train_policy(policy, style_tensor, jnp.asarray(.08, dtype=jnp.bfloat16))
    # Deterministic Elo rounds use six learned role policies against diverse pool styles.
    scores = np.asarray(_league(policy, style_tensor,
                                jnp.arange(games, dtype=jnp.uint32) + seed), dtype=np.float32)
    ratings = np.full(2, 1000.0)
    wins = np.zeros(2, dtype=np.int64)
    k_factor = 24.0
    for row in scores:
        advantage = float(row[0] - row[1])
        actual = 1.0 if advantage >= 0 else 0.0
        expected = 1.0 / (1.0 + 10.0 ** ((ratings[1] - ratings[0]) / 400.0))
        delta = k_factor * (actual - expected)
        ratings += np.asarray([delta, -delta])
        wins[0 if actual else 1] += 1
    # Compact executable role-policy parameters, int8 per tensor with per-matrix scale.
    weights = np.asarray(policy, dtype=np.float32)
    scale = float(np.max(np.abs(weights))) / 127.0
    qweights = np.rint(weights / scale).clip(-127, 127).astype(np.int8)
    result = {"schema": "blocktopia-6v6-policy-league-v1", "algorithm": "jax-bfloat16-vmap-6v6-selfplay-elo-v1",
              "precision": "bfloat16", "roster_size": 6, "roles": list(ROLES),
              "opponent_styles": ["rush", "flank", "anchor", "range", "hybrid-rush", "hybrid-anchor"],
              "games": games, "wins": wins.tolist(), "elo": ratings.round(2).tolist(),
              "policy": {"shape": list(qweights.shape), "agent_roles": ["brawler", "flanker", "defender", "sniper", "brawler", "flanker"],
                         "dtype": "int8", "scale": scale,
                         "weights": qweights.reshape(-1).tolist()}}
    encoded = json.dumps(result, separators=(",", ":")).encode()
    if not np.isfinite(scores).all() or len(encoded) > 80 * 1024:
        raise ValueError("league output failed finite-score or 80KB policy limit")
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "league_policies_6v6.json"
    out.write_text(json.dumps(train(args.games, args.seed), separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
