"""Train a compact procedural locomotion/contact IK MLP with JAX bfloat16."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def _forward(params, x):
    w1, b1, w2, b2 = params
    h = jnp.tanh(x @ w1 + b1)
    return h @ w2 + b2


@jax.jit
def _loss(params, x, y):
    prediction = jax.vmap(lambda row: _forward(params, row))(x)
    return jnp.mean((prediction - y) ** 2)


@jax.jit
def _step(params, x, y, rate):
    value, grads = jax.value_and_grad(_loss)(params, x, y)
    params = jax.tree.map(lambda p, g: p - rate * g, params, grads)
    return params, value


def train(samples: int = 2048, epochs: int = 180, seed: int = 43) -> dict:
    if samples < 128 or samples > 16384 or epochs < 1 or epochs > 1000:
        raise ValueError("samples must be 128..16384 and epochs 1..1000")
    rng = np.random.default_rng(seed)
    # Input: gait phase, speed, turn, slope, foot contact, recoil. Outputs: hip/knee/ankle,
    # torso bank, foot lift and contact correction for two mirrored legs.
    x = rng.uniform(-1, 1, size=(samples, 6)).astype(np.float32)
    phase, speed, turn, slope, contact, recoil = x.T
    y = np.stack((.62 * np.sin(phase * np.pi) * speed + .35 * slope,
                  .48 * np.maximum(0, -np.sin(phase * np.pi)) + .22 * recoil,
                  .13 * np.sin(phase * 2 * np.pi) - .30 * contact,
                  .38 * turn * speed, .3 * np.maximum(0, np.sin(phase * np.pi)),
                  .32 * contact + .15 * slope), axis=1).astype(np.float32)
    params = (jnp.asarray(rng.normal(0, .2, (6, 24)), dtype=jnp.bfloat16),
              jnp.zeros((24,), dtype=jnp.bfloat16),
              jnp.asarray(rng.normal(0, .2, (24, 6)), dtype=jnp.bfloat16),
              jnp.zeros((6,), dtype=jnp.bfloat16))
    inputs, targets = jnp.asarray(x, dtype=jnp.bfloat16), jnp.asarray(y, dtype=jnp.bfloat16)
    losses = []
    for _ in range(epochs):
        params, loss = _step(params, inputs, targets, jnp.asarray(.003, dtype=jnp.bfloat16))
        losses.append(float(loss))
    packed = []
    for tensor in params:
        arr = np.asarray(tensor, dtype=np.float32)
        packed.append({"shape": list(arr.shape), "dtype": "float16", "weights": arr.astype(np.float16).reshape(-1).tolist()})
    result = {"schema": "blocktopia-neural-ik-v1", "algorithm": "jax-bfloat16-jit-mlp-contact-ik-v1",
              "precision": "bfloat16", "inputs": ["phase", "speed", "turn", "slope", "foot_contact", "recoil"],
              "outputs": ["hip", "knee", "ankle", "torso_bank", "foot_lift", "contact_correction"],
              "hidden_units": 24, "samples": samples, "epochs": epochs, "training_mse": losses[-1],
              "parameters": packed}
    encoded = json.dumps(result, separators=(",", ":")).encode()
    if not np.isfinite(losses).all() or any(not np.isfinite(np.asarray(p["weights"])).all() for p in packed):
        raise ValueError("IK training produced non-finite weights or loss")
    if len(encoded) >= 25 * 1024:
        raise ValueError(f"IK model exceeds 25KB: {len(encoded)} bytes")
    result["serialized_bytes"] = len(encoded)
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "neural_ik_weights.json"
    out.write_text(json.dumps(train(args.samples, args.epochs, args.seed), separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
