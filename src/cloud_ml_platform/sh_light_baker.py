"""Procedural arena irradiance probe baker using real JAX bfloat16 ray marches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def _march_one(origin: jax.Array, direction: jax.Array, phase: jax.Array) -> jax.Array:
    """Integrate a deterministic procedural voxel-like density field along one ray."""
    t = jnp.linspace(0.15, 5.0, 48, dtype=jnp.bfloat16)
    points = origin[None, :].astype(jnp.bfloat16) + t[:, None] * direction[None, :].astype(jnp.bfloat16)
    x, y, z = points.T
    # Stacked smooth slabs, arena walls, and a procedural emissive core.
    wall = jax.nn.sigmoid((jnp.abs(x) - 2.8) * 5) * jax.nn.sigmoid((1.9 - jnp.abs(y)) * 4)
    floor = jax.nn.sigmoid((0.12 - z) * 8)
    density = jnp.clip(0.18 + 0.62 * wall + 0.45 * floor + 0.15 * jnp.sin(x * 2 + phase), 0, 1)
    albedo = jnp.stack((0.24 + 0.55 * jax.nn.sigmoid(x),
                        0.20 + 0.48 * jax.nn.sigmoid(y + phase),
                        0.18 + 0.58 * jax.nn.sigmoid(z)), axis=-1).astype(jnp.bfloat16)
    transmittance = jnp.cumprod(1 - density * jnp.asarray(0.075, jnp.bfloat16))
    weights = transmittance * density * jnp.asarray(0.075, jnp.bfloat16)
    radiance = jnp.sum(weights[:, None] * albedo, axis=0)
    # Real L2 SH basis (9 terms); each RGB channel gets 9 coefficients.
    dx, dy, dz = direction.astype(jnp.bfloat16)
    basis = jnp.asarray([0.282095, 0.488603 * dy, 0.488603 * dz, 0.488603 * dx,
                         1.092548 * dx * dy, 1.092548 * dy * dz,
                         0.315392 * (3 * dz * dz - 1), 1.092548 * dx * dz,
                         0.546274 * (dx * dx - dy * dy)], dtype=jnp.bfloat16)
    return radiance[:, None] * basis[None, :]


@jax.jit
def _bake(origins: jax.Array, directions: jax.Array, phases: jax.Array) -> jax.Array:
    return jax.vmap(_march_one)(origins, directions, phases)


def bake(probe_count: int = 96, seed: int = 17) -> dict:
    if not 8 <= probe_count <= 4096:
        raise ValueError("probe_count must be between 8 and 4096")
    rng = np.random.default_rng(seed)
    origins = rng.uniform([-2.3, -1.4, 0.2], [2.3, 1.4, 2.4], size=(probe_count, 3)).astype(np.float32)
    directions = rng.normal(size=(probe_count, 3)).astype(np.float32)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    phases = rng.uniform(0, 2 * np.pi, size=probe_count).astype(np.float32)
    coeff = np.asarray(_bake(jnp.asarray(origins, dtype=jnp.bfloat16),
                             jnp.asarray(directions, dtype=jnp.bfloat16),
                             jnp.asarray(phases, dtype=jnp.bfloat16)), dtype=np.float32)
    if not np.isfinite(coeff).all():
        raise ValueError("SH bake produced non-finite coefficients")
    # Compact normalized signed int16 coefficients preserve the 3x9 SH grid.
    scale = max(float(np.max(np.abs(coeff))), 1e-8) / 32767.0
    quantized = np.rint(coeff / scale).clip(-32767, 32767).astype(np.int16)
    return {"schema": "blocktopia-sh-probes-v1", "algorithm": "jax-bfloat16-vmap-raymarch-l2-sh-v1",
            "precision": "bfloat16", "probe_count": probe_count, "coefficients_per_channel": 9,
            "grid_shape": [probe_count, 3, 9], "quantization": {"dtype": "int16", "scale": scale},
            "probes": [{"position": origins[i].round(4).tolist(), "sh": coeff[i].round(6).tolist()}
                       for i in range(probe_count)],
            "quantized_grid": quantized.reshape(-1).tolist()}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--probe-count", type=int, default=96)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "baked_sh_probes.json"
    out.write_text(json.dumps(bake(args.probe_count, args.seed), separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
