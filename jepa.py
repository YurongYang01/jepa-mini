"""A small NumPy JEPA-style learning experiment, not a full I-JEPA implementation."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

PATCHES, FEATURES, EMBED = 4, 8, 6


def dataset(rng, n, projection, offsets):
    """Four correlated synthetic patches, sharing an unobserved 3-D factor."""
    latent = rng.normal(size=(n, 3))
    return np.einsum("nk,pkd->npd", latent, projection) + offsets[None, :, :] + rng.normal(
        scale=0.08, size=(n, PATCHES, FEATURES)
    )


def mask(patches, target_index):
    """Remove the selected target patch; collect only the other 3 as context."""
    visible = np.arange(PATCHES)[None, :] != target_index[:, None]
    return patches[visible].reshape(-1, PATCHES - 1, FEATURES)


class JEPA:
    def __init__(self, rng):
        self.context_w = rng.normal(scale=0.25, size=(FEATURES, EMBED))
        self.target_w = self.context_w.copy()
        self.predictor_w = rng.normal(scale=0.2, size=(EMBED, EMBED))
        self.pos_bias = np.zeros((PATCHES, EMBED))

    def forward(self, patches, target_index):
        # The context network has no access to the withheld patch.
        visible = mask(patches, target_index)
        context = visible.mean(axis=1)
        embedding = np.tanh(context @ self.context_w)
        prediction = embedding @ self.predictor_w + self.pos_bias[target_index]
        # Encode all patches with the teacher, then select the target.
        # Unlike I-JEPA’s ViT, this simple map has no cross-patch attention.
        teacher_all = np.tanh(patches @ self.target_w)
        target = teacher_all[np.arange(len(patches)), target_index]
        return context, embedding, prediction, target

    def step(self, patches, target_index, lr=0.05, momentum=0.99):
        context, embedding, prediction, target = self.forward(patches, target_index)
        error = prediction - target
        # Explicit derivative of MSE. No derivative is taken through target.
        dpred = 2 * error / error.size
        dw_predictor = embedding.T @ dpred
        dpos = np.zeros_like(self.pos_bias)
        np.add.at(dpos, target_index, dpred)
        dh = dpred @ self.predictor_w.T * (1 - embedding**2)
        dw_context = context.T @ dh
        self.context_w -= lr * dw_context
        self.predictor_w -= lr * dw_predictor
        self.pos_bias -= lr * dpos

        # Exponential moving average (EMA), not a gradient update.
        self.target_w = momentum * self.target_w + (1 - momentum) * self.context_w
        return float(np.mean(error**2))


def evaluate(model, patches, target_index):
    _, embedding, prediction, target = model.forward(patches, target_index)
    position_only = np.empty_like(target)
    for pos in range(PATCHES):
        selected = target_index == pos
        if selected.any():
            # Oracle baseline: mean teacher embedding per position on this split.
            position_only[selected] = target[selected].mean(axis=0)
    return {
        "mse": float(np.mean((prediction - target) ** 2)),
        "position_mean_mse": float(np.mean((position_only - target) ** 2)),
        "target_feature_std": float(target.std(axis=0).mean()),
        "context_feature_std": float(embedding.std(axis=0).mean()),
        "target_effective_rank": float(effective_rank(target)),
    }


def effective_rank(x):
    """Entropy-based effective rank of centered embeddings (1..EMBED)."""
    s = np.linalg.svd(x - x.mean(axis=0), compute_uv=False)
    if s.sum() <= 1e-12:
        return 0.0
    p = s / s.sum()
    p = p[p > 0]
    return np.exp(-(p * np.log(p)).sum())


def run(seed=7, steps=800):
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(3, FEATURES))
    projection = shared[None, :, :] + 0.12 * rng.normal(size=(PATCHES, 3, FEATURES))
    offsets = rng.normal(scale=0.25, size=(PATCHES, FEATURES))
    train = dataset(rng, 1024, projection, offsets)
    val = dataset(rng, 512, projection, offsets)
    val_mask = rng.integers(PATCHES, size=len(val))
    model = JEPA(rng)
    initial = evaluate(model, val, val_mask)
    for _ in range(steps):
        selected = rng.integers(len(train), size=64)
        target_index = rng.integers(PATCHES, size=len(selected))
        model.step(train[selected], target_index)
    final = evaluate(model, val, val_mask)
    return {"seed": seed, "steps": steps, "n_train": len(train), "n_val": len(val),
            "initial": initial, "final": final}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--output", type=Path, help="Optional JSON results path")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be non-negative")
    result = json.dumps(run(args.seed, args.steps), indent=2)
    print(result)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
