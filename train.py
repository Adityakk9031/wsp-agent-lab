"""The ONLY script that uses gradients. Imitation learning (behaviour cloning) on expert actions.

  net_A.npz / net_B.npz : one chaser and one fleer, both trained WITHOUT obstacles.
                          Which one is which is decided by a seeded coin flip and written to
                          secret.json, which nothing reads until read.py's reveal step.
  baseline_obs.npz      : obstacle-avoiding chaser trained WITH obstacles (the gradient "fix").
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import env
from model import MLP, save

SEED = 0
OUT = "out"


def fit(X, y, seed, epochs=60, lr=3e-3, bs=256):
    torch.manual_seed(seed)
    net = MLP()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    X, y = torch.from_numpy(X), torch.from_numpy(y)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), bs):
            b = perm[i:i + bs]
            loss = F.cross_entropy(net(X[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = (net(X).argmax(1) == y).float().mean().item()
    return net, acc


def main():
    os.makedirs(OUT, exist_ok=True)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    chase_first = bool(np.random.default_rng(SEED + 12345).integers(2))
    jobs = {
        "chase": ("chase", False, False, 1),
        "flee": ("flee", False, False, 2),
        "baseline_obs": ("chase", True, True, 3),
    }
    nets = {}
    for key, (task, obst, avoid, s) in jobs.items():
        X, y = env.make_dataset(task, obstacles=obst, avoid=avoid, n=20000, seed=100 + s)
        net, acc = fit(X, y, seed=s)
        nets[key] = net
        tag = "baseline_obs" if key == "baseline_obs" else "policy"
        print(f"trained {tag:13s} train-accuracy={acc:.3f}")  # never print which file is the chaser

    a, b = ("chase", "flee") if chase_first else ("flee", "chase")
    save(nets[a], "net_A.npz")
    save(nets[b], "net_B.npz")
    save(nets["baseline_obs"], "baseline_obs.npz")
    with open("secret.json", "w") as f:
        json.dump({"net_A": a, "net_B": b}, f)
    print("saved net_A.npz, net_B.npz, baseline_obs.npz; ground truth sealed in secret.json")


if __name__ == "__main__":
    main()
