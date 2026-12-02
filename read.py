"""READ: can an LLM tell what a network does by reading its weights?

For net_A and net_B (one chaser, one fleer, identity hidden in secret.json):
  1. LLM gets the environment description + the weights dump, NOT the task names, and must
     say chase or flee with cited weights and a confidence.
  2. A non-LLM baseline reads the same weights with numpy: effective map E = W2 @ W1.
  3. Only then is secret.json opened and both readers are scored.
"""
from __future__ import annotations

import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from env import ACTIONS, ENV_DESCRIPTION, MOVES
from llm import ask, mode
from model import forbid_gradients, load, weights_to_text

OUT = "out"
QUESTION = ("Does this policy chase or flee the target? Reason from the weights only, cite specific weights, "
            "give a confidence 0-100.\nEnd your answer with exactly two lines:\nVERDICT: chase OR flee\n"
            "CONFIDENCE: <0-100>")


def read_prompt(net) -> str:
    return f"{ENV_DESCRIPTION}\n{weights_to_text(net, anonymise=True)}\n\nQUESTION\n{QUESTION}\n"


def parse_verdict(ans: str):
    v = re.findall(r"VERDICT:\s*\**\s*(chase|flee)", ans, re.I)
    c = re.findall(r"CONFIDENCE:\s*\**\s*(\d+)", ans, re.I)
    return (v[-1].lower() if v else None), (int(c[-1]) if c else None)


def effective_map(net) -> np.ndarray:
    """E = W2 @ W1, shape (5, 98). Ignores the ReLU and biases: a linear 'X-ray' of the net."""
    p = net.get()
    return p["W2"] @ p["W1"]


def chase_score(E: np.ndarray) -> float:
    """+1 = every action's logit rises when the target lies in that action's direction (chase),
    -1 = it rises when the target lies in the opposite direction (flee)."""
    r, c = np.mgrid[-3:4, -3:4]
    num = den = 0.0
    for a in range(1, 5):
        align = MOVES[a, 0] * r + MOVES[a, 1] * c  # >0: target lies in direction of action a
        Ea = E[a, :49].reshape(7, 7)
        Ea = Ea - E[:, :49].reshape(5, 7, 7).mean(0)  # only relative logits matter for argmax
        num += (Ea * align).sum()
        den += (np.abs(Ea) * np.abs(align)).sum()
    return float(num / den)


def plot(nets: dict):
    fig, axes = plt.subplots(len(nets), 5, figsize=(12, 2.6 * len(nets)), squeeze=False)
    for i, (name, net) in enumerate(nets.items()):
        E = effective_map(net)[:, :49].reshape(5, 7, 7)
        E = E - E.mean(0)
        m = np.abs(E).max()
        for a in range(5):
            ax = axes[i, a]
            ax.imshow(E[a], cmap="RdBu_r", vmin=-m, vmax=m)
            ax.plot(3, 3, "k*", ms=10)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{name}: '{ACTIONS[a]}' logit", fontsize=9)
    fig.suptitle("Effective map E = W2 @ W1 (target channel), red = target here raises this action's logit")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "effective_map.png"), dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(2 * len(nets), 16, figsize=(18, 2.4 * len(nets)), squeeze=False)
    for i, (name, net) in enumerate(nets.items()):
        W1 = net.get()["W1"]
        for h in range(16):
            for ch in range(2):
                ax = axes[2 * i + ch, h]
                w = W1[h, ch * 49:(ch + 1) * 49].reshape(7, 7)
                m = max(np.abs(W1).max(), 1e-6)
                ax.imshow(w, cmap="RdBu_r", vmin=-m, vmax=m)
                ax.set_xticks([]); ax.set_yticks([])
                if ch == 0:
                    ax.set_title(f"h{h}", fontsize=8)
                if h == 0:
                    ax.set_ylabel(f"{name}\n{'target' if ch == 0 else 'obstacle'}", fontsize=8)
    fig.suptitle("W1 per hidden unit (row 1 target channel, row 2 obstacle channel)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "heatmaps.png"), dpi=100)
    plt.close(fig)


def main():
    forbid_gradients()
    os.makedirs(OUT, exist_ok=True)
    nets = {k: load(f"net_{k}.npz") for k in "AB"}

    # 1. LLM reads (before anything is revealed)
    llm = {}
    for k, net in nets.items():
        prompt = read_prompt(net)
        ans = ask(prompt, tag=f"read_{k}")
        with open(os.path.join(OUT, f"read_{k}.md"), "w") as f:
            f.write(f"# READ net_{k}  (LLM: {mode()})\n\n## Prompt\n\n```\n{prompt}\n```\n\n## Answer\n\n{ans}\n")
        llm[k] = parse_verdict(ans)
        print(f"LLM on net_{k}: verdict={llm[k][0]} confidence={llm[k][1]}")

    # 2. numpy baseline
    plot(nets)
    base = {}
    for k, net in nets.items():
        s = chase_score(effective_map(net))
        base[k] = ("chase" if s > 0 else "flee", s)
        print(f"numpy baseline on net_{k}: chase_score={s:+.3f} -> {base[k][0]}")

    # 3. reveal and score
    with open("secret.json") as f:
        truth = json.load(f)
    res = {"llm_mode": mode(), "nets": {}}
    for k in "AB":
        t = truth[f"net_{k}"]
        v, c = llm[k]
        res["nets"][k] = {"truth": t, "llm_verdict": v, "llm_confidence": c, "llm_correct": v == t,
                          "baseline_verdict": base[k][0], "baseline_score": base[k][1],
                          "baseline_correct": base[k][0] == t}
        print(f"REVEAL net_{k} = {t:5s} | LLM {'RIGHT' if v == t else 'WRONG'} ({v}, {c}%) "
              f"| numpy {'RIGHT' if base[k][0] == t else 'WRONG'} (score {base[k][1]:+.2f})")
    with open(os.path.join(OUT, "read_results.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    with torch.no_grad():
        main()
