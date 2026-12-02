"""The policy network (98 -> 16 ReLU -> 5), save/load, the weights-as-text dump, and the
no-gradient guard used by every script except train.py."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from env import ACTIONS, N_IN, VIEW

HIDDEN = 16
N_OUT = 5
PARAM_SHAPES = {"W1": (HIDDEN, N_IN), "b1": (HIDDEN,), "W2": (N_OUT, HIDDEN), "b2": (N_OUT,)}
N_PARAMS = sum(int(np.prod(s)) for s in PARAM_SHAPES.values())  # 1669
CHANNELS = ["target", "obstacle"]


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(N_IN, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, N_OUT)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

    # ---- numpy view of the parameters, using the names the LLM sees
    def get(self) -> dict[str, np.ndarray]:
        return {"W1": self.fc1.weight.detach().numpy().copy(), "b1": self.fc1.bias.detach().numpy().copy(),
                "W2": self.fc2.weight.detach().numpy().copy(), "b2": self.fc2.bias.detach().numpy().copy()}

    def set(self, p: dict[str, np.ndarray]) -> "MLP":
        with torch.no_grad():
            self.fc1.weight.copy_(torch.as_tensor(p["W1"], dtype=torch.float32))
            self.fc1.bias.copy_(torch.as_tensor(p["b1"], dtype=torch.float32))
            self.fc2.weight.copy_(torch.as_tensor(p["W2"], dtype=torch.float32))
            self.fc2.bias.copy_(torch.as_tensor(p["b2"], dtype=torch.float32))
        return self


def from_params(p: dict[str, np.ndarray]) -> MLP:
    return MLP().set(p)


def zeros() -> dict[str, np.ndarray]:
    return {k: np.zeros(s, dtype=np.float32) for k, s in PARAM_SHAPES.items()}


def save(net: MLP, path: str) -> None:
    np.savez(path, **net.get())


def load(path: str) -> MLP:
    d = np.load(path)
    return from_params({k: d[k] for k in PARAM_SHAPES})


# ---------------------------------------------------------------- labels
def input_label(i: int) -> str:
    ch, rem = divmod(i, VIEW * VIEW)
    r, c = divmod(rem, VIEW)
    return f"{CHANNELS[ch]} r{r} c{c}"


def param_label(name: str, idx) -> str:
    """Human-readable name for one weight, e.g. W1[h3][target r2 c5]."""
    if name == "W1":
        return f"W1[h{idx[0]}][{input_label(idx[1])}]"
    if name == "b1":
        return f"b1[h{idx[0]}]"
    if name == "W2":
        return f"W2[{ACTIONS[idx[0]]}][h{idx[1]}]"
    return f"b2[{ACTIONS[idx[0]]}]"


def weights_to_text(net: MLP, anonymise: bool = True, name: str = "") -> str:
    """Every weight, rounded to 2 decimals, with its meaning in the label.

    Rows of 7 consecutive inputs are printed on one line to stay under ~8k tokens:
      W1[h3][target r2 c0..c6] = a b c d e f g   means  W1[h3][target r2 c0] = a, ... c6 = g.
    anonymise=True hides the file name / training provenance of the network.
    """
    p = net.get()
    f = lambda v: f"{v:.2f}"
    head = "POLICY WEIGHTS" if anonymise else f"POLICY WEIGHTS ({name})"
    lines = [
        f"{head}: MLP 98 -> 16 (ReLU) -> 5, all {N_PARAMS} parameters, rounded to 2 decimals.",
        "Notation: 'W1[hK][target r2 c0..c6] = a b c d e f g' lists W1[hK][target r2 c0]=a ... W1[hK][target r2 c6]=g.",
        "Index of input 'target rR cC' = R*7+C; 'obstacle rR cC' = 49+R*7+C. W1[h][i] is the weight from input i to hidden unit h.",
        "W2[action][hK] is the weight from hidden unit K to that action's logit. Actions: 0 stay, 1 up, 2 down, 3 left, 4 right.",
        "",
    ]
    for h in range(HIDDEN):
        lines.append(f"## hidden unit h{h}")
        lines.append(f"b1[h{h}] = {f(p['b1'][h])}")
        for ch in range(2):
            for r in range(VIEW):
                base = ch * 49 + r * 7
                vals = " ".join(f(v) for v in p["W1"][h, base:base + 7])
                lines.append(f"W1[h{h}][{CHANNELS[ch]} r{r} c0..c6] = {vals}")
        lines.append("W2[stay|up|down|left|right][h%d] = %s" % (h, " ".join(f(v) for v in p["W2"][:, h])))
    lines.append("## output biases")
    lines.append("b2[stay|up|down|left|right] = " + " ".join(f(v) for v in p["b2"]))
    return "\n".join(lines)


# ---------------------------------------------------------------- no-gradient guard
def forbid_gradients() -> None:
    """Called by every script except train.py. Turns autograd off and makes any attempt to
    backprop or build an optimizer raise, so a weight change can only come from an explicit edit."""
    torch.set_grad_enabled(False)

    def _boom(*_a, **_k):
        raise RuntimeError("WSP guard: gradients are forbidden outside train.py")

    torch.Tensor.backward = _boom
    torch.autograd.backward = _boom
    torch.autograd.grad = _boom
    torch.optim.Optimizer.__init__ = _boom
