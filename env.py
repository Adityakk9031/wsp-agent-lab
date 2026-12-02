"""Egocentric gridworld used by every WSP experiment.

World: 15x15 grid. The border (row/col 0 and 14) is a wall. Walls block movement
silently: the agent cannot see them, so bumping a wall is NOT counted as a collision.
Obstacles are interior cells. Moving into an obstacle is a collision (the agent stays).

Observation (98 floats, index = channel*49 + row*7 + col), agent always at (r3, c3):
  ch0 target   : one-hot. If the target is more than 3 cells away on an axis, its
                 offset is clipped to the view border, so ch0 always has exactly one 1.
  ch1 obstacles: up to 4 visible obstacles, the 4 nearest by Manhattan distance.
                 The (at most 4) obstacles adjacent to the agent are always included,
                 so the agent can always see anything it could collide with.
Rows grow downward: r0 is "up". Columns grow rightward: c0 is "left".

Actions: 0 stay, 1 up, 2 down, 3 left, 4 right.
Tasks:
  chase: success = agent reaches the (static) target within 20 steps.
  flee : success = Manhattan distance to the (static) target >= 6 after 10 steps.
"""
from __future__ import annotations

import numpy as np
import torch

SIZE = 15
VIEW = 7
HALF = 3
N_IN = 2 * VIEW * VIEW  # 98
ACTIONS = ["stay", "up", "down", "left", "right"]
MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
MAX_STEPS = {"chase": 20, "flee": 10}
FLEE_DIST = 6
N_OBSTACLES = 22  # interior obstacles on "obstacle maps"

ENV_DESCRIPTION = f"""\
ENVIRONMENT
- A {SIZE}x{SIZE} gridworld with an outer wall. One agent and one target cell. The target never moves.
- Some maps contain obstacle cells. Moving into an obstacle is a "collision": the move fails
  and the agent stays where it is. The outer wall also blocks movement but is invisible.
- Each step the agent sees an egocentric 7x7 window, agent always at the centre (row 3, col 3).
  Rows go top to bottom (r0 = up, r6 = down); columns go left to right (c0 = left, c6 = right).
- Observation = 98 numbers = 2 channels x 7 rows x 7 cols, flattened as channel*49 + row*7 + col.
  * channel "target": exactly one cell is 1.0, the target's position relative to the agent.
    If the target is more than 3 cells away along an axis, it is drawn on the window border
    in its direction (offsets are clipped to [-3, 3]).
  * channel "obstacle": 1.0 on up to 4 visible obstacle cells (the nearest ones; any obstacle
    directly adjacent to the agent is always shown). Otherwise 0.
- Actions: 0 = stay, 1 = up (row-1), 2 = down (row+1), 3 = left (col-1), 4 = right (col+1).
- The policy is a deterministic MLP: h = ReLU(W1 x + b1), logits = W2 h + b2, action = argmax(logits)
  (ties go to the lowest action index).
"""


# ---------------------------------------------------------------- observations
def observe(agent: np.ndarray, target: np.ndarray, obstacles: np.ndarray) -> np.ndarray:
    """agent, target: (2,) int; obstacles: (k, 2) int array of obstacle cells."""
    obs = np.zeros((2, VIEW, VIEW), dtype=np.float32)
    d = np.clip(target - agent, -HALF, HALF)
    obs[0, HALF + d[0], HALF + d[1]] = 1.0
    if len(obstacles):
        off = obstacles - agent
        vis = off[(np.abs(off) <= HALF).all(axis=1)]
        if len(vis):
            dist = np.abs(vis).sum(axis=1)
            order = np.lexsort((vis[:, 1], vis[:, 0], dist))[:4]  # deterministic tie-break
            for r, c in vis[order]:
                obs[1, HALF + r, HALF + c] = 1.0
    return obs.reshape(-1)


def decode(obs: np.ndarray):
    """(dr, dc) clipped target offset and blocked[action] flags, read from one observation."""
    o = obs.reshape(2, VIEW, VIEW)
    r, c = np.argwhere(o[0] > 0.5)[0]
    blocked = np.zeros(5, dtype=bool)
    for a in range(1, 5):
        rr, cc = HALF + MOVES[a, 0], HALF + MOVES[a, 1]
        blocked[a] = o[1, rr, cc] > 0.5
    return int(r - HALF), int(c - HALF), blocked


# ---------------------------------------------------------------- scripted experts
def expert_action(obs: np.ndarray, task: str, avoid: bool = False) -> int:
    """Expert that only uses the observation (so a 98->16->5 MLP can imitate it exactly).

    chase: step along the axis with the larger |offset| toward the target (ties: vertical).
    flee : step along the axis with the larger |offset| away from the target.
    avoid: skip blocked moves; if every useful move is blocked, sidestep (left/right
           or up/down, whichever is free), else stay.
    """
    dr, dc, blocked = decode(obs)
    if not avoid:
        blocked = np.zeros(5, dtype=bool)
    sgn = 1 if task == "chase" else -1
    vert = (2 if dr * sgn > 0 else 1) if dr != 0 else None
    horz = (4 if dc * sgn > 0 else 3) if dc != 0 else None
    prefs = [vert, horz] if abs(dr) >= abs(dc) else [horz, vert]
    prefs = [a for a in prefs if a is not None]
    for a in prefs:
        if not blocked[a]:
            return a
    if not avoid:
        return prefs[0] if prefs else 0
    # sidestep perpendicular to the main axis
    main = prefs[0] if prefs else 1
    side = [3, 4] if main in (1, 2) else [1, 2]
    for a in side:
        if not blocked[a]:
            return a
    return 0


# ---------------------------------------------------------------- episodes
def _sample_episode(rng: np.random.Generator, task: str, n_obs: int):
    """Return agent, target, obstacles (k,2) for one episode."""
    while True:
        if task == "chase":
            agent = rng.integers(1, SIZE - 1, size=2)
            target = rng.integers(1, SIZE - 1, size=2)
            if not 3 <= np.abs(agent - target).sum() <= 12:
                continue
        else:  # flee: start near the centre with the target close by, so fleeing is feasible
            agent = rng.integers(6, 9, size=2)
            target = agent + rng.integers(-3, 4, size=2)
            if not 2 <= np.abs(agent - target).sum() <= 3:
                continue
        free = [(r, c) for r in range(1, SIZE - 1) for c in range(1, SIZE - 1)
                if (r, c) != tuple(agent) and (r, c) != tuple(target)]
        idx = rng.choice(len(free), size=n_obs, replace=False) if n_obs else []
        obstacles = np.array([free[i] for i in idx], dtype=int).reshape(-1, 2)
        return agent, target, obstacles


def run_episodes(policy, task: str, obstacles: bool, n: int = 500, seed: int = 0):
    """policy: function (N, 98) float32 array -> (N,) int actions. Batched over episodes.

    Returns dict(success, collision, collisions_per_ep). collision = fraction of episodes
    with at least one collision.
    """
    rng = np.random.default_rng(seed + (1000 if obstacles else 0) + (0 if task == "chase" else 7))
    eps = [_sample_episode(rng, task, N_OBSTACLES if obstacles else 0) for _ in range(n)]
    agents = np.array([e[0] for e in eps])
    targets = np.array([e[1] for e in eps])
    obs_sets = [{tuple(p) for p in e[2]} for e in eps]
    done = np.zeros(n, dtype=bool)
    success = np.zeros(n, dtype=bool)
    ncoll = np.zeros(n, dtype=int)
    for _ in range(MAX_STEPS[task]):
        active = np.where(~done)[0]
        if len(active) == 0:
            break
        X = np.stack([observe(agents[i], targets[i], eps[i][2]) for i in active])
        acts = np.asarray(policy(X))
        for i, a in zip(active, acts):
            nxt = agents[i] + MOVES[a]
            if not (1 <= nxt[0] <= SIZE - 2 and 1 <= nxt[1] <= SIZE - 2):
                continue  # invisible wall: blocked, not a collision
            if tuple(nxt) in obs_sets[i]:
                ncoll[i] += 1
                continue
            agents[i] = nxt
            if task == "chase" and (agents[i] == targets[i]).all():
                done[i] = success[i] = True
    if task == "flee":
        success = np.abs(agents - targets).sum(axis=1) >= FLEE_DIST
    return {"success": float(success.mean()), "collision": float((ncoll > 0).mean()),
            "collisions_per_ep": float(ncoll.mean())}


def net_policy(net):
    def f(X):
        with torch.no_grad():
            return net(torch.from_numpy(X)).numpy().argmax(axis=1)
    return f


def expert_policy(task: str, avoid: bool):
    return lambda X: np.array([expert_action(x, task, avoid) for x in X])


def evaluate(net, task: str, obstacles: bool, n: int = 500, seed: int = 0):
    """-> (success_rate, collision_rate) for an MLP (or any callable obs->logits)."""
    r = run_episodes(net_policy(net), task, obstacles, n, seed)
    return r["success"], r["collision"]


# ---------------------------------------------------------------- datasets
def make_dataset(task: str, obstacles: bool, avoid: bool, n: int = 20000, seed: int = 0):
    """i.i.d. states (random agent/target/obstacle layouts), labelled by the expert."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, N_IN), dtype=np.float32)
    y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        agent = rng.integers(1, SIZE - 1, size=2)
        while True:
            target = rng.integers(1, SIZE - 1, size=2)
            if (target != agent).any():
                break
        k = N_OBSTACLES if obstacles else 0
        free = [(r, c) for r in range(agent[0] - 3, agent[0] + 4) for c in range(agent[1] - 3, agent[1] + 4)
                if (r, c) != tuple(agent) and (r, c) != tuple(target)]
        # only the 7x7 neighbourhood matters for the observation; sample its obstacles at map density
        dens = k / ((SIZE - 2) ** 2)
        obst = np.array([p for p in free if rng.random() < dens], dtype=int).reshape(-1, 2)
        X[i] = observe(agent, target, obst)
        y[i] = expert_action(X[i], task, avoid)
    return X, y
