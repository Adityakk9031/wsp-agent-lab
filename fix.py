"""FIX: the chaser was trained on empty maps and walks straight into obstacles.
Can an LLM repair that by editing a few weights, without gradients?

  1. Diagnose: measure the chaser on obstacle maps.
  2. Ask the LLM for JSON edits (hint: repurpose nearly-unused hidden units as
     'obstacle adjacent' detectors that veto the matching action).
  3. Validate, apply, print every change. Evaluate on obstacle maps AND empty maps (locality).
  4. Up to 3 rounds: if it didn't work, the LLM sees its own result and revises
     (forward passes as feedback). Each round's edit list replaces the previous one.
  5. CONTROL: random edits to the same number of weights with matched magnitudes, 5 seeds.
  6. Compare with baseline_obs.npz, the gradient-trained fix.

Feedback uses DEV episodes (seed 0); every number in results.md uses fresh TEST episodes
(seed 1), so the LLM can't overfit to the exact maps it was shown.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

import edits as E
from env import ENV_DESCRIPTION, run_episodes, net_policy
from llm import ask, mode
from model import forbid_gradients, from_params, load, save, weights_to_text

OUT = "out"
N_EP = 500
DEV, TEST = 0, 1
MAX_ROUNDS = 3
STOP_COLL = 0.05  # goal is "stop colliding": <5% of obstacle episodes with any collision


def measure(net, seed):
    o = run_episodes(net_policy(net), "chase", True, N_EP, seed)
    e = run_episodes(net_policy(net), "chase", False, N_EP, seed)
    return {"succ_obst": o["success"], "coll": o["collision"], "coll_per_ep": o["collisions_per_ep"],
            "succ_empty": e["success"]}


def fmt(m):
    return (f"obstacle maps: success {m['succ_obst']:.1%}, episodes with a collision {m['coll']:.1%} "
            f"({m['coll_per_ep']:.2f} collisions/episode) | empty maps: success {m['succ_empty']:.1%}")


def usage_table(p):
    u = np.linalg.norm(p["W2"], axis=0) * np.linalg.norm(p["W1"], axis=1)
    order = np.argsort(u)
    return "\n".join(f"  h{h}: ||W2[:,h]||*||W1[h,:]|| = {u[h]:.3f}" for h in order)


def fix_prompt(net, before, history):
    p = net.get()
    s = f"""{ENV_DESCRIPTION}
SITUATION
This policy was trained by imitation on maps WITHOUT obstacles to reach the target. On maps with
22 random obstacles it walks into them: a collision leaves the agent in place, it sees the same
observation again, picks the same action again, and stays stuck.

DIAGNOSIS (500 episodes each)
{fmt(before)}

GOAL: edit weights so the policy stops colliding on obstacle maps, while success on EMPTY maps must not drop.

HINT: hidden units with the smallest ||W2[:,h]||*||W1[h,:]|| are nearly unused and can be repurposed as
'obstacle adjacent up/down/left/right' detectors with strong negative output weights on the matching action.
The cells adjacent to the agent are obstacle r2 c3 (up, input 66), obstacle r4 c3 (down, input 80),
obstacle r3 c2 (left, input 72), obstacle r3 c4 (right, input 74).
Unit usage, smallest first:
{usage_table(p)}

{weights_to_text(net, anonymise=True)}

{E.EDIT_API}"""
    for r, h in enumerate(history, 1):
        s += f"\nYOUR ATTEMPT {r}: {h['summary']}\nRESULT OF ATTEMPT {r}: {h['result']}\n"
    if history:
        s += ("\nThat did not solve it. Reply with a COMPLETE revised edit list (it replaces the previous one and "
              "is applied to the ORIGINAL weights above).\n")
    return s


def random_control(p0, changes, seed):
    """Same number of weights, same params, same |change| per edit, random position and sign."""
    rng = np.random.default_rng(seed)
    p = {k: v.copy() for k, v in p0.items()}
    used = set()
    for k, _, old, new in changes:
        while True:
            idx = tuple(int(rng.integers(s)) for s in p[k].shape)
            if (k, idx) not in used:
                used.add((k, idx))
                break
        p[k][idx] += rng.choice([-1, 1]) * abs(new - old)
    return p


def main():
    forbid_gradients()
    with open("secret.json") as f:
        truth = json.load(f)
    chaser_file = "net_A.npz" if truth["net_A"] == "chase" else "net_B.npz"
    net = load(chaser_file)
    p0 = net.get()

    before = measure(net, DEV)
    print(f"DIAGNOSIS ({chaser_file}, dev episodes): {fmt(before)}")

    history, rounds = [], []
    for r in range(1, MAX_ROUNDS + 1):
        ans = ask(fix_prompt(net, before, history), tag=f"fix_round{r}")
        try:
            edits, why = E.parse(ans)
        except E.EditError as err:
            print(f"round {r}: INVALID answer: {err}")
            history.append({"summary": "invalid answer", "result": f"rejected by validator: {err}"})
            rounds.append({"round": r, "valid": False, "error": str(err)})
            continue
        p1, changes = E.apply(p0, edits)
        fixed = from_params(p1)
        after = measure(fixed, DEV)
        print(f"\nround {r}: {len(edits)} edits, {len(changes)} weights changed "
              f"({E.pct_changed(changes):.2f}% of all weights). Rationale: {why}")
        print(E.describe(changes))
        print(f"  before: {fmt(before)}\n  after : {fmt(after)}")
        save(fixed, os.path.join(OUT, f"fixed_round{r}.npz"))
        rounds.append({"round": r, "valid": True, "n_edits": len(edits), "n_changed": len(changes),
                       "pct_changed": E.pct_changed(changes), "rationale": why, "dev": after,
                       "test": measure(fixed, TEST), "changes": changes})
        worked = (after["coll"] < STOP_COLL) and (after["succ_empty"] >= before["succ_empty"] - 0.05)
        if worked:
            print(f"round {r}: collisions below {STOP_COLL:.0%} of episodes and empty-map success held -> stop")
            break
        history.append({"summary": f"{len(changes)} weights changed. Rationale: {why}\n"
                                   f"Changes:\n{E.describe(changes, limit=40)}",
                        "result": f"before: {fmt(before)}\nafter: {fmt(after)}"})

    valid = [x for x in rounds if x["valid"]]
    final = valid[-1] if valid else None

    controls = []
    if final:
        for s in range(5):
            controls.append(measure(from_params(random_control(p0, final["changes"], seed=s)), TEST))
        cm = {k: float(np.mean([c[k] for c in controls])) for k in controls[0]}
        cs = {k: float(np.std([c[k] for c in controls])) for k in controls[0]}
        print(f"\nCONTROL (random edits, same count & magnitudes, 5 seeds, test): {fmt(cm)}")
    gradient = measure(load("baseline_obs.npz"), TEST)
    print(f"GRADIENT FIX baseline_obs.npz (test): {fmt(gradient)}")

    res = {"llm_mode": mode(), "chaser_file": chaser_file, "before_dev": before,
           "before_test": measure(net, TEST), "rounds": rounds, "gradient": gradient,
           "control_runs": controls,
           "control_mean": cm if final else None, "control_std": cs if final else None}
    with open(os.path.join(OUT, "fix_results.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    with torch.no_grad():
        main()
