"""WRITE: start from an all-zero network and author every weight by reasoning.

  - LLM-written : the LLM gets the environment + the edit API and writes a chase-and-avoid
                  policy from scratch (one shot, no feedback).
  - hand-written: a human reference built with the SAME edit API:
        units h0-h3 = "target is up/down/left/right" (weight = how far, 1..3)
        units h4-h7 = "obstacle adjacent up/down/left/right"
        logit[move] = target_in_that_direction - 5 * obstacle_in_that_direction
                      - 0.5 * target_in_the_opposite_direction   (so a blocked agent sidesteps
                                                                  instead of backing away)
        b2[stay] = -1                                            (stay only if every move is worse)
"""
from __future__ import annotations

import json
import os

import torch

import edits as E
from env import ENV_DESCRIPTION, run_episodes, net_policy
from llm import ask, mode
from model import N_PARAMS, forbid_gradients, from_params, save, zeros

OUT = "out"
TEST = 1

WRITE_PROMPT = f"""{ENV_DESCRIPTION}
TASK
Every weight and bias of the network (W1 16x98, b1 16, W2 5x16, b2 5) is currently 0.
Using only the edit API below, write the weights of a policy that CHASES the target (reaches it
within 20 steps) and AVOIDS obstacles (never moves into an obstacle cell shown in the obstacle channel).
Think about how the clipped one-hot target and the adjacent obstacle cells must map to the 5 logits,
and remember ties go to the lowest action index. Any parameter you don't set stays 0.

{E.EDIT_API}"""

OPP = {1: 2, 2: 1, 3: 4, 4: 3}


def hand_written_edits(opp_penalty: float = 0.5, stay_bias: float = -1.0):
    ed = []
    # target-direction units h0..h3 for actions up, down, left, right
    for h, a in enumerate([1, 2, 3, 4]):
        for r in range(7):
            for c in range(7):
                dr, dc = r - 3, c - 3
                d = {1: -dr, 2: dr, 3: -dc, 4: dc}[a]
                if d > 0:
                    ed.append({"param": "W1", "index": [h, r * 7 + c], "value": float(d)})
        ed.append({"param": "W2", "index": [a, h], "value": 1.0})
        if opp_penalty:
            ed.append({"param": "W2", "index": [OPP[a], h], "value": -opp_penalty})
    # obstacle-adjacent units h4..h7
    adj = {1: (2, 3), 2: (4, 3), 3: (3, 2), 4: (3, 4)}
    for k, a in enumerate([1, 2, 3, 4]):
        h = 4 + k
        r, c = adj[a]
        ed.append({"param": "W1", "index": [h, 49 + r * 7 + c], "value": 1.0})
        ed.append({"param": "W2", "index": [a, h], "value": -5.0})
    if stay_bias:
        ed.append({"param": "b2", "index": [0], "value": stay_bias})
    return ed


def measure(net, seed=TEST):
    o = run_episodes(net_policy(net), "chase", True, 500, seed)
    e = run_episodes(net_policy(net), "chase", False, 500, seed)
    return {"succ_obst": o["success"], "coll": o["collision"], "coll_per_ep": o["collisions_per_ep"],
            "succ_empty": e["success"]}


def build(edits, name):
    p, changes = E.apply(zeros(), edits)
    net = from_params(p)
    save(net, os.path.join(OUT, f"{name}.npz"))
    m = measure(net)
    m.update({"n_edits": len(edits), "n_nonzero": len(changes), "pct_changed": 100.0 * len(changes) / N_PARAMS})
    return m


def main():
    forbid_gradients()
    os.makedirs(OUT, exist_ok=True)
    res = {"llm_mode": mode()}

    ans = ask(WRITE_PROMPT, tag="write")
    try:
        edits, why = E.parse(ans)
        res["llm"] = build(edits, "llm_written")
        res["llm"]["rationale"] = why
        print(f"LLM-written: {len(edits)} edits. {why}")
        print(f"  {res['llm']}")
    except E.EditError as err:
        print(f"LLM-written: INVALID answer: {err}")
        res["llm"] = {"error": str(err)}

    res["hand"] = build(hand_written_edits(), "hand_written")
    print(f"hand-written: {res['hand']}")
    res["hand_plain"] = build(hand_written_edits(opp_penalty=0.0, stay_bias=0.0), "hand_written_plain")
    print(f"hand-written, plain 'target - 5*obstacle' (no opposite penalty, no stay bias): {res['hand_plain']}")
    with open(os.path.join(OUT, "write_results.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    with torch.no_grad():
        main()
