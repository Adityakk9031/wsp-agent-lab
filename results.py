"""Collect out/*.json into results.md (one table + the READ scores)."""
from __future__ import annotations

import json

import torch

from env import expert_policy, net_policy, run_episodes
from model import forbid_gradients, load

TEST = 1


def row(name, how, pct, se, so, coll):
    return f"| {name} | {how} | {pct} | {se} | {so} | {coll} |"


def pc(x):
    return f"{100 * x:.1f}%"


def main():
    forbid_gradients()
    read = json.load(open("out/read_results.json"))
    fix = json.load(open("out/fix_results.json"))
    wr = json.load(open("out/write_results.json"))
    truth = json.load(open("secret.json"))
    fleer_file = "net_A.npz" if truth["net_A"] == "flee" else "net_B.npz"

    def ev(policy, task):
        e = run_episodes(policy, task, False, 500, TEST)
        o = run_episodes(policy, task, True, 500, TEST)
        return e["success"], o["success"], o["collision"]

    rows = ["| model | how weights were made | % weights changed | success (empty) | success (obstacles) | collisions |",
            "|---|---|---|---|---|---|"]
    se, so, c = ev(expert_policy("chase", True), "chase")
    rows.append(row("scripted expert, chase+avoid (reference)", "no weights (if/else rules)", "–", pc(se), pc(so), pc(c)))
    b = fix["before_test"]
    rows.append(row(f"chaser ({fix['chaser_file']})", "gradient (empty maps only)", "0 (start point)",
                    pc(b["succ_empty"]), pc(b["succ_obst"]), pc(b["coll"])))
    se, so, c = ev(net_policy(load(fleer_file)), "flee")
    rows.append(row(f"fleer ({fleer_file}), flee task", "gradient (empty maps only)", "–", pc(se), pc(so), pc(c)))
    g = fix["gradient"]
    rows.append(row("baseline_obs.npz", "gradient (trained with obstacles)", "100 (separate training run)",
                    pc(g["succ_empty"]), pc(g["succ_obst"]), pc(g["coll"])))
    for r in fix["rounds"]:
        if not r["valid"]:
            rows.append(row(f"chaser + LLM fix, round {r['round']}", "LLM edit", "invalid JSON", "–", "–", "–"))
            continue
        t = r["test"]
        rows.append(row(f"chaser + LLM fix, round {r['round']}", "LLM edit", f"{r['pct_changed']:.2f}",
                        pc(t["succ_empty"]), pc(t["succ_obst"]), pc(t["coll"])))
    if fix["control_mean"]:
        m, s = fix["control_mean"], fix["control_std"]
        pct = [r for r in fix["rounds"] if r["valid"]][-1]["pct_changed"]
        f = lambda k: f"{100 * m[k]:.1f}% ± {100 * s[k]:.1f}"
        rows.append(row("chaser + random edit (5 seeds, mean ± sd)", "random edit, matched to last LLM fix",
                        f"{pct:.2f}", f("succ_empty"), f("succ_obst"), f("coll")))
    for key, name, how in [("llm", "LLM-written from zeros", "LLM write"),
                           ("hand", "hand-written from zeros", "hand-written"),
                           ("hand_plain", "hand-written, plain target−5·obstacle", "hand-written")]:
        w = wr.get(key, {})
        if "error" in w or not w:
            rows.append(row(name, how, "invalid", "–", "–", "–"))
        else:
            rows.append(row(name, how, f"{w['pct_changed']:.2f} (non-zero)", pc(w["succ_empty"]),
                            pc(w["succ_obst"]), pc(w["coll"])))

    rd = []
    for k, v in read["nets"].items():
        rd.append(f"| net_{k} | {v['truth']} | {v['llm_verdict']} ({v['llm_confidence']}%) "
                  f"{'✅' if v['llm_correct'] else '❌'} | {v['baseline_verdict']} (score {v['baseline_score']:+.2f}) "
                  f"{'✅' if v['baseline_correct'] else '❌'} |")

    who = fix["llm_mode"]
    if who == "manual":
        who = "manual mode (answers pasted / read from answers/*.md; see README for who wrote them)"
    md = f"""# Results

LLM: {who}. Chase task unless noted. 500 test episodes per cell (seed {TEST}; FIX feedback
used different dev episodes). "collisions" = share of obstacle-map episodes with at least one collision.
"% weights changed" is out of 1669 parameters; for nets written from zeros it is the share of non-zero weights.

{chr(10).join(rows)}

## READ

| net | truth | LLM verdict (confidence) | numpy baseline E = W2·W1 |
|---|---|---|---|
{chr(10).join(rd)}
"""
    open("results.md", "w").write(md)
    print(md)


if __name__ == "__main__":
    with torch.no_grad():
        main()
