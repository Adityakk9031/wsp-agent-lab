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


# categorical slots in fixed order (validated: CVD + normal-vision separation pass; contrast is
# below 3:1 for slots 2-4, so every bar carries a value label and the README has the table)
KINDS = {"gradient": ("#257de0", "gradient"), "llm": ("#f47230", "LLM edit / write"),
         "random": ("#00b894", "random edit (control)"), "human": ("#f2a600", "hand-written / scripted")}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def chart(bars, path="out/results_chart.png"):
    """Three small multiples on one shared 0-100% scale: success (empty), success (obstacles), collisions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Patch

    panels = [("success, empty maps  (higher is better)", 2, "succ_empty"),
              ("success, obstacle maps  (higher is better)", 3, "succ_obst"),
              ("episodes with a collision  (lower is better)", 4, "coll")]
    n = len(bars)
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.42 * n + 1.9), sharey=True)
    fig.patch.set_facecolor("white")
    for ax, (title, col, key) in zip(axes, panels):
        for i, b in enumerate(bars):
            y = n - 1 - i
            v = 100 * b[col]
            colr = KINDS[b[1]][0]
            if v > 0:  # thin bar, rounded data-end, anchored to the baseline
                ax.add_patch(FancyBboxPatch((0, y - 0.3), v, 0.6, boxstyle="round,pad=0,rounding_size=0.8",
                                            mutation_aspect=0.6 / 8, fc=colr, ec="white", lw=2))
            label = f"{v:.0f}%"
            if b[5] is not None:
                sd = 100 * b[5][key]
                ax.errorbar(v, y, xerr=sd, color=TEXT2, lw=1.2, capsize=3)
                label += f" ± {sd:.0f}"
            ax.text(min(v, 100) + (b[5][key] * 100 if b[5] else 0) + 1.5, y, label, va="center",
                    fontsize=9, color=TEXT)
        ax.set_xlim(0, 118)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100%"], color=TEXT2, fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([b[0] for b in reversed(bars)], fontsize=9.5, color=TEXT)
    fig.legend(handles=[Patch(fc=c, label=l) for c, l in KINDS.values()], loc="upper left", ncol=4,
               frameon=False, fontsize=9.5, bbox_to_anchor=(0.005, 0.935), labelcolor=TEXT)
    fig.suptitle("Chase policy: how each way of making the weights performs (500 test episodes each)",
                 x=0.01, y=0.985, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(path, dpi=130)
    plt.close(fig)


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
    bars = []  # (label, kind, empty, obst, coll, sd-dict or None) for the chart; chase task only
    se, so, c = ev(expert_policy("chase", True), "chase")
    rows.append(row("scripted expert, chase+avoid (reference)", "no weights (if/else rules)", "–", pc(se), pc(so), pc(c)))
    bars.append(("scripted expert", "human", se, so, c, None))
    b = fix["before_test"]
    rows.append(row(f"chaser ({fix['chaser_file']})", "gradient (empty maps only)", "0 (start point)",
                    pc(b["succ_empty"]), pc(b["succ_obst"]), pc(b["coll"])))
    bars.append(("chaser, before fix", "gradient", b["succ_empty"], b["succ_obst"], b["coll"], None))
    se, so, c = ev(net_policy(load(fleer_file)), "flee")
    rows.append(row(f"fleer ({fleer_file}), flee task", "gradient (empty maps only)", "–", pc(se), pc(so), pc(c)))
    g = fix["gradient"]
    rows.append(row("baseline_obs.npz", "gradient (trained with obstacles)", "100 (separate training run)",
                    pc(g["succ_empty"]), pc(g["succ_obst"]), pc(g["coll"])))
    bars.append(("gradient fix (baseline_obs)", "gradient", g["succ_empty"], g["succ_obst"], g["coll"], None))
    for r in fix["rounds"]:
        if r["valid"]:
            t = r["test"]
            bars.append((f"LLM fix, round {r['round']}", "llm", t["succ_empty"], t["succ_obst"], t["coll"], None))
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
        bars.append(("random edit (5 seeds)", "random", m["succ_empty"], m["succ_obst"], m["coll"], s))
    for key, name, how in [("llm", "LLM-written from zeros", "LLM write"),
                           ("hand", "hand-written from zeros", "hand-written"),
                           ("hand_plain", "hand-written, plain target−5·obstacle", "hand-written")]:
        w = wr.get(key, {})
        if "error" in w or not w:
            rows.append(row(name, how, "invalid", "–", "–", "–"))
        else:
            rows.append(row(name, how, f"{w['pct_changed']:.2f} (non-zero)", pc(w["succ_empty"]),
                            pc(w["succ_obst"]), pc(w["coll"])))
            bars.append(({"llm": "LLM-written from zeros", "hand": "hand-written from zeros",
                          "hand_plain": "hand-written, plain"}[key],
                         "llm" if key == "llm" else "human", w["succ_empty"], w["succ_obst"], w["coll"], None))
    chart(bars)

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
