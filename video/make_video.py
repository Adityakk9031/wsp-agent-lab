"""Narrated, animated explainer video for wsp-agent-lab.

Every number and every animation comes from the project's real artefacts: the trained nets,
the Gemini-fixed and Gemini-written nets, real env rollouts, and out/*_results.json.

    .venv/bin/python video/make_video.py            # -> media/wsp_explainer.mp4 (+ poster.jpg)
    .venv/bin/python video/make_video.py --still 6 4.0   # render one frame (scene 6, t=4s) to check layout

Needs: macOS `say` (narration) and ffmpeg. No extra Python packages.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

import env
from model import forbid_gradients, load, weights_to_text
from read import effective_map

W, H, FPS = 1920, 1080, 24
VOICE, RATE = "Samantha", 172
EPISODE_SEED = 92

# dark theme, validated categorical slots (dark-mode steps)
BG, PANEL, PANEL2 = "#131313", "#1e1e1e", "#2a2a2a"
TEXT, TEXT2, TEXT3 = "#efefef", "#9c9c9c", "#6b6b6b"
BLUE, ORANGE, AQUA, YELLOW, RED, GREEN = "#338ced", "#e76624", "#00a888", "#d28e05", "#eb6263", "#0aac23"

forbid_gradients()
RES = {k: json.load(open(f"out/{k}_results.json")) for k in ("read", "fix", "write")}
NET_A, NET_B = load("net_A.npz"), load("net_B.npz")
FIXED = load("out/fixed_round1.npz")
WRITTEN = load("out/llm_written.npz")
TRUTH = json.load(open("secret.json"))
CHASER = NET_A if TRUTH["net_A"] == "chase" else NET_B


# ------------------------------------------------------------------ narration (one entry per scene)
SCENES = [
    ("title", "Can a language model change a neural network by reading its weights, instead of training it "
              "with gradient descent? This project tests that idea. It's called weight-space programming."),
    ("idea", "Normally, a network learns by gradient descent. Show it examples, measure the error, and nudge "
             "every weight a tiny bit. Weight-space programming skips that. A language model reads the "
             "weights as text, reasons about what they mean, and writes new numbers directly."),
    ("world", "The test bed is a tiny gridworld. The agent sees a seven by seven window around itself: where "
              "the target is, and any nearby obstacles. That's ninety-eight numbers, going into a small "
              "network with sixteen hidden units and five actions. One thousand, six hundred and sixty-nine "
              "weights in total."),
    ("text", "Every weight is printed with a label that says what it connects, so the whole network fits in "
             "one prompt. We gave it to Gemini 3.5 Flash, a model that had no part in designing the experiment."),
    ("read", "Step one: read. We trained two networks. One chases the target, one flees, and we hid which is "
             "which. From the weights alone, Gemini got both right, pointing at units that fire when the "
             "target is in one direction and push the agent toward it, or away. But a three-line numpy "
             "baseline got both right too. With labelled inputs, reading is easy."),
    ("broken", "Step two: fix. The chaser was trained on empty maps. Put obstacles in its way and it walks "
               "straight into one, and keeps walking into it. It collides in fifty-seven percent of episodes."),
    ("fix", "Gemini's fix: take four barely used hidden units, and turn each one into an obstacle detector for "
            "one direction, with a huge negative vote on the move that would hit it. Twenty-eight weights, "
            "under two percent of the network. Now the agent steps around the obstacle. Collisions drop to "
            "zero, and on empty maps it still succeeds every time."),
    ("control", "Was that just any edit? As a control, we changed the same number of weights by the same "
                "amounts, but in random places. That broke the network. Success on empty maps fell to "
                "twenty-four percent, and collisions stayed above fifty. Which weights you edit matters."),
    ("limit", "But look at success on obstacle maps. The fixed agent gets sixty-three percent. A network "
              "retrained with gradients gets eighty-eight. The edit removed a failure, but it didn't teach "
              "the agent to plan a detour."),
    ("write", "Step three: write. Starting from all zeros, Gemini wrote a chase-and-avoid network, weight by "
              "weight. It never collides, but succeeds only sixty-six percent of the time. A human-written "
              "version that moves along the longer axis first gets eighty-seven."),
    ("summary", "So, on this toy, an outside model can read, repair and write a small network from text alone. "
                "It removes failures more easily than it adds skills, and only the random control shows that "
                "the choice of weights mattered. The code, the prompts and every result are on GitHub."),
]


# ------------------------------------------------------------------ drawing helpers
def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def fade(t, start, dur=0.6):
    return ease((t - start) / dur)


def txt(ax, x, y, s, size=28, color=TEXT, alpha=1.0, ha="left", va="center", weight="normal", family="sans-serif"):
    if alpha <= 0.01:
        return
    ax.text(x, y, s, fontsize=size, color=color, alpha=alpha, ha=ha, va=va, weight=weight, family=family)


def box(ax, x, y, w, h, fc=PANEL, ec="none", alpha=1.0, lw=2, r=18):
    if alpha <= 0.01:
        return
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, alpha=alpha))


def header(ax, t, tag, title, tag_color=BLUE):
    a = fade(t, 0.0, 0.5)
    if tag:
        box(ax, 90, 62, 22 + 19 * len(tag), 52, fc=tag_color, alpha=a, r=12)
        txt(ax, 101 + 9.5 * len(tag), 88, tag, size=22, weight="bold", color="#ffffff", alpha=a, ha="center")
    txt(ax, 90 + (40 + 19 * len(tag) if tag else 0), 88, title, size=34, weight="bold", alpha=a)


def hbar(ax, x, y, w_full, h, frac, color, label, value_str, t, start, alpha=1.0, label_w=330):
    g = ease((t - start) / 1.2)
    a = fade(t, start, 0.4) * alpha
    txt(ax, x + label_w - 20, y + h / 2, label, size=24, color=TEXT, alpha=a, ha="right")
    box(ax, x + label_w, y, w_full, h, fc=PANEL2, alpha=a, r=8)
    if frac * g > 0.002:
        box(ax, x + label_w, y, w_full * frac * g, h, fc=color, alpha=a, r=8)
    txt(ax, x + label_w + w_full * frac * g + 16, y + h / 2, value_str, size=24, weight="bold", alpha=a)


# ------------------------------------------------------------------ gridworld
def rollout(net, agent, target, obstacles, steps=20):
    agent, out, S = agent.copy(), [], set(map(tuple, obstacles))
    for _ in range(steps):
        x = env.observe(agent, target, obstacles)
        with torch.no_grad():
            a = int(net(torch.from_numpy(x[None])).argmax())
        nxt, col = agent + env.MOVES[a], False
        if not (1 <= nxt[0] <= 13 and 1 <= nxt[1] <= 13):
            nxt = agent.copy()
        elif tuple(nxt) in S:
            col, nxt = True, agent.copy()
        out.append({"from": agent.copy(), "to": nxt.copy(), "a": a, "col": col})
        agent = nxt
        if (agent == target).all():
            break
    return out


_rng = np.random.default_rng(EPISODE_SEED)
EP_AGENT, EP_TARGET, EP_OBS = env._sample_episode(_rng, "chase", env.N_OBSTACLES)
ROLL_BEFORE = rollout(CHASER, EP_AGENT, EP_TARGET, EP_OBS)
ROLL_AFTER = rollout(FIXED, EP_AGENT, EP_TARGET, EP_OBS)


def draw_grid(ax, x0, y0, cell, agent_rc, target, obstacles, trail=(), view=True, flash=0.0, alpha=1.0):
    n = env.SIZE
    ax.add_patch(Rectangle((x0, y0), n * cell, n * cell, fc="#3a3a3a", ec="none", alpha=alpha))
    ax.add_patch(Rectangle((x0 + cell, y0 + cell), (n - 2) * cell, (n - 2) * cell, fc="#1b1b1b", ec="none", alpha=alpha))
    for i in range(1, n):
        ax.plot([x0 + i * cell] * 2, [y0 + cell, y0 + (n - 1) * cell], color="#262626", lw=1, alpha=alpha)
        ax.plot([x0 + cell, x0 + (n - 1) * cell], [y0 + i * cell] * 2, color="#262626", lw=1, alpha=alpha)
    for r, c in obstacles:
        ax.add_patch(FancyBboxPatch((x0 + c * cell + 3, y0 + r * cell + 3), cell - 6, cell - 6,
                                    boxstyle="round,pad=0,rounding_size=5", fc="#8a8a8a", ec="none", alpha=alpha))
    tr, tc = target
    ax.plot(x0 + (tc + .5) * cell, y0 + (tr + .5) * cell, marker="*", ms=cell * 0.75, color=YELLOW, alpha=alpha,
            markeredgecolor="none")
    if len(trail) > 1:
        tx = [x0 + (c + .5) * cell for r, c in trail]
        ty = [y0 + (r + .5) * cell for r, c in trail]
        ax.plot(tx, ty, color=BLUE, lw=4, alpha=0.45 * alpha, solid_capstyle="round")
    ar, ac = agent_rc
    if view:
        r0, r1 = max(ar - 3, 1), min(ar + 4, n - 1)
        c0, c1 = max(ac - 3, 1), min(ac + 4, n - 1)
        ax.add_patch(Rectangle((x0 + c0 * cell, y0 + r0 * cell), (c1 - c0) * cell, (r1 - r0) * cell, fc="none",
                               ec="#ffffff", lw=2, ls=(0, (6, 5)), alpha=0.45 * alpha))
    if flash > 0:
        ax.add_patch(Circle((x0 + (ac + .5) * cell, y0 + (ar + .5) * cell), cell * (0.45 + 0.35 * flash),
                            fc="none", ec=RED, lw=5, alpha=flash * alpha))
    ax.add_patch(Circle((x0 + (ac + .5) * cell, y0 + (ar + .5) * cell), cell * 0.36, fc=BLUE, ec="white", lw=2,
                        alpha=alpha))


def play(roll, t, step_dur=0.42):
    """Agent position (float r,c), trail, collision flash and count at time t of a rollout."""
    k = int(t // step_dur)
    f = (t % step_dur) / step_dur
    k = min(k, len(roll))
    trail = [tuple(roll[0]["from"])] + [tuple(s["to"]) for s in roll[:k]]
    ncol = sum(s["col"] for s in roll[:k])
    if k >= len(roll):
        return tuple(roll[-1]["to"]), trail, 0.0, ncol, True
    s = roll[k]
    if s["col"]:  # bump toward the obstacle and back
        d = env.MOVES[s["a"]] * 0.35 * np.sin(np.pi * f)
        pos = (s["from"][0] + d[0], s["from"][1] + d[1])
        return pos, trail, max(0.0, np.sin(np.pi * f)), ncol + (f > 0.5), False
    e = ease(f)
    pos = (s["from"][0] + (s["to"][0] - s["from"][0]) * e, s["from"][1] + (s["to"][1] - s["from"][1]) * e)
    return pos, trail + [pos], 0.0, ncol, False


# ------------------------------------------------------------------ scenes
def s_title(ax, t, T):
    rng = np.random.default_rng(int(t * 6))
    a0 = fade(t, 0, 1.0)
    for i in range(14):
        for j in range(22):
            v = rng.normal(0, 0.7)
            txt(ax, 70 + j * 84, 70 + i * 72, f"{v:+.2f}", size=15, color=BLUE if v > 0 else ORANGE,
                alpha=0.10 * a0, family="monospace")
    a = fade(t, 0.4, 0.8)
    txt(ax, W / 2, 430, "Weight-Space Programming", size=78, weight="bold", ha="center", alpha=a)
    txt(ax, W / 2, 530, "Can an LLM change a neural network by reading its weights?", size=36, color=TEXT2,
        ha="center", alpha=fade(t, 1.2, 0.8))
    b = fade(t, 2.4, 0.8)
    for k, (lab, col) in enumerate([("READ", BLUE), ("FIX", ORANGE), ("WRITE", AQUA)]):
        x = W / 2 - 300 + k * 220
        box(ax, x, 630, 160, 64, fc=col, alpha=b, r=14)
        txt(ax, x + 80, 662, lab, size=28, weight="bold", ha="center", color="#ffffff", alpha=b)
    txt(ax, W / 2, 800, "wsp-agent-lab  ·  tested with Gemini 3.5 Flash", size=24, color=TEXT3, ha="center", alpha=b)


def weight_grid(ax, x0, y0, t, mode, a):
    rng = np.random.default_rng(3)
    base = rng.normal(0, 0.5, (8, 12))
    picks = {(2, 3), (5, 8), (6, 1)}
    for i in range(8):
        for j in range(12):
            v = base[i, j]
            if mode == "gd":
                v += 0.25 * np.sin(t * 3 + i * 0.7 + j * 0.9)
                col, al = (BLUE if v > 0 else ORANGE), min(1, 0.25 + abs(v) * 0.6)
            else:
                hit = (i, j) in picks and t > 1.5
                col = YELLOW if hit else (BLUE if v > 0 else ORANGE)
                al = 1.0 if hit else min(1, 0.15 + abs(v) * 0.3)
            ax.add_patch(Rectangle((x0 + j * 42, y0 + i * 42), 36, 36, fc=col, alpha=al * a, ec="none"))


def s_idea(ax, t, T):
    header(ax, t, "", "Two ways to change a network")
    tr = T * 0.42
    a = fade(t, 0.5)
    box(ax, 90, 170, 840, 820, fc=PANEL, alpha=a)
    txt(ax, 130, 230, "Gradient descent", size=36, weight="bold", alpha=a)
    for k, s in enumerate(["examples  →  error  →  gradient", "every weight nudged a tiny bit", "thousands of steps"]):
        txt(ax, 130, 300 + k * 48, s, size=26, color=TEXT2, alpha=fade(t, 1 + k * 0.6))
    weight_grid(ax, 260, 520, t, "gd", fade(t, 1.0))
    b = fade(t, tr)
    box(ax, 990, 170, 840, 820, fc=PANEL, alpha=b, ec=YELLOW, lw=3)
    txt(ax, 1030, 230, "Weight-space programming", size=36, weight="bold", alpha=b)
    for k, s in enumerate(["weights as text  →  LLM reasons", "edits a few weights on purpose", "no gradients at all"]):
        txt(ax, 1030, 300 + k * 48, s, size=26, color=TEXT2, alpha=fade(t, tr + 0.6 + k * 0.6))
    weight_grid(ax, 1160, 520, t - tr, "wsp", b)


def s_world(ax, t, T):
    header(ax, t, "SETUP", "A tiny gridworld and a tiny network", TEXT3)
    a = fade(t, 0.3)
    cell = 52
    pulse = 0.6 + 0.4 * np.sin(t * 3)
    draw_grid(ax, 90, 190, cell, tuple(EP_AGENT), EP_TARGET, EP_OBS, view=True, alpha=a)
    txt(ax, 90, 190 + 15 * cell + 40, "● agent   ★ target   ■ obstacle   ┅ what the agent sees",
        size=20, color=TEXT2, alpha=a)
    # observation channels
    b = fade(t, T * 0.25)
    obs = env.observe(EP_AGENT, EP_TARGET, EP_OBS).reshape(2, 7, 7)
    for ch, (name, col) in enumerate([("target channel", YELLOW), ("obstacle channel", "#b0b0b0")]):
        x0, y0, c = 1000 + ch * 300, 230, 34
        txt(ax, x0, y0 - 25, name, size=22, color=TEXT2, alpha=b)
        for r in range(7):
            for cc in range(7):
                on = obs[ch, r, cc] > 0.5
                ax.add_patch(Rectangle((x0 + cc * c, y0 + r * c), c - 3, c - 3, fc=col if on else PANEL2,
                                       alpha=b, ec="none"))
        ax.add_patch(Circle((x0 + 3.5 * c - 1.5, y0 + 3.5 * c - 1.5), 8, fc=BLUE, alpha=b * pulse))
    txt(ax, 1000, 520, "2 × 7 × 7 = 98 numbers", size=26, weight="bold", alpha=b)
    # network diagram
    c_ = fade(t, T * 0.5)
    layers = [(1040, 12, "98 inputs"), (1380, 16, "16 hidden"), (1720, 5, "5 actions")]
    pts = []
    for x, n, lab in layers:
        ys = np.linspace(620, 940, n)
        pts.append((x, ys))
        txt(ax, x, 985, lab, size=22, color=TEXT2, ha="center", alpha=c_)
    for (x1, y1s), (x2, y2s) in zip(pts[:-1], pts[1:]):
        for y1 in y1s:
            for y2 in y2s:
                ax.plot([x1, x2], [y1, y2], color=BLUE, lw=0.5, alpha=0.18 * c_)
    for k, (x, ys) in enumerate(pts):
        for y in ys:
            ax.add_patch(Circle((x, y), 9, fc=[TEXT2, BLUE, AQUA][k], alpha=c_))
    for y, lab in zip(pts[2][1], env.ACTIONS):
        txt(ax, 1745, y, lab, size=18, color=TEXT2, alpha=c_)
    txt(ax, 1380, 580, "1,669 weights", size=30, weight="bold", ha="center", color=YELLOW, alpha=fade(t, T * 0.7))


TEXT_LINES = weights_to_text(CHASER).splitlines()


def s_text(ax, t, T):
    header(ax, t, "SETUP", "The whole network, as text", TEXT3)
    a = fade(t, 0.3)
    box(ax, 90, 160, 1120, 860, fc="#0c0c0c", alpha=a, r=14)
    scroll = t * 2.2
    i0 = int(scroll)
    for k in range(22):
        i = (i0 + k) % len(TEXT_LINES)
        y = 200 + (k - (scroll - i0)) * 38
        if 180 < y < 1000:
            s = TEXT_LINES[i][:66]
            col = YELLOW if s.startswith("##") else (BLUE if s.startswith("W2") else TEXT2)
            txt(ax, 120, y, s, size=17, color=col, family="monospace", alpha=a)
    b = fade(t, T * 0.35)
    txt(ax, 1280, 300, "every weight labelled", size=30, weight="bold", alpha=b)
    txt(ax, 1280, 350, "W1[h3][target r2 c5] = 0.73", size=22, color=TEXT2, family="monospace", alpha=b)
    txt(ax, 1280, 430, "≈ 6k tokens: fits in one prompt", size=24, color=TEXT2, alpha=fade(t, T * 0.45))
    c = fade(t, T * 0.6)
    box(ax, 1280, 560, 560, 170, fc=PANEL, ec=BLUE, lw=3, alpha=c)
    txt(ax, 1315, 615, "→  Gemini 3.5 Flash", size=32, weight="bold", alpha=c)
    txt(ax, 1315, 675, "had no part in designing the test", size=20, color=TEXT2, alpha=c)


def s_read(ax, t, T):
    header(ax, t, "READ", "Which network chases, which flees?", BLUE)
    nets = [("net A", NET_A, "A"), ("net B", NET_B, "B")]
    for k, (name, net, key) in enumerate(nets):
        x0 = 90 + k * 900
        a = fade(t, 0.4 + k * 0.5)
        box(ax, x0, 170, 840, 560, fc=PANEL, alpha=a)
        txt(ax, x0 + 40, 220, name, size=34, weight="bold", alpha=a)
        E = effective_map(net)[:, :49].reshape(5, 7, 7)
        E = E - E.mean(0)
        m = np.abs(E).max()
        for j, act in enumerate([1, 2, 3, 4]):
            gx, gy, c = x0 + 40 + j * 195, 300, 25
            txt(ax, gx + 3.5 * c, 280, f"'{env.ACTIONS[act]}' logit", size=18, color=TEXT2, ha="center", alpha=a)
            ax.imshow(E[act], cmap="RdBu_r", vmin=-m, vmax=m, extent=(gx, gx + 7 * c, gy + 7 * c, gy), alpha=a,
                      interpolation="nearest", zorder=3)
            ax.plot(gx + 3.5 * c, gy + 3.5 * c, "k*", ms=12, alpha=a, zorder=4)
        txt(ax, x0 + 40, 510, "red = target here raises this move", size=18, color=TEXT3, alpha=a)
        r = RES["read"]["nets"][key]
        g = fade(t, T * 0.22 + k * 0.8)
        txt(ax, x0 + 40, 580, "Gemini:", size=24, color=TEXT2, alpha=g)
        txt(ax, x0 + 195, 580, f"{r['llm_verdict']}  ·  {r['llm_confidence']}% sure", size=26, weight="bold", alpha=g)
        txt(ax, x0 + 800, 580, "✓ correct" if r["llm_correct"] else "✗ wrong", size=24,
            color=GREEN if r["llm_correct"] else RED, alpha=g, weight="bold", ha="right")
        n_ = fade(t, T * 0.62 + k * 0.5)
        txt(ax, x0 + 40, 650, "numpy:", size=24, color=TEXT2, alpha=n_)
        txt(ax, x0 + 195, 650, f"{r['baseline_verdict']}  ·  score {r['baseline_score']:+.2f}", size=26,
            weight="bold", alpha=n_)
        txt(ax, x0 + 800, 650, "✓ correct" if r["baseline_correct"] else "✗ wrong", size=24,
            color=GREEN if r["baseline_correct"] else RED, alpha=n_, weight="bold", ha="right")
    c = fade(t, T * 0.8)
    box(ax, 90, 800, 1740, 150, fc=PANEL2, alpha=c)
    txt(ax, 960, 875, "Labelled inputs make reading easy: three lines of numpy do it too.", size=32,
        ha="center", alpha=c)


def episode_panel(ax, t, roll, x0, y0, cell, label, color):
    pos, trail, flash, ncol, done = play(roll, t)
    draw_grid(ax, x0, y0, cell, pos, EP_TARGET, EP_OBS, trail=trail, view=True, flash=flash)
    txt(ax, x0, y0 - 40, label, size=28, weight="bold", color=color)
    txt(ax, x0, y0 + 15 * cell + 40, f"collisions: {ncol}", size=24, weight="bold", color=RED if ncol else TEXT2)
    reached = done and (np.array(roll[-1]["to"]) == EP_TARGET).all()
    if reached:
        txt(ax, x0 + 15 * cell, y0 + 15 * cell + 40, "reached the target ✓", size=24, ha="right", color=GREEN,
            weight="bold")
    return ncol


def s_broken(ax, t, T):
    header(ax, t, "FIX", "The chaser has never seen an obstacle", ORANGE)
    roll = ROLL_BEFORE + [dict(ROLL_BEFORE[-1])] * 0
    episode_panel(ax, max(0, t - 0.6), roll, 160, 200, 52, "before: trained on empty maps", BLUE)
    a = fade(t, T * 0.55)
    box(ax, 1100, 330, 720, 400, fc=PANEL, alpha=a)
    b = RES["fix"]["before_test"]
    txt(ax, 1460, 450, f"{b['coll'] * 100:.0f}%", size=110, weight="bold", ha="center", color=RED, alpha=a)
    txt(ax, 1460, 560, "of obstacle-map episodes", size=28, ha="center", color=TEXT2, alpha=a)
    txt(ax, 1460, 605, "end in a collision", size=28, ha="center", color=TEXT2, alpha=a)
    txt(ax, 1460, 670, "it bumps the same wall forever", size=24, ha="center", color=TEXT3, alpha=a)


def s_fix(ax, t, T):
    header(ax, t, "FIX", "Gemini's edit: four obstacle detectors", ORANGE)
    rows = [("h5", "obstacle above", "up"), ("h10", "obstacle below", "down"),
            ("h11", "obstacle left", "left"), ("h7", "obstacle right", "right")]
    for k, (h, what, move) in enumerate(rows):
        a = fade(t, 0.6 + k * 0.7)
        y = 190 + k * 120
        box(ax, 90, y, 880, 96, fc=PANEL, alpha=a)
        txt(ax, 120, y + 48, h, size=26, weight="bold", color=YELLOW, alpha=a, family="monospace")
        txt(ax, 220, y + 48, f"fires on {what}", size=23, alpha=a)
        txt(ax, 945, y + 48, f"−40 on '{move}'", size=23, weight="bold", color=RED, alpha=a, ha="right")
    a = fade(t, 3.6)
    txt(ax, 90, 720, "b1=−10 · W1=+30 (adjacent cell) · W2=−2", size=20, color=TEXT2, alpha=a,
        family="monospace")
    fr = RES["fix"]["rounds"][-1]
    b0, b1 = RES["fix"]["before_test"], fr["test"]
    stats = [(f"{fr['n_changed']} weights", f"{fr['pct_changed']:.2f}% of the network"),
             (f"{b0['coll'] * 100:.0f}% → {b1['coll'] * 100:.0f}%", "episodes with a collision"),
             (f"{b0['succ_empty'] * 100:.0f}% → {b1['succ_empty'] * 100:.0f}%", "success on empty maps")]
    for k, (big, small) in enumerate(stats):
        s = fade(t, T * 0.55 + k * 0.6)
        x = 90 + k * 310
        txt(ax, x, 820, big, size=28, weight="bold", alpha=s, color=GREEN if k else TEXT)
        txt(ax, x, 868, small, size=17, color=TEXT2, alpha=s)
    episode_panel(ax, max(0, t - T * 0.32), ROLL_AFTER, 1060, 200, 50, "after Gemini's edit", ORANGE)


def s_control(ax, t, T):
    header(ax, t, "FIX", "Control: the same edit size, random places", ORANGE)
    fr, cm, cs = RES["fix"]["rounds"][-1]["test"], RES["fix"]["control_mean"], RES["fix"]["control_std"]
    groups = [("success on empty maps (higher is better)", "succ_empty"),
              ("episodes with a collision (lower is better)", "coll")]
    for g, (title, key) in enumerate(groups):
        y0 = 230 + g * 360
        a = fade(t, 0.5 + g * T * 0.3)
        txt(ax, 140, y0, title, size=30, weight="bold", alpha=a)
        hbar(ax, 140, y0 + 50, 1100, 70, fr[key], ORANGE, "Gemini's edit", f"{fr[key] * 100:.0f}%", t,
             0.8 + g * T * 0.3)
        hbar(ax, 140, y0 + 150, 1100, 70, cm[key], AQUA, "random edit", f"{cm[key] * 100:.0f}% ± {cs[key] * 100:.0f}",
             t, 1.4 + g * T * 0.3)
    c = fade(t, T * 0.78)
    txt(ax, 960, 990, "Which weights you edit matters, not just that you edited some.", size=30, ha="center",
        alpha=c)


def s_limit(ax, t, T):
    header(ax, t, "FIX", "…but it didn't learn to plan a detour", ORANGE)
    b0, fr, g = RES["fix"]["before_test"], RES["fix"]["rounds"][-1]["test"], RES["fix"]["gradient"]
    txt(ax, 140, 230, "success on obstacle maps", size=30, weight="bold", alpha=fade(t, 0.3))
    bars = [("before the fix", b0["succ_obst"], BLUE), ("Gemini's edit", fr["succ_obst"], ORANGE),
            ("retrained with gradients", g["succ_obst"], BLUE)]
    for k, (lab, v, col) in enumerate(bars):
        hbar(ax, 140, 290 + k * 120, 1100, 80, v, col, lab, f"{v * 100:.0f}%", t, 0.6 + k * 1.2, label_w=420)
    c = fade(t, T * 0.6)
    box(ax, 140, 720, 1640, 200, fc=PANEL, alpha=c)
    txt(ax, 960, 790, "The edit removed a failure.", size=38, ha="center", weight="bold", alpha=c)
    txt(ax, 960, 860, "It didn't add the skill of going around obstacles.", size=32, ha="center", color=TEXT2,
        alpha=c)


def s_write(ax, t, T):
    header(ax, t, "WRITE", "From all zeros to a working policy", AQUA)
    W1 = WRITTEN.get()["W1"]
    nz = np.argwhere(np.abs(W1) > 0)
    shown = int(len(nz) * ease((t - 0.8) / (T * 0.35)))
    a = fade(t, 0.3)
    txt(ax, 90, 180, "W1: 16 hidden units × 98 inputs, written by Gemini", size=22, color=TEXT2, alpha=a)
    c, rh = 9, 17
    for i in range(16):
        ax.add_patch(Rectangle((90, 210 + i * (rh + 4)), 98 * c, rh, fc=PANEL2, alpha=a, ec="none"))
    for (i, j) in nz[:shown]:
        v = W1[i, j]
        ax.add_patch(Rectangle((90 + j * c, 210 + i * (rh + 4)), c - 1, rh, fc=AQUA if v > 0 else RED, ec="none"))
    txt(ax, 90, 575, f"{min(shown, len(nz))} W1 weights set  ({RES['write']['llm']['n_nonzero']} of 1,669 in total)",
        size=22, weight="bold", alpha=a)
    wr = RES["write"]
    txt(ax, 1050, 200, "success on obstacle maps", size=26, weight="bold", alpha=fade(t, T * 0.35))
    txt(ax, 1050, 560, "all three: 0 collisions", size=22, color=TEXT2, alpha=fade(t, T * 0.35))
    bars = [("Gemini, from zeros", wr["llm"]["succ_obst"], AQUA),
            ("Claude, from zeros", 0.648, AQUA),
            ("human-written", wr["hand"]["succ_obst"], YELLOW)]
    for k, (lab, v, col) in enumerate(bars):
        hbar(ax, 1050, 260 + k * 95, 480, 60, v, col, lab, f"{v * 100:.0f}%", t, T * 0.4 + k * 0.9, label_w=280)
    c2 = fade(t, T * 0.7)
    box(ax, 90, 640, 1740, 300, fc=PANEL, alpha=c2)
    txt(ax, 140, 705, "Gemini: target units + obstacle vetoes (−100) + sideways “detour” units", size=28, alpha=c2)
    txt(ax, 140, 775, "Human: the same idea, but votes grow with distance,", size=28, alpha=c2)
    txt(ax, 140, 825, "so the agent moves along the longer axis first, which gets it around obstacles.", size=28,
        alpha=c2)
    txt(ax, 140, 890, "Neither LLM found that rule on its own.", size=28, color=TEXT2, alpha=c2)


def s_summary(ax, t, T):
    header(ax, t, "", "What this shows, and what it doesn't")
    cards = [("READ", BLUE, "2 / 2 correct", "labelled inputs made it easy:", "numpy got 2 / 2 too"),
             ("FIX", ORANGE, "57% → 0%", "collisions; random edits break it", "no new skill: 63% vs 88%"),
             ("WRITE", AQUA, "66% success", "from zeros, never collides", "a human's version gets 87%")]
    for k, (tag, col, big, l1, l2) in enumerate(cards):
        a = fade(t, 0.5 + k * 1.4)
        x = 90 + k * 590
        box(ax, x, 190, 560, 440, fc=PANEL, alpha=a)
        box(ax, x + 40, 230, 22 + 19 * len(tag), 52, fc=col, alpha=a, r=12)
        txt(ax, x + 51 + 9.5 * len(tag), 256, tag, size=22, weight="bold", color="#ffffff", alpha=a, ha="center")
        txt(ax, x + 40, 370, big, size=38, weight="bold", alpha=a)
        txt(ax, x + 40, 460, l1, size=21, color=TEXT2, alpha=a)
        txt(ax, x + 40, 505, l2, size=21, color=TEXT2, alpha=a)
    b = fade(t, T * 0.55)
    txt(ax, 960, 730, "Edits remove failures more easily than they add skills.", size=34, ha="center",
        weight="bold", alpha=b)
    c = fade(t, T * 0.75)
    txt(ax, 960, 850, "github.com/Adityakk9031/wsp-agent-lab", size=36, ha="center", color=BLUE, weight="bold",
        alpha=c)
    txt(ax, 960, 910, "code · prompts · every Gemini answer · all results", size=24, ha="center", color=TEXT3,
        alpha=c)


DRAW = {"title": s_title, "idea": s_idea, "world": s_world, "text": s_text, "read": s_read, "broken": s_broken,
        "fix": s_fix, "control": s_control, "limit": s_limit, "write": s_write, "summary": s_summary}


# ------------------------------------------------------------------ render
def new_fig():
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    return fig, ax


def frame(fig, ax, scene, t, T, k, n):
    ax.cla()
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.set_facecolor(BG)
    DRAW[scene](ax, t, T)
    # progress bar + fade in/out between scenes
    ax.add_patch(Rectangle((0, H - 6), W * (k + min(t / T, 1)) / n, 6, fc=BLUE, alpha=0.6, ec="none"))
    edge = min(ease(t / 0.35), ease((T - t) / 0.35))
    if edge < 1:
        ax.add_patch(Rectangle((0, 0), W, H, fc=BG, alpha=1 - edge, ec="none", zorder=50))


def narrate(tmp):
    durs = []
    for i, (sid, text) in enumerate(SCENES):
        aiff, wav = os.path.join(tmp, f"{i:02d}.aiff"), os.path.join(tmp, f"{i:02d}.wav")
        subprocess.run(["say", "-v", VOICE, "-r", str(RATE), "-o", aiff, text], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", aiff, "-ar", "48000", "-ac", "2", wav], check=True)
        d = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                           "csv=p=0", wav]).decode())
        durs.append(d)
    return durs


def main():
    if "--still" in sys.argv:
        i, t = int(sys.argv[sys.argv.index("--still") + 1]), float(sys.argv[sys.argv.index("--still") + 2])
        fig, ax = new_fig()
        frame(fig, ax, SCENES[i][0], t, 30.0, i, len(SCENES))
        out = f"video/still_{i:02d}.png"
        fig.savefig(out, facecolor=BG)
        print(out)
        return

    os.makedirs("media", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        durs = narrate(tmp)
        lead, tail = 0.5, 0.9
        Ts = [lead + d + tail for d in durs]
        # one padded audio track
        parts = []
        for i, (d, T) in enumerate(zip(durs, Ts)):
            p = os.path.join(tmp, f"pad{i:02d}.wav")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(tmp, f"{i:02d}.wav"), "-af",
                            f"adelay={int(lead * 1000)}|{int(lead * 1000)},apad", "-t", f"{T:.3f}", p], check=True)
            parts.append(p)
        lst = os.path.join(tmp, "list.txt")
        open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
        audio = os.path.join(tmp, "audio.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, audio],
                       check=True)
        print("scene durations:", [round(T, 1) for T in Ts], "total", round(sum(Ts), 1), "s", flush=True)

        silent = os.path.join(tmp, "video.mp4")
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s",
                               f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                               "-preset", "medium", "-crf", "20", silent], stdin=subprocess.PIPE)
        fig, ax = new_fig()
        for k, ((sid, _), T) in enumerate(zip(SCENES, Ts)):
            nf = int(round(T * FPS))
            for f in range(nf):
                frame(fig, ax, sid, f / FPS, T, k, len(SCENES))
                fig.canvas.draw()
                ff.stdin.write(fig.canvas.buffer_rgba())
                if sid == "title" and f == nf - 1:
                    fig.savefig("media/poster.jpg", facecolor=BG, dpi=50)
            print(f"rendered {sid} ({nf} frames)", flush=True)
        ff.stdin.close()
        ff.wait()
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", silent, "-i", audio, "-c:v", "copy", "-c:a", "aac",
                        "-b:a", "160k", "-shortest", "-movflags", "+faststart", "media/wsp_explainer.mp4"], check=True)
    print("wrote media/wsp_explainer.mp4")


if __name__ == "__main__":
    main()
