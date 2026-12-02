# wsp-agent-lab: Weight-Space Programming on a tiny gridworld agent

**Weight-Space Programming (WSP)** means changing a neural network by having a language model *read
and edit its weights directly, by reasoning*. No gradient descent is involved. The LLM looks at the
numbers, says what they mean, and writes new numbers.

Background reading:
- The WSP idea: https://rikiyat.github.io/blog/weight-space-programming/
- A sceptical take on it: https://www.seangoedecke.com/llms-are-not-superhuman-at-reading-and-writing-neural-network-weights/

## The three moves

| move | question | script |
|---|---|---|
| **READ** | Given only the weights, what does this network do? | `read.py` |
| **FIX** | This network fails in situation X. Edit a few weights so it stops failing, without breaking anything else. | `fix.py` |
| **WRITE** | Starting from all zeros, write a network that does Y. | `write.py` |

## Results

> The LLM answers behind these numbers were written by Claude Opus 5.5 in manual mode, in the same
> session that wrote the code, so this is **not** a blind test of an independent LLM. See
> [Who wrote the committed answers](#who-wrote-the-committed-answers).

![Results chart: success on empty maps, success on obstacle maps and collision rate for every way of making the chase policy](out/results_chart.png)

All rows are the chase task unless noted, with 500 test episodes per cell (FIX feedback used separate dev episodes).
"collisions" is the share of obstacle-map episodes with at least one collision. "% weights changed" is out of 1669
parameters; for nets written from zeros it's the share of non-zero weights. Same data as [`results.md`](results.md).

| model | how weights were made | % weights changed | success (empty) | success (obstacles) | collisions |
|---|---|---|---|---|---|
| scripted expert, chase+avoid (reference) | no weights (if/else rules) | – | 100.0% | 88.4% | 0.0% |
| chaser (net_A.npz) | gradient (empty maps only) | 0 (start point) | 100.0% | 42.6% | 57.4% |
| fleer (net_B.npz), flee task | gradient (empty maps only) | – | 100.0% | 62.4% | 58.8% |
| baseline_obs.npz | gradient (trained with obstacles) | 100 (separate training run) | 100.0% | 88.4% | 0.0% |
| chaser + LLM fix, round 1 | LLM edit | 1.68 | 100.0% | 53.6% | 25.2% |
| chaser + LLM fix, round 2 | LLM edit | 1.68 | 100.0% | 63.4% | 0.0% |
| chaser + random edit (5 seeds, mean ± sd) | random edit, matched to last LLM fix | 1.68 | 52.8% ± 30.5 | 17.5% ± 9.2 | 51.2% ± 3.0 |
| LLM-written from zeros | LLM write | 6.05 (non-zero) | 100.0% | 64.8% | 0.0% |
| hand-written from zeros | hand-written | 6.05 (non-zero) | 100.0% | 87.2% | 0.0% |
| hand-written, plain target−5·obstacle | hand-written | 5.75 (non-zero) | 100.0% | 78.0% | 0.0% |

### READ: which net chases and which flees?

| net | truth | LLM verdict (confidence) | numpy baseline E = W2·W1 |
|---|---|---|---|
| net_A | chase | chase (95%) ✅ | chase (score +0.83) ✅ |
| net_B | flee | flee (93%) ✅ | flee (score −0.79) ✅ |

Both readers got both nets right. The LLM cited "wedge" units: in net_A, a unit that fires when the target is
below pushes the *down* logit (`W2[down][h2] = +1.53`); in net_B, the matching unit pushes *up*
(`W2[up][h5] = +0.95`). Full prompts and answers: [`out/read_A.md`](out/read_A.md), [`out/read_B.md`](out/read_B.md).

The numpy baseline sees the same thing without any LLM. Each panel shows where a target would raise
one action's logit (red). In A, the "up" logit lights up when the target is above; in B, the "down" logit does:

![Effective map E = W2 @ W1 for net A and net B, one 7x7 panel per action](out/effective_map.png)

Per-unit input weights. The target channel (rows 1 and 3) shows clean directional wedges. The obstacle
channel (rows 2 and 4) is untrained noise, because neither net ever saw an obstacle:

![W1 heatmaps for all 16 hidden units of net A and net B, target and obstacle channels](out/heatmaps.png)

### FIX: stop the chaser walking into obstacles

| round | what the LLM did | collisions (dev) | success, obstacles (dev) | success, empty (dev) |
|---|---|---|---|---|
| before | – | 56.6% | 43.4% | 100% |
| 1 | repurposed h5, h10, h11, h7 as up/down/left/right "obstacle adjacent" detectors: `b1=-2`, `W1=+4` on the adjacent cell, `W2=-5` on the matching move | 26.6% | 52.0% | 100% |
| 2 | after seeing round 1's result: same units, veto raised to `W1=+6`, `W2=-12`, plus `W2[stay]=-3` so a blocked agent sidesteps | **0.0%** | 63.4% | 100% |

28 weights (1.68%) changed in both rounds. Round 1 failed because a −5 veto was smaller than the logit gaps
the trained units produce. The feedback loop caught that. Every changed weight (old → new) is in
[`out/fix_results.json`](out/fix_results.json).

### WRITE: a chase-and-avoid policy from all zeros

| author | design | success, obstacles | collisions |
|---|---|---|---|
| LLM | 4 half-plane target units (weight 1 on every cell in that direction), 4 obstacle vetoes (−10), opposite-move penalty, stay bias | 64.8% | 0% |
| hand | same layout, but target weight = distance (1–3), so it moves along the longer axis first | 87.2% | 0% |
| hand, plain | `logit = target − 5·obstacle`, nothing else | 78.0% | 0% |

All three avoid every collision. The LLM version loses 22 points because, without distance weights, it
always prefers vertical moves on diagonals and gets stuck in obstacle pockets more often.

### What the numbers prove, and what they don't

- **Proves:** targeted edits beat random ones. 28 edits took collisions from 57% to 0% with empty-map success at 100%.
  The same number of random edits of the same size dropped empty-map success to 53% and left collisions at 51%.
- **Proves:** forward passes as feedback work here. Round 1's veto was too weak; seeing its own result let round 2 fix it.
- **Doesn't prove** that FIX adds ability. Success only rose to 63%, versus 88% for the gradient fix: the edit stops the
  agent walking into walls, but doesn't teach it to plan a way around them.
- **Doesn't prove** that LLMs read weights well. Labelled inputs made READ a lookup, 3 lines of numpy did just as well,
  and with two trials a coin flip gets 2 for 2 a quarter of the time.
- **Negative result:** the LLM-written net (65%) was clearly worse than the hand-written one (87%). One model wrote the
  hint, the reference and the answers, so none of this measures an independent LLM.

## The setup

- `env.py`: 15×15 gridworld with an egocentric 7×7 view (the agent is always at the centre). The input is 98 numbers:
  a one-hot target channel plus an obstacle channel. There are 5 actions (stay, up, down, left, right).
  Tasks are **chase** (reach the target in 20 steps) and **flee** (be ≥ 6 away after 10 steps). The scripted experts act on the observation only.
- `model.py`: MLP 98 → 16 (ReLU) → 5 with argmax policy. That's 1669 parameters.
  `weights_to_text` prints every weight with a meaning label (`W1[h3][target r2 c0..c6] = …`), about 5–6k tokens.
- `train.py`: **the only file with gradients.** Behaviour cloning on 20k expert-labelled states.
  It produces a chaser and a fleer (both trained without obstacles) under the shuffled names `net_A` / `net_B`,
  with the answer sealed in `secret.json`. It also produces `baseline_obs.npz`, a chaser trained *with* obstacles (the gradient fix).
- Every other script calls `forbid_gradients()`. This turns autograd off and makes `.backward()`,
  `torch.autograd.grad` and any optimizer constructor raise. Outside `train.py`, weights can only change through the JSON edit API in `edits.py`.
- `llm.py`: an OpenAI-compatible client. Without env vars it falls back to **MANUAL mode** (print the prompt, paste the answer).

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:14b ./run_all.sh
```

Without `LLM_BASE_URL`/`LLM_MODEL`, the run uses manual mode. Answers already saved in `answers/<tag>.md` are replayed.
Delete that folder to answer the prompts yourself. The pipeline itself takes about 20 s on CPU.

Outputs: `results.md` (the table), `out/read_A.md` / `out/read_B.md` (prompt and answer),
`out/results_chart.png`, `out/effective_map.png`, `out/heatmaps.png`, `out/*_results.json`, and every prompt in `out/prompts/`.

### Who wrote the committed answers

No LLM server was configured when these results were made. The answers in `answers/` were written by
**Claude Opus 5.5 acting as the LLM in manual mode**, in the same chat session that wrote this code.
Take that into account:
- READ answers were written from the weight dump alone, before `secret.json` was opened. But the author
  of the answers also designed the environment and its labels.
- The FIX hint and the hand-written WRITE reference were also written by the same model, so FIX/WRITE are
  **not** a blind test of an independent LLM. Re-run with your own model (API mode) to get one.
- FIX round 1's stop rule was originally "collisions dropped ≥ 20%". Round 1 passed it (57% → 27%) while still
  colliding in about a quarter of episodes, so the rule was tightened to "collision rate < 5%" to match the
  stated goal, and round 2 was run. Both rounds are in the table.

## Limits: what this toy can and can't show

- **Tiny net.** There are 16 hidden units and 1669 weights. All of them fit in one prompt, and most hidden units
  are clean "target is in this wedge" detectors. Real networks are 10⁶–10¹² times larger, with superposed
  features and no units you can read on their own.
- **Labelled inputs make reading easy.** Every input weight comes with its meaning ("target r2 c5"). In this
  project READ is mostly a lookup, and the 3-line numpy baseline (`E = W2 @ W1`, then a signed direction
  score) gets it right just as well. A correct READ here says nothing about reading an unlabelled residual stream.
- **Edits remove failures but rarely add abilities.** The FIX vetoes moves into obstacles, so collisions go to 0.
  But the net never learned to *plan a detour*, so obstacle-map success only rises to 63%. The gradient-trained
  `baseline_obs` and the scripted expert reach 88%. The edit removed a failure mode without adding the skill.
- **Why the random control matters.** "We changed 28 weights and behaviour changed" proves nothing by itself:
  changing almost any 28 weights by ±12 changes behaviour. The control changes the same number of weights,
  in the same tensors, by the same amounts, at random positions. If the LLM's edit beats the control,
  the *choice* of weights mattered, not just the fact that something was edited. Here random edits cut
  empty-map success to 53% and leave collisions at 51%. The LLM edit keeps empty maps at 100% with 0 collisions.
- **Small n.** There are two READ trials, one FIX trajectory and one WRITE attempt, each by one model.
  Evaluation uses 500 episodes per cell, so rates are accurate to about ±2–4 points. The LLM itself is a sample size of one.
