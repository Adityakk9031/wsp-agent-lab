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
`out/effective_map.png`, `out/heatmaps.png`, `out/*_results.json`, and every prompt in `out/prompts/`.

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
