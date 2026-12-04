

# wsp-agent-lab: Weight-Space Programming on a tiny gridworld agent

**▶ 3-minute narrated explainer: the idea, READ / FIX / WRITE, and every result (turn sound on)**

VIDEO_PLACEHOLDER: replace this line with the video link GitHub creates when you drag the .mp4 in here

Every animation in the video uses the project's real networks, real episodes and real results.
Regenerate it with `.venv/bin/python video/make_video.py` (needs macOS `say` and ffmpeg).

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

The main results come from **Gemini 3.5 Flash** through Google's OpenAI-compatible API (temperature 0).
Gemini had no part in designing the experiment. An earlier run, in which **Claude Opus 5.5** (the model that
wrote this code) answered by hand, is kept for comparison in [`runs/claude/`](runs/claude/). See
[Gemini vs Claude](#gemini-vs-claude) and [Who wrote which answers](#who-wrote-which-answers).

![Results chart: success on empty maps, success on obstacle maps and collision rate for every way of making the chase policy (Gemini run)](out/results_chart.png)

All rows are the chase task unless noted, with 500 test episodes per cell (FIX feedback used separate dev episodes).
"collisions" is the share of obstacle-map episodes with at least one collision. "% weights changed" is out of 1669
parameters; for nets written from zeros it's the share of non-zero weights. Same data as [`results.md`](results.md).

| model | how weights were made | % weights changed | success (empty) | success (obstacles) | collisions |
|---|---|---|---|---|---|
| scripted expert, chase+avoid (reference) | no weights (if/else rules) | – | 100.0% | 88.4% | 0.0% |
| chaser (net_A.npz) | gradient (empty maps only) | 0 (start point) | 100.0% | 42.6% | 57.4% |
| fleer (net_B.npz), flee task | gradient (empty maps only) | – | 100.0% | 62.4% | 58.8% |
| baseline_obs.npz | gradient (trained with obstacles) | 100 (separate training run) | 100.0% | 88.4% | 0.0% |
| chaser + LLM fix (Gemini, round 1) | LLM edit | 1.68 | 100.0% | 63.4% | 0.0% |
| chaser + random edit (5 seeds, mean ± sd) | random edit, matched to the LLM fix | 1.68 | 23.5% ± 17.4 | 8.5% ± 6.5 | 51.2% ± 1.8 |
| LLM-written from zeros (Gemini) | LLM write | 6.47 (non-zero) | 100.0% | 66.0% | 0.0% |
| hand-written from zeros | hand-written | 6.05 (non-zero) | 100.0% | 87.2% | 0.0% |
| hand-written, plain target−5·obstacle | hand-written | 5.75 (non-zero) | 100.0% | 78.0% | 0.0% |

### READ: which net chases and which flees?

| net | truth | Gemini verdict (confidence) | Claude verdict (confidence) | numpy baseline E = W2·W1 |
|---|---|---|---|---|
| net_A | chase | chase (100%) ✅ | chase (95%) ✅ | chase (score +0.83) ✅ |
| net_B | flee | flee (98%) ✅ | flee (93%) ✅ | flee (score −0.79) ✅ |

Every reader got both nets right. Gemini reasoned the same way Claude did, from directional "wedge" units. For net_B it
pointed out that `h11` fires when the target is to the lower right (`W1[h11][target r3 c4..c6] ≈ +1.4`) and pushes
**left** and **up** (`W2[left][h11] = +1.54`), which moves the agent away. Full prompts and answers:
[`out/read_A.md`](out/read_A.md), [`out/read_B.md`](out/read_B.md).

The numpy baseline sees the same thing without any LLM. Each panel shows where a target would raise
one action's logit (red). In A, the "up" logit lights up when the target is above; in B, the "down" logit does:

![Effective map E = W2 @ W1 for net A and net B, one 7x7 panel per action](out/effective_map.png)

Per-unit input weights. The target channel (rows 1 and 3) shows clean directional wedges. The obstacle
channel (rows 2 and 4) is untrained noise, because neither net ever saw an obstacle:

![W1 heatmaps for all 16 hidden units of net A and net B, target and obstacle channels](out/heatmaps.png)

### FIX: stop the chaser walking into obstacles

| who | round | what the LLM did | collisions (dev) | success, obstacles (dev) | success, empty (dev) |
|---|---|---|---|---|---|
| – | before | – | 56.6% | 43.4% | 100% |
| Gemini | 1 | repurposed h5, h10, h11, h7 as up/down/left/right "obstacle adjacent" detectors: `b1=-10`, `W1=+30` on the adjacent cell, `W2=-2` on the matching move (so a veto of about −40) | **0.0%** | 63.4% | 100% |
| Claude | 1 | same units, but `b1=-2`, `W1=+4`, `W2=-5`: the veto was too weak | 26.6% | 52.0% | 100% |
| Claude | 2 | after seeing round 1's result: `W1=+6`, `W2=-12`, `W2[stay]=-3` | **0.0%** | 63.4% | 100% |

Gemini solved it in one round by making the detector's activation huge, so the veto won every time. Claude needed the
feedback round. Both final fixes change the same 28 weights (1.68%) and land on **exactly** the same score. Once the veto
always wins, the net makes the same choices either way: the original chaser's preference, minus the blocked move.
Every changed weight (old → new) is in [`out/fix_results.json`](out/fix_results.json).

### WRITE: a chase-and-avoid policy from all zeros

| author | design | edits | success, obstacles | collisions |
|---|---|---|---|---|
| Gemini | 4 target-direction units (+3 to the matching move), 4 obstacle vetoes (−100), plus 4 "detour" units that boost the sideways moves when a direction is blocked | 108 | 66.0% | 0% |
| Claude | 4 half-plane target units (weight 1), 4 obstacle vetoes (−10), opposite-move penalty, stay bias | 101 | 64.8% | 0% |
| hand | like Claude's, but target weight = distance (1–3), so it moves along the longer axis first | 101 | 87.2% | 0% |
| hand, plain | `logit = target − 5·obstacle`, nothing else | 96 | 78.0% | 0% |

Both LLMs avoided every collision, and both ended about 21 points below the hand-written net. Neither gave the
target units distance weights, so neither moves along the longer axis first, which is what gets the hand-written and
gradient-trained policies around obstacle pockets. Gemini's extra detour units added only about 1 point.

### Gemini vs Claude

| | Gemini 3.5 Flash | Claude Opus 5.5 (manual) |
|---|---|---|
| READ | 2/2 correct (100%, 98% confidence) | 2/2 correct (95%, 93%) |
| FIX | collisions 0%, success 63.4%, **1 round** | collisions 0%, success 63.4%, 2 rounds |
| WRITE | 66.0% on obstacle maps | 64.8% |
| blind to the setup? | yes | no: it wrote the code, the hint and the reference |

The two models came out almost the same. So Claude's knowledge of the setup didn't inflate its scores; the results
come from the task and the hint, not from inside knowledge.

### What the numbers prove, and what they don't

- **Proves:** targeted edits beat random ones. Gemini's 28 edits took collisions from 57% to 0% with empty-map success
  at 100%. The same number of random edits of the same size dropped empty-map success to 24% and left collisions at 51%.
- **Proves:** an LLM that had nothing to do with the setup can FIX this net from text alone. Gemini did it in one shot.
- **Doesn't prove** that FIX adds ability. Success only rose to 63%, versus 88% for the gradient fix: the edit stops the
  agent walking into walls, but doesn't teach it to plan a way around them. The prompt's hint also spelled out the
  repair, and Gemini followed it almost exactly, so it shows the LLM can carry out the plan, not that it found it.
- **Doesn't prove** that LLMs read weights well. Labelled inputs made READ a lookup, 3 lines of numpy did just as well,
  and with two trials a coin flip gets 2 for 2 a quarter of the time.
- **Negative result:** both LLM-written nets (66%, 65%) were clearly worse than the hand-written one (87%). Neither model
  found the "longer axis first" rule on its own.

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

Replay the committed Gemini run without any API key. Manual mode reads the saved answers in `answers/`:

```bash
./run_all.sh
```

Ask Gemini yourself. Get a free key at https://aistudio.google.com/apikey and keep it out of the repo:

```bash
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/ LLM_MODEL=gemini-3.5-flash LLM_API_KEY=your_key ./run_all.sh
```

Any other OpenAI-compatible server works too (Ollama, OpenRouter, Groq, …). Useful extras:
- `LLM_REUSE=1` resumes an interrupted API run, reusing answers already saved in `out/llm_answers/`.
- `LLM_TIMEOUT` sets the seconds per request (default 180). Timeouts, 429s and 503s are retried with backoff.

Delete `answers/` to answer the prompts yourself by pasting into any chat. Apart from LLM response time, the pipeline
takes about 20 s on CPU.

Outputs: `results.md` (the table), `out/read_A.md` / `out/read_B.md` (prompt and answer),
`out/results_chart.png`, `out/effective_map.png`, `out/heatmaps.png`, `out/*_results.json`, and every prompt in `out/prompts/`.

### Who wrote which answers

- **`answers/`, `out/`, `results.md`, `runs/gemini-3.5-flash/`:** Gemini 3.5 Flash via the API, temperature 0.
  Gemini's API rejects the `seed` parameter, so its answers aren't seeded; re-running may give slightly different text.
- **`runs/claude/`:** Claude Opus 5.5 acting as the LLM in manual mode, in the same session that wrote the code.
  Its READ answers were written before `secret.json` was opened. But it also wrote the FIX hint and the hand-written
  reference, so those answers aren't blind.
- **The FIX stop rule** was originally "collisions dropped ≥ 20%". In the Claude run, round 1 passed that rule while still
  colliding in about a quarter of episodes, so the rule was tightened to "collision rate < 5%" before the Gemini run.
  Gemini passed the stricter rule in round 1.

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
  changing almost any 28 weights by large amounts changes behaviour. The control changes the same number of weights,
  in the same tensors, by the same amounts, at random positions. If the LLM's edit beats the control,
  the *choice* of weights mattered, not just the fact that something was edited. Here random edits cut
  empty-map success to 24% and leave collisions at 51%. The LLM edit keeps empty maps at 100% with 0 collisions.
- **Small n.** There are two READ trials, one FIX trajectory and one WRITE attempt per model, for two models.
  Evaluation uses 500 episodes per cell, so rates are accurate to about ±2–4 points.
