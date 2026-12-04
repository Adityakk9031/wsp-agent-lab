# Results

LLM: manual mode (answers pasted / read from answers/*.md; see README for who wrote them). Chase task unless noted. 500 test episodes per cell (seed 1; FIX feedback
used different dev episodes). "collisions" = share of obstacle-map episodes with at least one collision.
"% weights changed" is out of 1669 parameters; for nets written from zeros it is the share of non-zero weights.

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

## READ

| net | truth | LLM verdict (confidence) | numpy baseline E = W2·W1 |
|---|---|---|---|
| net_A | chase | chase (95%) ✅ | chase (score +0.83) ✅ |
| net_B | flee | flee (93%) ✅ | flee (score -0.79) ✅ |
