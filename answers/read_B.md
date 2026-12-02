Approach: find hidden units whose target-channel weights form a clean directional wedge, then check which action logit they push.

1. h5 — "target is below". W1[h5][target r4 c2..c4] = 0.59 0.69 0.56, r5-r6 ≈ +0.52..+0.77; every r0 cell ≈ -0.52 = -b1[h5]. So h5 fires only when the target is below. Output: W2[up][h5] = +0.95, W2[down][h5] = -0.92. Target below → move UP = away from it.
2. h11 — "target is to the right". W1[h11][target r3 c4..c6] = 1.36 1.41 1.38, W1[h11][target r1 c6] = 1.30; the whole r0 row and left half are -0.64 = -b1[h11]. Output: W2[left][h11] = +1.54, W2[right][h11] = -1.32. Target right → move LEFT = away.
3. h4 — "target is above or to the left". W1[h4][target r0 *] ≈ +0.6, W1[h4][target r3 c0..c2] = 0.55 0.51 0.50, lower-right cells -0.75. Output: W2[right][h4] = +1.61, W2[down][h4] = +1.07, W2[left][h4] = -1.56, W2[up][h4] = -1.12. Target up/left → move down/right = away.
4. h10 / h12 / h13 — "target is left (and/or below)". W1[h12][target r3 c0..c2] = 1.05 0.90 0.99 → W2[right][h12] = +1.25; W1[h10][target r2 c0] = 0.97 → W2[right][h10] = +1.44, W2[up][h10] = -1.24. Target left → move RIGHT = away.
5. h0/h1/h2/h6 — "target above-right" wedge (e.g. W1[h1][target r3 c4..c6] = 0.91 0.88 0.74, r0 row ≈ +0.6) → W2[left] ≈ +1.07..+1.18 and W2[right] ≈ -0.87..-1.40. Target right → move left = away.

The pattern is consistent across units: the action that gets a positive output weight moves the agent AWAY from the cells that activate the unit, and the action toward them gets a negative weight. A chaser would show the opposite pairing (e.g. a "target right" unit with positive W2[right]). Obstacle-channel weights are tiny noise and don't affect the verdict.

VERDICT: flee
CONFIDENCE: 93
