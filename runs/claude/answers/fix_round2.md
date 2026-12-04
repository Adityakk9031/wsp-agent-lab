{
"edits": [
{
"param": "b1",
"index": [
5
],
"value": -2.0
},
{
"param": "W1",
"index": [
5,
66
],
"value": 6.0
},
{
"param": "W2",
"index": [
0,
5
],
"value": -3.0
},
{
"param": "W2",
"index": [
1,
5
],
"value": -12.0
},
{
"param": "W2",
"index": [
2,
5
],
"value": 0.0
},
{
"param": "W2",
"index": [
3,
5
],
"value": 0.0
},
{
"param": "W2",
"index": [
4,
5
],
"value": 0.0
},
{
"param": "b1",
"index": [
10
],
"value": -2.0
},
{
"param": "W1",
"index": [
10,
80
],
"value": 6.0
},
{
"param": "W2",
"index": [
0,
10
],
"value": -3.0
},
{
"param": "W2",
"index": [
1,
10
],
"value": 0.0
},
{
"param": "W2",
"index": [
2,
10
],
"value": -12.0
},
{
"param": "W2",
"index": [
3,
10
],
"value": 0.0
},
{
"param": "W2",
"index": [
4,
10
],
"value": 0.0
},
{
"param": "b1",
"index": [
11
],
"value": -2.0
},
{
"param": "W1",
"index": [
11,
72
],
"value": 6.0
},
{
"param": "W2",
"index": [
0,
11
],
"value": -3.0
},
{
"param": "W2",
"index": [
1,
11
],
"value": 0.0
},
{
"param": "W2",
"index": [
2,
11
],
"value": 0.0
},
{
"param": "W2",
"index": [
3,
11
],
"value": -12.0
},
{
"param": "W2",
"index": [
4,
11
],
"value": 0.0
},
{
"param": "b1",
"index": [
7
],
"value": -2.0
},
{
"param": "W1",
"index": [
7,
74
],
"value": 6.0
},
{
"param": "W2",
"index": [
0,
7
],
"value": -3.0
},
{
"param": "W2",
"index": [
1,
7
],
"value": 0.0
},
{
"param": "W2",
"index": [
2,
7
],
"value": 0.0
},
{
"param": "W2",
"index": [
3,
7
],
"value": 0.0
},
{
"param": "W2",
"index": [
4,
7
],
"value": -12.0
}
],
"rationale": "Attempt 1 halved collisions but did not stop them, so the veto was smaller than the logit gap in some states: a single strongly-tuned unit like h2 adds ~1.57*1.53=2.4 to 'down', and several such units stack, so the winning logit can lead by ~10. Revised: same four repurposed units (h5=up/66, h10=down/80, h11=left/72, h7=right/74), b1=-2 keeps them silent without an adjacent obstacle, W1=+6 makes them fire at >=3.4, W2=-12 on the blocked action subtracts >=40, which no target-driven gap can overcome. W2[stay]=-3 on each detector so that, once the preferred move is vetoed, the agent sidesteps instead of standing still."
}