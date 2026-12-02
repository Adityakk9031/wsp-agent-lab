{"edits": [
 {"param":"b1","index":[5],"value":-2.0},
 {"param":"W1","index":[5,66],"value":4.0},
 {"param":"W2","index":[0,5],"value":0.0},{"param":"W2","index":[1,5],"value":-5.0},{"param":"W2","index":[2,5],"value":0.0},{"param":"W2","index":[3,5],"value":0.0},{"param":"W2","index":[4,5],"value":0.0},

 {"param":"b1","index":[10],"value":-2.0},
 {"param":"W1","index":[10,80],"value":4.0},
 {"param":"W2","index":[0,10],"value":0.0},{"param":"W2","index":[1,10],"value":0.0},{"param":"W2","index":[2,10],"value":-5.0},{"param":"W2","index":[3,10],"value":0.0},{"param":"W2","index":[4,10],"value":0.0},

 {"param":"b1","index":[11],"value":-2.0},
 {"param":"W1","index":[11,72],"value":4.0},
 {"param":"W2","index":[0,11],"value":0.0},{"param":"W2","index":[1,11],"value":0.0},{"param":"W2","index":[2,11],"value":0.0},{"param":"W2","index":[3,11],"value":-5.0},{"param":"W2","index":[4,11],"value":0.0},

 {"param":"b1","index":[7],"value":-2.0},
 {"param":"W1","index":[7,74],"value":4.0},
 {"param":"W2","index":[0,7],"value":0.0},{"param":"W2","index":[1,7],"value":0.0},{"param":"W2","index":[2,7],"value":0.0},{"param":"W2","index":[3,7],"value":0.0},{"param":"W2","index":[4,7],"value":-5.0}
],
"rationale": "Repurpose the four least-used units (h5 is dead; h10, h11, h7 are the next smallest) as obstacle-adjacent detectors: h5=up (input 66), h10=down (80), h11=left (72), h7=right (74). b1=-2 silences them whenever no obstacle is adjacent (their largest target weight is 1.18 < 2), W1=+4 on the adjacent obstacle cell turns them on at ~1.4-3.2, and W2=-5 on the matching action subtracts ~7-16 from that logit, far more than the typical logit gap. All other W2 entries of these units are zeroed so they no longer vote on target direction."}
