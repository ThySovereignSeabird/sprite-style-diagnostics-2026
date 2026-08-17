"""Constants."""

W_LATERAL = 1
W_DIAGONAL = 0.707
weighted_adjacencies = [
    (-1,-1,W_DIAGONAL),(-1,0,W_LATERAL),(-1,1,W_DIAGONAL),(0,1,W_LATERAL),
    (1,1,W_DIAGONAL),(1,0,W_LATERAL),(1,-1,W_DIAGONAL),(0,-1,W_LATERAL)
]
lateral_adjacencies = weighted_adjacencies[::2]
