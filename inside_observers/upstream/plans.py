"""Sizes of synthetic experiments. Inference gets dense matrices only."""
SIZES=[
 ((3,3,2,2,2),96),
 ((4,4,2,2,2),96),
 ((5,5,2,2,2),96),
 ((6,6,2,2,2),96),
 ((3,3,4,4,2,2),64),
 ((3,3,5,5,2,2),32),
 ((4,4,6,6,2),24),
 ((4,4,4,3,3,2,2),8),
]
def cases():
    return [(g,i,ds) for g,(ds,count) in enumerate(SIZES) for i in range(count)]
