Queries evaluated: 15 (of 15)

| Method | P@5 | P@10 | R@10 | F1@10 | MAP | nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 | 0.773 | 0.600 | 0.499 | 0.531 | 0.457 | 0.549 |
| Semantic | 0.907 | 0.833 | 0.790 | 0.776 | 0.741 | 0.852 |
| Hybrid (RRF) | 0.787 | 0.727 | 0.610 | 0.648 | 0.591 | 0.697 |

Binary relevance (grade >= 1) for P, R, F1 and MAP (Manning ch. 8); nDCG@10 uses grades 1-2 (BEIR).
MAP is computed over the top 10 results; relevant passages outside them count as missed.

Average precision per query:

| Query | BM25 | Semantic | Hybrid (RRF) |
|---|---|---|---|
| q01: Warren Buffett Berkshire Hathaway | 0.77 | 0.77 | 0.77 |
| q02: Qatar Grand Prix safety car | 0.26 | 0.75 | 0.57 |
| q03: aphantasia mental imagery | 0.68 | 0.77 | 0.77 |
| q04: brain organoids | 0.71 | 0.71 | 0.71 |
| q05: menopause hormone therapy estrogen | 0.60 | 0.67 | 0.67 |
| q06: chip export rules | 0.00 | 0.98 | 0.17 |
| q07: adult children who cut off contact with their parents | 0.59 | 0.58 | 0.56 |
| q08: how to bargain for a better deal | 0.32 | 0.59 | 0.42 |
| q09: why is the night sky dark | 0.56 | 0.83 | 0.83 |
| q10: gut bacteria passed between people | 0.39 | 0.77 | 0.66 |
| q11: animals that fight like boxers | 0.33 | 0.81 | 0.67 |
| q12: giant animals that disappeared after humans showed up | 0.49 | 0.71 | 0.71 |
| q13: hackers using AI to break into companies faster | 0.00 | 0.76 | 0.00 |
| q14: what keeps couples together for decades | 0.45 | 0.51 | 0.55 |
| q15: what happens to your body if you fall into a black hole | 0.69 | 0.91 | 0.81 |
