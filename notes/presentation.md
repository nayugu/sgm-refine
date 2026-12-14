# Presentation

## Main results

KITTI 2015 validation split (43 scenes). Lower is better.

| Method             | D1 (%)   | bad-3 (%) | EPE (px) |
| ------------------ | -------: | --------: | -------: |
| Raw SGM            |    14.64 |     14.88 |     3.68 |
| Post-processed SGM |    13.15 |     13.37 |     3.34 |
| LURN (ours)        | **7.08** |  **7.36** | **1.46** |

## Uncertainty

Area under the sparsification error (AUSE) for each way of ranking pixels by uncertainty. Lower is better.

| Ranking              | AUSE EPE (px) | AUSE D1 (%) |
| -------------------- | ------------: | ----------: |
| Predicted *b* (ours) |     **0.219** |    **0.40** |
| Left-right check     |         0.523 |        2.65 |
| Random               |         1.131 |        6.66 |
