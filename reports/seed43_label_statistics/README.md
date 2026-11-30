# Seed43 label statistics

> Current three-model statistics: [dataset/seed43](../dataset/seed43/README.md). This earlier Qwen-only report is retained as its original validation receipt.

Question-family random 6:2:2 split, seed43; detector training seed42. Qwen uses the accepted updated labels. DeepSeek and Gemma remain blank until their corrected source, per-model seed43 assignment and immutable Hugging Face release are accepted. No seed42 statistics are substituted.

Step and Prefix hallucination rates use retained positions as their denominator. Answer rates use trajectories. All fractions below show their numerator and denominator.

## Qwen coverage and hallucination rates

| Domain | Split | Trajectories / families | Positions | Step positive / positions | Prefix positive / positions | Answer positive / trajectories |
|---|---|---:|---:|---:|---:|---:|
| Math | TRAIN | 600 / 600 | 300980 | 10819/300980 (3.59%) | 180307/300980 (59.91%) | 174/600 (29.00%) |
| Math | VAL | 200 / 200 | 87108 | 3864/87108 (4.44%) | 53945/87108 (61.93%) | 64/200 (32.00%) |
| Math | TEST | 200 / 200 | 93819 | 3919/93819 (4.18%) | 58703/93819 (62.57%) | 53/200 (26.50%) |
| Science | TRAIN | 652 / 652 | 117857 | 4294/117857 (3.64%) | 65305/117857 (55.41%) | 194/652 (29.75%) |
| Science | VAL | 218 / 218 | 39445 | 1621/39445 (4.11%) | 20084/39445 (50.92%) | 62/218 (28.44%) |
| Science | TEST | 218 / 218 | 32454 | 1116/32454 (3.44%) | 16457/32454 (50.71%) | 63/218 (28.90%) |
| Logic | TRAIN | 600 / 600 | 28956 | 238/28956 (0.82%) | 3637/28956 (12.56%) | 64/600 (10.67%) |
| Logic | VAL | 200 / 200 | 10647 | 110/10647 (1.03%) | 1216/10647 (11.42%) | 21/200 (10.50%) |
| Logic | TEST | 200 / 200 | 10228 | 123/10228 (1.20%) | 1355/10228 (13.25%) | 14/200 (7.00%) |
| Multi-hop | TRAIN | 695 / 695 | 29936 | 1975/29936 (6.60%) | 17474/29936 (58.37%) | 146/695 (21.01%) |
| Multi-hop | VAL | 232 / 232 | 11316 | 710/11316 (6.27%) | 6531/11316 (57.71%) | 51/232 (21.98%) |
| Multi-hop | TEST | 232 / 232 | 10143 | 704/10143 (6.94%) | 5998/10143 (59.13%) | 47/232 (20.26%) |
| Factuality | TRAIN | 609 / 609 | 12132 | 1151/12132 (9.49%) | 6131/12132 (50.54%) | 241/609 (39.57%) |
| Factuality | VAL | 203 / 203 | 4167 | 371/4167 (8.90%) | 1997/4167 (47.92%) | 78/203 (38.42%) |
| Factuality | TEST | 203 / 203 | 3897 | 404/3897 (10.37%) | 1833/3897 (47.04%) | 83/203 (40.89%) |

## Historical p definition and N/U/R composition

`p_rec2` retains the published meaning of p: the fraction of trajectories with at least two Prefix 1→0 transitions in the retained sequence. Its denominator is trajectories. It is not the history-negative mixture weight. [Published definition](../../experiments/streaming_622_p70/README.md). The random seed43 split does not enforce the historical p≥70% split target.

N=(Step=1, Prefix=1), U=(Step=0, Prefix=1), R=(Step=0, Prefix=0). N/U/R proportions use all retained positions; Step=1, Prefix=0 is forbidden and checked absent.

| Domain | Split | p_rec2: trajectories / trajectories | N / positions | U / positions | R / positions |
|---|---|---:|---:|---:|---:|
| Math | TRAIN | 216/600 (36.00%) | 10819/300980 (3.59%) | 169488/300980 (56.31%) | 120673/300980 (40.09%) |
| Math | VAL | 72/200 (36.00%) | 3864/87108 (4.44%) | 50081/87108 (57.49%) | 33163/87108 (38.07%) |
| Math | TEST | 65/200 (32.50%) | 3919/93819 (4.18%) | 54784/93819 (58.39%) | 35116/93819 (37.43%) |
| Science | TRAIN | 291/652 (44.63%) | 4294/117857 (3.64%) | 61011/117857 (51.77%) | 52552/117857 (44.59%) |
| Science | VAL | 97/218 (44.50%) | 1621/39445 (4.11%) | 18463/39445 (46.81%) | 19361/39445 (49.08%) |
| Science | TEST | 90/218 (41.28%) | 1116/32454 (3.44%) | 15341/32454 (47.27%) | 15997/32454 (49.29%) |
| Logic | TRAIN | 56/600 (9.33%) | 238/28956 (0.82%) | 3399/28956 (11.74%) | 25319/28956 (87.44%) |
| Logic | VAL | 22/200 (11.00%) | 110/10647 (1.03%) | 1106/10647 (10.39%) | 9431/10647 (88.58%) |
| Logic | TEST | 28/200 (14.00%) | 123/10228 (1.20%) | 1232/10228 (12.05%) | 8873/10228 (86.75%) |
| Multi-hop | TRAIN | 82/695 (11.80%) | 1975/29936 (6.60%) | 15499/29936 (51.77%) | 12462/29936 (41.63%) |
| Multi-hop | VAL | 37/232 (15.95%) | 710/11316 (6.27%) | 5821/11316 (51.44%) | 4785/11316 (42.29%) |
| Multi-hop | TEST | 30/232 (12.93%) | 704/10143 (6.94%) | 5294/10143 (52.19%) | 4145/10143 (40.87%) |
| Factuality | TRAIN | 86/609 (14.12%) | 1151/12132 (9.49%) | 4980/12132 (41.05%) | 6001/12132 (49.46%) |
| Factuality | VAL | 31/203 (15.27%) | 371/4167 (8.90%) | 1626/4167 (39.02%) | 2170/4167 (52.08%) |
| Factuality | TEST | 31/203 (15.27%) | 404/3897 (10.37%) | 1429/3897 (36.67%) | 2064/3897 (52.96%) |

## Negative-history mixture for A_pre / A_post

For retained position i, H_i=1 iff an earlier retained position in the same trajectory has Prefix=1. The current Prefix label is excluded. For each target independently, pre negatives have target=0,H_i=0; post negatives have target=0,H_i=1. Define rho_neg_history=post negatives/all negatives. Keep the complete target-positive pool fixed for both A_pre and A_post. Consequently A_all=(1−rho_neg_history)A_pre+rho_neg_history A_post when both negative pools exist. These are population-composition counts, not newly measured detector AUROCs. A missing class makes its AUROC undefined.

| Domain | Split | Target | All negatives | Pre negatives | Post negatives | rho_neg_history: post / all negatives |
|---|---|---|---:|---:|---:|---:|
| Math | TRAIN | Step | 290161 | 24104 | 266057 | 266057/290161 (91.69%) |
| Math | TRAIN | Prefix | 120673 | 24069 | 96604 | 96604/120673 (80.05%) |
| Math | VAL | Step | 83244 | 7578 | 75666 | 75666/83244 (90.90%) |
| Math | VAL | Prefix | 33163 | 7563 | 25600 | 25600/33163 (77.19%) |
| Math | TEST | Step | 89900 | 7263 | 82637 | 82637/89900 (91.92%) |
| Math | TEST | Prefix | 35116 | 7239 | 27877 | 27877/35116 (79.39%) |
| Science | TRAIN | Step | 113563 | 19265 | 94298 | 94298/113563 (83.04%) |
| Science | TRAIN | Prefix | 52552 | 19165 | 33387 | 33387/52552 (63.53%) |
| Science | VAL | Step | 37824 | 6721 | 31103 | 31103/37824 (82.23%) |
| Science | VAL | Prefix | 19361 | 6695 | 12666 | 12666/19361 (65.42%) |
| Science | TEST | Step | 31338 | 6840 | 24498 | 24498/31338 (78.17%) |
| Science | TEST | Prefix | 15997 | 6808 | 9189 | 9189/15997 (57.44%) |
| Logic | TRAIN | Step | 28718 | 22347 | 6371 | 6371/28718 (22.18%) |
| Logic | TRAIN | Prefix | 25319 | 22319 | 3000 | 3000/25319 (11.85%) |
| Logic | VAL | Step | 10537 | 8111 | 2426 | 2426/10537 (23.02%) |
| Logic | VAL | Prefix | 9431 | 8101 | 1330 | 1330/9431 (14.10%) |
| Logic | TEST | Step | 10105 | 6982 | 3123 | 3123/10105 (30.91%) |
| Logic | TEST | Prefix | 8873 | 6972 | 1901 | 1901/8873 (21.42%) |
| Multi-hop | TRAIN | Step | 27961 | 9852 | 18109 | 18109/27961 (64.77%) |
| Multi-hop | TRAIN | Prefix | 12462 | 9827 | 2635 | 2635/12462 (21.14%) |
| Multi-hop | VAL | Step | 10606 | 3792 | 6814 | 6814/10606 (64.25%) |
| Multi-hop | VAL | Prefix | 4785 | 3777 | 1008 | 1008/4785 (21.07%) |
| Multi-hop | TEST | Step | 9439 | 3322 | 6117 | 6117/9439 (64.81%) |
| Multi-hop | TEST | Prefix | 4145 | 3315 | 830 | 830/4145 (20.02%) |
| Factuality | TRAIN | Step | 10981 | 5122 | 5859 | 5859/10981 (53.36%) |
| Factuality | TRAIN | Prefix | 6001 | 5086 | 915 | 915/6001 (15.25%) |
| Factuality | VAL | Step | 3796 | 1794 | 2002 | 2002/3796 (52.74%) |
| Factuality | VAL | Prefix | 2170 | 1784 | 386 | 386/2170 (17.79%) |
| Factuality | TEST | Step | 3493 | 1662 | 1831 | 1831/3493 (52.42%) |
| Factuality | TEST | Prefix | 2064 | 1653 | 411 | 411/2064 (19.91%) |

## DeepSeek and Gemma: pending accepted seed43 data

| Model | Domain | Split | Positions | Step rate | Prefix rate | Answer rate | p_rec2 |
|---|---|---|---:|---:|---:|---:|---:|
| deepseek_r1_distill_llama_8b | Math | TRAIN |  |  |  |  |  |
| deepseek_r1_distill_llama_8b | Math | VAL |  |  |  |  |  |
| deepseek_r1_distill_llama_8b | Math | TEST |  |  |  |  |  |
| deepseek_r1_distill_llama_8b | Science | TRAIN |  |  |  |  |  |
| deepseek_r1_distill_llama_8b | Science | VAL |  |  |  |  |  |
| deepseek_r1_distill_llama_8b | Science | TEST |  |  |  |  |  |
| deepseek_r1_distill_llama_8b | Logic | TRAIN |  |  |  |  |  |
| deepseek_r1_distill_llama_8b | Logic | VAL |  |  |  |  |  |
| deepseek_r1_distill_llama_8b | Logic | TEST |  |  |  |  |  |
| deepseek_r1_distill_llama_8b | Multi-hop | TRAIN |  |  |  |  |  |
| deepseek_r1_distill_llama_8b | Multi-hop | VAL |  |  |  |  |  |
| deepseek_r1_distill_llama_8b | Multi-hop | TEST |  |  |  |  |  |
| deepseek_r1_distill_llama_8b | Factuality | TRAIN |  |  |  |  |  |
| deepseek_r1_distill_llama_8b | Factuality | VAL |  |  |  |  |  |
| deepseek_r1_distill_llama_8b | Factuality | TEST |  |  |  |  |  |
| gemma_4_31b_it | Math | TRAIN |  |  |  |  |  |
| gemma_4_31b_it | Math | VAL |  |  |  |  |  |
| gemma_4_31b_it | Math | TEST |  |  |  |  |  |
| gemma_4_31b_it | Science | TRAIN |  |  |  |  |  |
| gemma_4_31b_it | Science | VAL |  |  |  |  |  |
| gemma_4_31b_it | Science | TEST |  |  |  |  |  |
| gemma_4_31b_it | Logic | TRAIN |  |  |  |  |  |
| gemma_4_31b_it | Logic | VAL |  |  |  |  |  |
| gemma_4_31b_it | Logic | TEST |  |  |  |  |  |
| gemma_4_31b_it | Multi-hop | TRAIN |  |  |  |  |  |
| gemma_4_31b_it | Multi-hop | VAL |  |  |  |  |  |
| gemma_4_31b_it | Multi-hop | TEST |  |  |  |  |  |
| gemma_4_31b_it | Factuality | TRAIN |  |  |  |  |  |
| gemma_4_31b_it | Factuality | VAL |  |  |  |  |  |
| gemma_4_31b_it | Factuality | TEST |  |  |  |  |  |

## Source identity and validation

- Canonical Qwen SPLIT SHA-256: `eafb51a6f37777c6df71f02e4fa9b5693e7a7c87c99517eedd92952c1e2a4ea2`.
- Assets MANIFEST SHA-256: `905096595e58d3502974921defecc57b85cc5950f2fb5fde7fbb6b0e358499d3`.
- All manifest-listed files match their hashes. All five domains × three splits are covered, with unique sample IDs, complete coverage, disjoint question families and sample IDs between splits, aligned retained positions, binary labels and Step≤Prefix.
- A separate calculation matches every aggregate in the parent check; historical p counts independently match the existing frozen seed43 statistics. No samples, raw text or review prose are exported.
- Full-precision aggregate values, source label hashes and independent-check receipt hashes: [statistics.json](statistics.json).
