# Seed43 dataset label statistics

Three models × five domains × TRAIN/VAL/TEST: all 45 cells. Question families use sorted unique IDs, a fresh Random(43) shuffle per model/domain, and floor(0.6G)/floor(0.8G) cuts. No label stratification or p target is imposed.

For **DeepSeek and Gemma, the corrected old TRAIN and accepted old VAL/TEST labels are combined into one complete per-model pool before seed43 repartitioning**. Each domain is split using all its question families from that pool; old split boundaries do not constrain the new membership. DeepSeek has **5235** trajectories and Gemma **5200** (Qwen: **5262**). The two models are processed independently, using the same accepted Qwen splitting algorithm.

Step and Prefix rates use retained positions; Answer rates use trajectories. `p_rec2` is the fraction of trajectories with at least two adjacent retained Prefix 1→0 transitions, following the [historical p definition](../../../experiments/streaming_622_p70/README.md). It is distinct from the history-negative mixture weight. All rates below show their exact numerator and denominator.

## Hallucination rates and p

| Model | Domain | Split | Trajectories / families | Positions | Step positive | Prefix positive | Answer positive | p_rec2 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | Math | TRAIN | 600 / 600 | 300980 | 10819/300980 (3.59%) | 180307/300980 (59.91%) | 174/600 (29.00%) | 216/600 (36.00%) |
| Qwen | Math | VAL | 200 / 200 | 87108 | 3864/87108 (4.44%) | 53945/87108 (61.93%) | 64/200 (32.00%) | 72/200 (36.00%) |
| Qwen | Math | TEST | 200 / 200 | 93819 | 3919/93819 (4.18%) | 58703/93819 (62.57%) | 53/200 (26.50%) | 65/200 (32.50%) |
| Qwen | Science | TRAIN | 652 / 652 | 117857 | 4294/117857 (3.64%) | 65305/117857 (55.41%) | 194/652 (29.75%) | 291/652 (44.63%) |
| Qwen | Science | VAL | 218 / 218 | 39445 | 1621/39445 (4.11%) | 20084/39445 (50.92%) | 62/218 (28.44%) | 97/218 (44.50%) |
| Qwen | Science | TEST | 218 / 218 | 32454 | 1116/32454 (3.44%) | 16457/32454 (50.71%) | 63/218 (28.90%) | 90/218 (41.28%) |
| Qwen | Logic | TRAIN | 600 / 600 | 28956 | 238/28956 (0.82%) | 3637/28956 (12.56%) | 64/600 (10.67%) | 56/600 (9.33%) |
| Qwen | Logic | VAL | 200 / 200 | 10647 | 110/10647 (1.03%) | 1216/10647 (11.42%) | 21/200 (10.50%) | 22/200 (11.00%) |
| Qwen | Logic | TEST | 200 / 200 | 10228 | 123/10228 (1.20%) | 1355/10228 (13.25%) | 14/200 (7.00%) | 28/200 (14.00%) |
| Qwen | Multi-hop | TRAIN | 695 / 695 | 29936 | 1975/29936 (6.60%) | 17474/29936 (58.37%) | 146/695 (21.01%) | 82/695 (11.80%) |
| Qwen | Multi-hop | VAL | 232 / 232 | 11316 | 710/11316 (6.27%) | 6531/11316 (57.71%) | 51/232 (21.98%) | 37/232 (15.95%) |
| Qwen | Multi-hop | TEST | 232 / 232 | 10143 | 704/10143 (6.94%) | 5998/10143 (59.13%) | 47/232 (20.26%) | 30/232 (12.93%) |
| Qwen | Factuality | TRAIN | 609 / 609 | 12132 | 1151/12132 (9.49%) | 6131/12132 (50.54%) | 241/609 (39.57%) | 86/609 (14.12%) |
| Qwen | Factuality | VAL | 203 / 203 | 4167 | 371/4167 (8.90%) | 1997/4167 (47.92%) | 78/203 (38.42%) | 31/203 (15.27%) |
| Qwen | Factuality | TEST | 203 / 203 | 3897 | 404/3897 (10.37%) | 1833/3897 (47.04%) | 83/203 (40.89%) | 31/203 (15.27%) |
| DeepSeek | Math | TRAIN | 616 / 616 | 140879 | 9378/140879 (6.66%) | 111704/140879 (79.29%) | 335/616 (54.38%) | 178/616 (28.90%) |
| DeepSeek | Math | VAL | 206 / 206 | 48897 | 3489/48897 (7.14%) | 37884/48897 (77.48%) | 107/206 (51.94%) | 71/206 (34.47%) |
| DeepSeek | Math | TEST | 206 / 206 | 49215 | 3627/49215 (7.37%) | 39530/49215 (80.32%) | 114/206 (55.34%) | 73/206 (35.44%) |
| DeepSeek | Science | TRAIN | 635 / 635 | 102824 | 6778/102824 (6.59%) | 86873/102824 (84.49%) | 450/635 (70.87%) | 167/635 (26.30%) |
| DeepSeek | Science | VAL | 212 / 212 | 34225 | 2209/34225 (6.45%) | 28827/34225 (84.23%) | 147/212 (69.34%) | 50/212 (23.58%) |
| DeepSeek | Science | TEST | 212 / 212 | 31527 | 2460/31527 (7.80%) | 27186/31527 (86.23%) | 142/212 (66.98%) | 54/212 (25.47%) |
| DeepSeek | Logic | TRAIN | 600 / 600 | 27784 | 1552/27784 (5.59%) | 10437/27784 (37.56%) | 225/600 (37.50%) | 73/600 (12.17%) |
| DeepSeek | Logic | VAL | 200 / 200 | 10047 | 681/10047 (6.78%) | 4370/10047 (43.50%) | 77/200 (38.50%) | 24/200 (12.00%) |
| DeepSeek | Logic | TEST | 200 / 200 | 9424 | 571/9424 (6.06%) | 3783/9424 (40.14%) | 76/200 (38.00%) | 21/200 (10.50%) |
| DeepSeek | Multi-hop | TRAIN | 688 / 688 | 10548 | 1549/10548 (14.69%) | 5862/10548 (55.57%) | 424/688 (61.63%) | 59/688 (8.58%) |
| DeepSeek | Multi-hop | VAL | 230 / 230 | 4080 | 525/4080 (12.87%) | 2448/4080 (60.00%) | 142/230 (61.74%) | 16/230 (6.96%) |
| DeepSeek | Multi-hop | TEST | 230 / 230 | 3850 | 578/3850 (15.01%) | 2293/3850 (59.56%) | 147/230 (63.91%) | 19/230 (8.26%) |
| DeepSeek | Factuality | TRAIN | 600 / 600 | 2116 | 491/2116 (23.20%) | 1026/2116 (48.49%) | 408/600 (68.00%) | 2/600 (0.33%) |
| DeepSeek | Factuality | VAL | 200 / 200 | 3838 | 169/3838 (4.40%) | 3504/3838 (91.30%) | 142/200 (71.00%) | 0/200 (0.00%) |
| DeepSeek | Factuality | TEST | 200 / 200 | 743 | 172/743 (23.15%) | 369/743 (49.66%) | 133/200 (66.50%) | 3/200 (1.50%) |
| Gemma | Math | TRAIN | 600 / 600 | 35282 | 1690/35282 (4.79%) | 18548/35282 (52.57%) | 222/600 (37.00%) | 84/600 (14.00%) |
| Gemma | Math | VAL | 200 / 200 | 12063 | 598/12063 (4.96%) | 5835/12063 (48.37%) | 74/200 (37.00%) | 38/200 (19.00%) |
| Gemma | Math | TEST | 200 / 200 | 11466 | 522/11466 (4.55%) | 6076/11466 (52.99%) | 83/200 (41.50%) | 34/200 (17.00%) |
| Gemma | Science | TRAIN | 628 / 628 | 32278 | 1060/32278 (3.28%) | 13333/32278 (41.31%) | 169/628 (26.91%) | 136/628 (21.66%) |
| Gemma | Science | VAL | 209 / 209 | 11866 | 532/11866 (4.48%) | 5822/11866 (49.06%) | 67/209 (32.06%) | 43/209 (20.57%) |
| Gemma | Science | TEST | 210 / 210 | 9091 | 291/9091 (3.20%) | 2948/9091 (32.43%) | 57/210 (27.14%) | 44/210 (20.95%) |
| Gemma | Logic | TRAIN | 600 / 600 | 19825 | 197/19825 (0.99%) | 2848/19825 (14.37%) | 82/600 (13.67%) | 34/600 (5.67%) |
| Gemma | Logic | VAL | 200 / 200 | 6481 | 73/6481 (1.13%) | 1100/6481 (16.97%) | 25/200 (12.50%) | 11/200 (5.50%) |
| Gemma | Logic | TEST | 200 / 200 | 6631 | 81/6631 (1.22%) | 879/6631 (13.26%) | 20/200 (10.00%) | 14/200 (7.00%) |
| Gemma | Multi-hop | TRAIN | 691 / 691 | 5966 | 542/5966 (9.08%) | 2449/5966 (41.05%) | 115/691 (16.64%) | 19/691 (2.75%) |
| Gemma | Multi-hop | VAL | 231 / 231 | 2437 | 178/2437 (7.30%) | 894/2437 (36.68%) | 38/231 (16.45%) | 7/231 (3.03%) |
| Gemma | Multi-hop | TEST | 231 / 231 | 1865 | 185/1865 (9.92%) | 821/1865 (44.02%) | 36/231 (15.58%) | 6/231 (2.60%) |
| Gemma | Factuality | TRAIN | 600 / 600 | 9089 | 401/9089 (4.41%) | 2657/9089 (29.23%) | 185/600 (30.83%) | 38/600 (6.33%) |
| Gemma | Factuality | VAL | 200 / 200 | 4259 | 221/4259 (5.19%) | 2417/4259 (56.75%) | 78/200 (39.00%) | 14/200 (7.00%) |
| Gemma | Factuality | TEST | 200 / 200 | 3599 | 157/3599 (4.36%) | 1776/3599 (49.35%) | 55/200 (27.50%) | 20/200 (10.00%) |

## N/U/R composition

N=(Step=1, Prefix=1), U=(Step=0, Prefix=1), R=(Step=0, Prefix=0). The forbidden (1,0) pair is absent.

| Model | Domain | Split | N / positions | U / positions | R / positions |
|---|---|---|---:|---:|---:|
| Qwen | Math | TRAIN | 10819/300980 (3.59%) | 169488/300980 (56.31%) | 120673/300980 (40.09%) |
| Qwen | Math | VAL | 3864/87108 (4.44%) | 50081/87108 (57.49%) | 33163/87108 (38.07%) |
| Qwen | Math | TEST | 3919/93819 (4.18%) | 54784/93819 (58.39%) | 35116/93819 (37.43%) |
| Qwen | Science | TRAIN | 4294/117857 (3.64%) | 61011/117857 (51.77%) | 52552/117857 (44.59%) |
| Qwen | Science | VAL | 1621/39445 (4.11%) | 18463/39445 (46.81%) | 19361/39445 (49.08%) |
| Qwen | Science | TEST | 1116/32454 (3.44%) | 15341/32454 (47.27%) | 15997/32454 (49.29%) |
| Qwen | Logic | TRAIN | 238/28956 (0.82%) | 3399/28956 (11.74%) | 25319/28956 (87.44%) |
| Qwen | Logic | VAL | 110/10647 (1.03%) | 1106/10647 (10.39%) | 9431/10647 (88.58%) |
| Qwen | Logic | TEST | 123/10228 (1.20%) | 1232/10228 (12.05%) | 8873/10228 (86.75%) |
| Qwen | Multi-hop | TRAIN | 1975/29936 (6.60%) | 15499/29936 (51.77%) | 12462/29936 (41.63%) |
| Qwen | Multi-hop | VAL | 710/11316 (6.27%) | 5821/11316 (51.44%) | 4785/11316 (42.29%) |
| Qwen | Multi-hop | TEST | 704/10143 (6.94%) | 5294/10143 (52.19%) | 4145/10143 (40.87%) |
| Qwen | Factuality | TRAIN | 1151/12132 (9.49%) | 4980/12132 (41.05%) | 6001/12132 (49.46%) |
| Qwen | Factuality | VAL | 371/4167 (8.90%) | 1626/4167 (39.02%) | 2170/4167 (52.08%) |
| Qwen | Factuality | TEST | 404/3897 (10.37%) | 1429/3897 (36.67%) | 2064/3897 (52.96%) |
| DeepSeek | Math | TRAIN | 9378/140879 (6.66%) | 102326/140879 (72.63%) | 29175/140879 (20.71%) |
| DeepSeek | Math | VAL | 3489/48897 (7.14%) | 34395/48897 (70.34%) | 11013/48897 (22.52%) |
| DeepSeek | Math | TEST | 3627/49215 (7.37%) | 35903/49215 (72.95%) | 9685/49215 (19.68%) |
| DeepSeek | Science | TRAIN | 6778/102824 (6.59%) | 80095/102824 (77.90%) | 15951/102824 (15.51%) |
| DeepSeek | Science | VAL | 2209/34225 (6.45%) | 26618/34225 (77.77%) | 5398/34225 (15.77%) |
| DeepSeek | Science | TEST | 2460/31527 (7.80%) | 24726/31527 (78.43%) | 4341/31527 (13.77%) |
| DeepSeek | Logic | TRAIN | 1552/27784 (5.59%) | 8885/27784 (31.98%) | 17347/27784 (62.44%) |
| DeepSeek | Logic | VAL | 681/10047 (6.78%) | 3689/10047 (36.72%) | 5677/10047 (56.50%) |
| DeepSeek | Logic | TEST | 571/9424 (6.06%) | 3212/9424 (34.08%) | 5641/9424 (59.86%) |
| DeepSeek | Multi-hop | TRAIN | 1549/10548 (14.69%) | 4313/10548 (40.89%) | 4686/10548 (44.43%) |
| DeepSeek | Multi-hop | VAL | 525/4080 (12.87%) | 1923/4080 (47.13%) | 1632/4080 (40.00%) |
| DeepSeek | Multi-hop | TEST | 578/3850 (15.01%) | 1715/3850 (44.55%) | 1557/3850 (40.44%) |
| DeepSeek | Factuality | TRAIN | 491/2116 (23.20%) | 535/2116 (25.28%) | 1090/2116 (51.51%) |
| DeepSeek | Factuality | VAL | 169/3838 (4.40%) | 3335/3838 (86.89%) | 334/3838 (8.70%) |
| DeepSeek | Factuality | TEST | 172/743 (23.15%) | 197/743 (26.51%) | 374/743 (50.34%) |
| Gemma | Math | TRAIN | 1690/35282 (4.79%) | 16858/35282 (47.78%) | 16734/35282 (47.43%) |
| Gemma | Math | VAL | 598/12063 (4.96%) | 5237/12063 (43.41%) | 6228/12063 (51.63%) |
| Gemma | Math | TEST | 522/11466 (4.55%) | 5554/11466 (48.44%) | 5390/11466 (47.01%) |
| Gemma | Science | TRAIN | 1060/32278 (3.28%) | 12273/32278 (38.02%) | 18945/32278 (58.69%) |
| Gemma | Science | VAL | 532/11866 (4.48%) | 5290/11866 (44.58%) | 6044/11866 (50.94%) |
| Gemma | Science | TEST | 291/9091 (3.20%) | 2657/9091 (29.23%) | 6143/9091 (67.57%) |
| Gemma | Logic | TRAIN | 197/19825 (0.99%) | 2651/19825 (13.37%) | 16977/19825 (85.63%) |
| Gemma | Logic | VAL | 73/6481 (1.13%) | 1027/6481 (15.85%) | 5381/6481 (83.03%) |
| Gemma | Logic | TEST | 81/6631 (1.22%) | 798/6631 (12.03%) | 5752/6631 (86.74%) |
| Gemma | Multi-hop | TRAIN | 542/5966 (9.08%) | 1907/5966 (31.96%) | 3517/5966 (58.95%) |
| Gemma | Multi-hop | VAL | 178/2437 (7.30%) | 716/2437 (29.38%) | 1543/2437 (63.32%) |
| Gemma | Multi-hop | TEST | 185/1865 (9.92%) | 636/1865 (34.10%) | 1044/1865 (55.98%) |
| Gemma | Factuality | TRAIN | 401/9089 (4.41%) | 2256/9089 (24.82%) | 6432/9089 (70.77%) |
| Gemma | Factuality | VAL | 221/4259 (5.19%) | 2196/4259 (51.56%) | 1842/4259 (43.25%) |
| Gemma | Factuality | TEST | 157/3599 (4.36%) | 1619/3599 (44.98%) | 1823/3599 (50.65%) |

## Negative-history mixture

For retained position i, H_i=1 iff a strictly earlier retained Prefix label is 1; the current position is excluded. For each target, pre negatives are target=0,H_i=0 and post negatives are target=0,H_i=1. `rho_neg_history=post/all negatives`. With the full positive pool fixed, A_all=(1−rho)A_pre+rho A_post when both negative pools exist. These are label-population counts, not measured detector AUROCs.

| Model | Domain | Split | Target | Pre negatives | Post negatives | rho: post / all negatives |
|---|---|---|---|---:|---:|---:|
| Qwen | Math | TRAIN | Step | 24104 | 266057 | 266057/290161 (91.69%) |
| Qwen | Math | TRAIN | Prefix | 24069 | 96604 | 96604/120673 (80.05%) |
| Qwen | Math | VAL | Step | 7578 | 75666 | 75666/83244 (90.90%) |
| Qwen | Math | VAL | Prefix | 7563 | 25600 | 25600/33163 (77.19%) |
| Qwen | Math | TEST | Step | 7263 | 82637 | 82637/89900 (91.92%) |
| Qwen | Math | TEST | Prefix | 7239 | 27877 | 27877/35116 (79.39%) |
| Qwen | Science | TRAIN | Step | 19265 | 94298 | 94298/113563 (83.04%) |
| Qwen | Science | TRAIN | Prefix | 19165 | 33387 | 33387/52552 (63.53%) |
| Qwen | Science | VAL | Step | 6721 | 31103 | 31103/37824 (82.23%) |
| Qwen | Science | VAL | Prefix | 6695 | 12666 | 12666/19361 (65.42%) |
| Qwen | Science | TEST | Step | 6840 | 24498 | 24498/31338 (78.17%) |
| Qwen | Science | TEST | Prefix | 6808 | 9189 | 9189/15997 (57.44%) |
| Qwen | Logic | TRAIN | Step | 22347 | 6371 | 6371/28718 (22.18%) |
| Qwen | Logic | TRAIN | Prefix | 22319 | 3000 | 3000/25319 (11.85%) |
| Qwen | Logic | VAL | Step | 8111 | 2426 | 2426/10537 (23.02%) |
| Qwen | Logic | VAL | Prefix | 8101 | 1330 | 1330/9431 (14.10%) |
| Qwen | Logic | TEST | Step | 6982 | 3123 | 3123/10105 (30.91%) |
| Qwen | Logic | TEST | Prefix | 6972 | 1901 | 1901/8873 (21.42%) |
| Qwen | Multi-hop | TRAIN | Step | 9852 | 18109 | 18109/27961 (64.77%) |
| Qwen | Multi-hop | TRAIN | Prefix | 9827 | 2635 | 2635/12462 (21.14%) |
| Qwen | Multi-hop | VAL | Step | 3792 | 6814 | 6814/10606 (64.25%) |
| Qwen | Multi-hop | VAL | Prefix | 3777 | 1008 | 1008/4785 (21.07%) |
| Qwen | Multi-hop | TEST | Step | 3322 | 6117 | 6117/9439 (64.81%) |
| Qwen | Multi-hop | TEST | Prefix | 3315 | 830 | 830/4145 (20.02%) |
| Qwen | Factuality | TRAIN | Step | 5122 | 5859 | 5859/10981 (53.36%) |
| Qwen | Factuality | TRAIN | Prefix | 5086 | 915 | 915/6001 (15.25%) |
| Qwen | Factuality | VAL | Step | 1794 | 2002 | 2002/3796 (52.74%) |
| Qwen | Factuality | VAL | Prefix | 1784 | 386 | 386/2170 (17.79%) |
| Qwen | Factuality | TEST | Step | 1662 | 1831 | 1831/3493 (52.42%) |
| Qwen | Factuality | TEST | Prefix | 1653 | 411 | 411/2064 (19.91%) |
| DeepSeek | Math | TRAIN | Step | 16667 | 114834 | 114834/131501 (87.33%) |
| DeepSeek | Math | TRAIN | Prefix | 16641 | 12534 | 12534/29175 (42.96%) |
| DeepSeek | Math | VAL | Step | 6146 | 39262 | 39262/45408 (86.46%) |
| DeepSeek | Math | VAL | Prefix | 6132 | 4881 | 4881/11013 (44.32%) |
| DeepSeek | Math | TEST | Step | 5518 | 40070 | 40070/45588 (87.90%) |
| DeepSeek | Math | TEST | Prefix | 5504 | 4181 | 4181/9685 (43.17%) |
| DeepSeek | Science | TRAIN | Step | 10562 | 85484 | 85484/96046 (89.00%) |
| DeepSeek | Science | TRAIN | Prefix | 10513 | 5438 | 5438/15951 (34.09%) |
| DeepSeek | Science | VAL | Step | 3414 | 28602 | 28602/32016 (89.34%) |
| DeepSeek | Science | VAL | Prefix | 3404 | 1994 | 1994/5398 (36.94%) |
| DeepSeek | Science | TEST | Step | 3111 | 25956 | 25956/29067 (89.30%) |
| DeepSeek | Science | TEST | Prefix | 3096 | 1245 | 1245/4341 (28.68%) |
| DeepSeek | Logic | TRAIN | Step | 15817 | 10415 | 10415/26232 (39.70%) |
| DeepSeek | Logic | TRAIN | Prefix | 15802 | 1545 | 1545/17347 (8.91%) |
| DeepSeek | Logic | VAL | Step | 5089 | 4277 | 4277/9366 (45.67%) |
| DeepSeek | Logic | VAL | Prefix | 5082 | 595 | 595/5677 (10.48%) |
| DeepSeek | Logic | TEST | Step | 5102 | 3751 | 3751/8853 (42.37%) |
| DeepSeek | Logic | TEST | Prefix | 5099 | 542 | 542/5641 (9.61%) |
| DeepSeek | Multi-hop | TRAIN | Step | 3826 | 5173 | 5173/8999 (57.48%) |
| DeepSeek | Multi-hop | TRAIN | Prefix | 3794 | 892 | 892/4686 (19.04%) |
| DeepSeek | Multi-hop | VAL | Step | 1467 | 2088 | 2088/3555 (58.73%) |
| DeepSeek | Multi-hop | VAL | Prefix | 1455 | 177 | 177/1632 (10.85%) |
| DeepSeek | Multi-hop | TEST | Step | 1321 | 1951 | 1951/3272 (59.63%) |
| DeepSeek | Multi-hop | TEST | Prefix | 1311 | 246 | 246/1557 (15.80%) |
| DeepSeek | Factuality | TRAIN | Step | 1037 | 588 | 588/1625 (36.18%) |
| DeepSeek | Factuality | TRAIN | Prefix | 1029 | 61 | 61/1090 (5.60%) |
| DeepSeek | Factuality | VAL | Step | 316 | 3353 | 3353/3669 (91.39%) |
| DeepSeek | Factuality | VAL | Prefix | 313 | 21 | 21/334 (6.29%) |
| DeepSeek | Factuality | TEST | Step | 356 | 215 | 215/571 (37.65%) |
| DeepSeek | Factuality | TEST | Prefix | 346 | 28 | 28/374 (7.49%) |
| Gemma | Math | TRAIN | Step | 13401 | 20191 | 20191/33592 (60.11%) |
| Gemma | Math | TRAIN | Prefix | 13375 | 3359 | 3359/16734 (20.07%) |
| Gemma | Math | VAL | Step | 4643 | 6822 | 6822/11465 (59.50%) |
| Gemma | Math | VAL | Prefix | 4624 | 1604 | 1604/6228 (25.75%) |
| Gemma | Math | TEST | Step | 4148 | 6796 | 6796/10944 (62.10%) |
| Gemma | Math | TEST | Prefix | 4134 | 1256 | 1256/5390 (23.30%) |
| Gemma | Science | TRAIN | Step | 14834 | 16384 | 16384/31218 (52.48%) |
| Gemma | Science | TRAIN | Prefix | 14761 | 4184 | 4184/18945 (22.08%) |
| Gemma | Science | VAL | Step | 4462 | 6872 | 6872/11334 (60.63%) |
| Gemma | Science | VAL | Prefix | 4429 | 1615 | 1615/6044 (26.72%) |
| Gemma | Science | TEST | Step | 4634 | 4166 | 4166/8800 (47.34%) |
| Gemma | Science | TEST | Prefix | 4600 | 1543 | 1543/6143 (25.12%) |
| Gemma | Logic | TRAIN | Step | 15947 | 3681 | 3681/19628 (18.75%) |
| Gemma | Logic | TRAIN | Prefix | 15925 | 1052 | 1052/16977 (6.20%) |
| Gemma | Logic | VAL | Step | 5044 | 1364 | 1364/6408 (21.29%) |
| Gemma | Logic | VAL | Prefix | 5035 | 346 | 346/5381 (6.43%) |
| Gemma | Logic | TEST | Step | 5138 | 1412 | 1412/6550 (21.56%) |
| Gemma | Logic | TEST | Prefix | 5128 | 624 | 624/5752 (10.85%) |
| Gemma | Multi-hop | TRAIN | Step | 3120 | 2304 | 2304/5424 (42.48%) |
| Gemma | Multi-hop | TRAIN | Prefix | 3100 | 417 | 417/3517 (11.86%) |
| Gemma | Multi-hop | VAL | Step | 1117 | 1142 | 1142/2259 (50.55%) |
| Gemma | Multi-hop | VAL | Prefix | 1110 | 433 | 433/1543 (28.06%) |
| Gemma | Multi-hop | TEST | Step | 987 | 693 | 693/1680 (41.25%) |
| Gemma | Multi-hop | TEST | Prefix | 983 | 61 | 61/1044 (5.84%) |
| Gemma | Factuality | TRAIN | Step | 5022 | 3666 | 3666/8688 (42.20%) |
| Gemma | Factuality | TRAIN | Prefix | 4989 | 1443 | 1443/6432 (22.43%) |
| Gemma | Factuality | VAL | Step | 1377 | 2661 | 2661/4038 (65.90%) |
| Gemma | Factuality | VAL | Prefix | 1371 | 471 | 471/1842 (25.57%) |
| Gemma | Factuality | TEST | Step | 1509 | 1933 | 1933/3442 (56.16%) |
| Gemma | Factuality | TEST | Prefix | 1502 | 321 | 321/1823 (17.61%) |

## Data provenance and validation

DeepSeek/Gemma use the completed 6258-case TRAIN audit, applying only unambiguous HIGH judgments with explicit legal corrections. Accepted earlier VAL/TEST labels are reused before repartitioning. Answer and source metadata are unchanged. The correction ledger contains 77771 changed TRAIN positions; 114 whole-case application holds and 8 position exclusions preserve original labels.

Independent arithmetic checks match every numerator; all split family assignments, complete coverage, retained-position alignment, binary domains and Step≤Prefix were verified. Qwen aggregates exactly match its previous accepted report.

| Model | Assets manifest SHA-256 | Seed43 split SHA-256 |
|---|---|---|
| Qwen | `905096595e58d3502974921defecc57b85cc5950f2fb5fde7fbb6b0e358499d3` | `eafb51a6f37777c6df71f02e4fa9b5693e7a7c87c99517eedd92952c1e2a4ea2` |
| DeepSeek | `fbd38f05a28e914d1776200bc4a784e09229e4173e6922834f352efd72459862` | `d61aeb2036a88ab0d4fc1ceeae97e084b338f02fdc555585253695dbb0ce5ef7` |
| Gemma | `fbd38f05a28e914d1776200bc4a784e09229e4173e6922834f352efd72459862` | `af34bf543c0cfa642f4126f2566d03a4aef4a5f6b777c7079e3d8333ff724686` |

Hugging Face immutable release: [`f6cd7493df282dab05c76cd5a729ad23dcc08853`](https://huggingface.co/datasets/pillow-streaming/streaming-hd-v1/tree/f6cd7493df282dab05c76cd5a729ad23dcc08853). Complete clean readback passed for all **30 DeepSeek/Gemma splits and 15 Qwen splits**, with full-row label/content hashes matching. Qwen assignment bytes and data pins, repository visibility and unrelated branches are unchanged.

[Full-precision statistics and validation](statistics.json) · [CSV](statistics.csv). Only counts, proportions and content hashes are published; no samples or audit prose.
