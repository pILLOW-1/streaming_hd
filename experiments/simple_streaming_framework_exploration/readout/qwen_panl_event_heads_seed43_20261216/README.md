# Qwen | Post-step newline and event heads
Can a boundary representation or its change distinguish repair and re-entry? A virtual double newline reads each prefix without entering later steps. Native frozen features include the original generation history. Only chronological retained original step IDs enter the detector. Labels are targets and diagnostic masks only.

| Arm | Step | Event input |
|---|---|---|
| E0 | exp3 | exp3 |
| E1 | exp3 | newline |
| E2 | exp3 | newline difference |
| E3 | exp3 | previous and current newline concatenated |
| E4 | exp3 | exp3 and newline difference concatenated |

| Setting | Value |
|---|---|
| Split / initialization | 43 / 42 |
| Qwen3.8-27B | Science 47, Logic 48, Fact 47 |
| Training | Adam 0.001, WD 0.01, 100 epochs, patience 10, whole shuffled trajectories until at least 256 positions |
| Loss | Step and Prefix BCE, detached Step in recurrence |
| Selection | Joint VAL AUROC, mean AP, lower loss. No TEST |
| Initial reference | Zero vector for missing previous newline |

Status: 15/15 validation fits verified. [Results](result/RESULTS.md). No TEST.

## Reproduction

The [extractor](code/extract.py) reads the Qwen3.8-27B checkpoint at revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 with Transformers 5.5.4, PyTorch 2.8.0 and BF16. A local ready marker signals verified model availability. The private data.gz contains records [domain, split, sample ID, original token IDs through final retained endpoint, steps]. Each ordered step is [original ID, inclusive start, exclusive end, Step label, Prefix label]. No answer or TEST data are used. Run extract.py then verify.py in a clean directory per domain. Extraction launches fit.py automatically.

The [branch implementation](code/branch.py) uses original absolute positions for native tokens. Each virtual newline has its own self-attention key and accesses earlier native keys. It cannot modify native convolution or recurrent history. An independent synthetic prefix check compares these states to separately evaluated prefixes by cosine similarity. This is a numerical check, not a guarantee of bitwise equivalence.
