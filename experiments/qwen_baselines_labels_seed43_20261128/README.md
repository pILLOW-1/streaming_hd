# Previously completed Qwen Math joint A2 on seed43

Archive the saved Step/Prefix predictions of the already running joint A2 job that completed naturally. No A2 job is launched by this publication. The user's current execution priority is Streaming across all three generators. This is an exploratory split of previously inspected data; incomplete configurations remain blank in [results](result/RESULTS.md).

| Configuration | Generator | Domain | Candidates | Selection |
|---|---|---|---|---|
| Original joint A2 | Qwen3.8-27B | Math | all64 native layers | unchanged joint own-VAL ranking; shared layer47/epoch13 |

| Training parameter | Value |
|---|---|
| Assignment seed / training RNG | 43 / 42 |
| Original objective | joint three-state cross entropy |
| Optimizer | Adam, lr0.001, weight decay0.0001 |
| Batch | 256 retained Steps |
| Budget | maximum100 epochs, original patience10 |
| Selected checkpoint | one shared checkpoint for Step and Prefix |
| Thresholds | each head's own VAL F1max, strict score>threshold |
| TEST | selected frozen joint checkpoint once |
| Independent validation | all64 saved candidates, actual IDs/labels, frozen selection, hashes and CPU metrics; no detector replay |

Result files bind the model-specific assignment and immutable feature-source identities. Raw samples, weights, caches and machine paths are excluded. Prefix scores preserve the original sum of joint probabilities, including its recorded float32 upper-bound tolerance; no score clipping or modification was applied.

## Current independently accepted seed43 baseline results

The [result index](result/index.json) and [tables](result/RESULTS.md) contain only completed configurations, with method-specific immutable source, selection, threshold and validation scope in each JSON. Streaming, Compact, ICR Probe and LLM-Check retain their own recipes. Original A2 execution is cancelled; existing archive files remain historical. No inference was repeated for publication.
