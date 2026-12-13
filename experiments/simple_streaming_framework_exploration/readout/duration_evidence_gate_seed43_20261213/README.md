# Can evidence before a step protect pre-error ranking?

Scale the Step logit residual and the age-dependent event update by past evidence. All gates use frozen scores strictly before the current position.

| Gate | Value |
|---|---|
| Peak | Maximum previous Prefix |
| New | Maximum previous Step |
| High | Peak at least 0.5 |
| Trust | Peak squared |
| Always / Past | Full / Peak Step adjustment and Peak event adjustment |

| Setting | Value |
|---|---|
| Models | Qwen Logic, Fact and Science independently. Frozen WD layers 48, 47 and 47 |
| History | Ordered retained_original_step_ids only. No label inputs. Original positions verified. |
| Training | Duration Interact head fitted to TRAIN five-fold out-of-fold conditional targets with ridge 100. Half-strength offset. Prior K1 Step logit increment. |
| Variants | Event changes conditional probability only. Step changes Step only. Both changes both. Floor projects Prefix to at least the revised Step score, retaining the prior Step contribution elsewhere. |
| Science | T2 uses the earlier temporal and energy conditional estimate. T2Event adds gated duration. T2Floor projects the T2 Prefix score. |
| Evaluation | Exploratory VAL only. No TEST or model replay. |

Status: screening complete. [Validation results](result/RESULTS.md)
