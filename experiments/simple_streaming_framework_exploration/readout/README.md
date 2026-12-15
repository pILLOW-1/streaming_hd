# Simple Streaming: readout exploration

Explore historical readout changes under the corrected-label seed43 protocol. Each experiment keeps its motivation, training parameters, selection protocol and verified results. Reuse accepted controls without refitting.

| ID | Configuration | Domains | Status | Records |
|---|---|---|---|---|
| relation_readout_r64_k4_seed43_20261130 | Causal relation readout r64 k4 | Qwen Logic, Fact | Independently CPU accepted | [Experiment](relation_readout_r64_k4_seed43_20261130/README.md), [results](relation_readout_r64_k4_seed43_20261130/result/RESULTS.md) |
| relation_readout_c_memory_r16_k4_seed43_20261130 | Prefix c + causal relation memory, r16 k4 | Qwen Factuality, Logic | Complete independently accepted | [Experiment](relation_readout_c_memory_r16_k4_seed43_20261130/README.md), [results](relation_readout_c_memory_r16_k4_seed43_20261130/result/RESULTS.md) |
| learnable_prefix_step_attention_seed43_20261130 | Legacy MLP Prefix aggregation over Steps | Qwen Factuality, Logic | Complete independently accepted | [Experiment](learnable_prefix_step_attention_seed43_20261130/README.md), [results](learnable_prefix_step_attention_seed43_20261130/result/RESULTS.md) |
| learnable_step_attention_seed43_20261130 | Legacy MLP Step aggregation | Qwen Factuality, Logic | Complete independently accepted | [Experiment](learnable_step_attention_seed43_20261130/README.md), [results](learnable_step_attention_seed43_20261130/result/RESULTS.md) |
| learnable_exponential_seed43_20261201 | Learnable exponential coefficients initialized at 3 and 0.003 | Qwen Logic, Fact | Independently CPU accepted | [Results](learnable_exponential_seed43_20261201/result/RESULTS.md) |
| shared_error_rejudgment_seed43_20261201 | Shared raw-token historical-error rejudgment; matched lambda=0 and lambda=1 recovery supervision | Qwen Logic, Fact | Independently CPU accepted | [Results](shared_error_rejudgment_seed43_20261201/result/RESULTS.md) |
| hami_step_fixed_prefix_seed43_20261201 | HaMI Step scorer; unchanged fixed-exponential conditional Prefix | Qwen Logic, Fact | Accepted: Logic, Factuality | [Results](hami_step_fixed_prefix_seed43_20261201/result/RESULTS.md) |
| shared_adapter_dual_query_seed43_20261201 | Shared rank64 token adapter with fixed or learned dual queries | Qwen Logic, Fact | Independently CPU accepted | [Results](shared_adapter_dual_query_seed43_20261201/result/RESULTS.md) |
| prefix_adapter_residual_seed43_20261201 | Prefix-only rank64 token adapter and residual readout; original Step pooling | Qwen Logic, Fact | Accepted: Factuality, Logic | [Results](prefix_adapter_residual_seed43_20261201/result/RESULTS.md) |
| previous_state_uniform_prefix_seed43_20261202 | Previous-state conditioned with token-mean or Step-mean Prefix pooling | Qwen Logic, Fact | Accepted: Factuality, Logic | [Results](previous_state_uniform_prefix_seed43_20261202/result/RESULTS.md) |
| history_current_query_seed43_20261203 | Historical query over current-Step tokens; g1 residual only | Qwen Logic, Fact | COMPLETE_INDEPENDENT_CPU_ACCEPTED | [Results](history_current_query_seed43_20261203/result/RESULTS.md) |
| causal_token_encoder_seed43_20261206 | Causal token encoder64L1 | Qwen Logic, Fact, Science | Accepted: Logic, Factuality, Science; all requested domains complete | [Results](causal_token_encoder_seed43_20261206/result/RESULTS.md) |
| fixed_exponential_trajectory_batch_seed43_20261206 | Fixed exponential trajectory batch | Qwen Math, Science, Logic, Multi-hop, Fact | Accepted: all five requested domains complete | [Results](fixed_exponential_trajectory_batch_seed43_20261206/result/RESULTS.md), [Math / Multi-hop results](fixed_exponential_trajectory_batch_seed43_20261206/extensions/cetus_math_multihop_20261206/README.md) |
| correction_readout_raw_probe_seed43_20261206 | Raw endpoint/Step/Prefix correction probes; no normalization | Qwen Logic, Fact, Science | COMPLETE_INDEPENDENTLY_ACCEPTED | [Results](correction_readout_raw_probe_seed43_20261206/result/RESULTS.md) |
| correction_probe_iteration_curves_seed43_20261206 | Nine fixed raw correction probes; TRAIN/VAL iteration curves, no TEST | Qwen Logic, Fact, Science | COMPLETE_INDEPENDENT_TRAIN_VAL_CURVES_ACCEPTED | [Results](correction_probe_iteration_curves_seed43_20261206/result/RESULTS.md) |
| correction_probe_pca_seed43_20261206 | TRAIN-only PCA32/128/512 correction probes; no TEST | Qwen Logic, Fact, Science | COMPLETE_INDEPENDENT_TRAIN_VAL_CURVES_ACCEPTED | [Results](correction_probe_pca_seed43_20261206/result/RESULTS.md) |
| correction_step_learnable_adam_seed43_20261206 | Simple Adam fixed vs learnable Step pooling correction probes; no TEST | Qwen Logic, Fact, Science | COMPLETE_INDEPENDENT_TRAIN_VAL_CURVES_ACCEPTED | [Results](correction_step_learnable_adam_seed43_20261206/result/RESULTS.md) |
| correction_prefix_wd_simple_adam_seed43_20261206 | Fixed c_t Adam weight-decay sweep; no TEST | Qwen Logic, Fact, Science | COMPLETE_INDEPENDENT_TRAIN_VAL_CURVES_ACCEPTED | [Results](correction_prefix_wd_simple_adam_seed43_20261206/result/RESULTS.md) |
| fixed_exponential_block_batch_seed43_20261207 | Fixed exponential, mixed trajectory blocks256 /512 | Qwen Logic,Fact,Science | 6/6 independently accepted domain/arm cells | [Results](fixed_exponential_block_batch_seed43_20261207/result/RESULTS.md) |
| previous_state_trajectory_batch_seed43_20261207 | Previous-state conditioned, complete-trajectory batches | Qwen Math, Science, Logic, Multi-hop, Fact | 5/5 independently accepted | [Results](previous_state_trajectory_batch_seed43_20261207/result/RESULTS.md) |
| fixed_exponential_trajectory_train_eval_seed43_20261207 | Frozen fixed exponential trajectory-batch TRAIN/VAL/TEST | Qwen Math, Science, Logic, Multi-hop, Fact | 5/5 TRAIN accepted; original VAL/TEST preserved | [Results](fixed_exponential_trajectory_train_eval_seed43_20261207/README.md) |
| reprobe_step_fixed_prefix_trajectory_seed43_20261207 | ReProbe Step with fixed-exponential Prefix, complete-trajectory batches | Qwen Logic,Fact,Science | 2/3 independently accepted domain cells | [Results](reprobe_step_fixed_prefix_trajectory_seed43_20261207/result/RESULTS.md) |
| baseline_split_comparison_seed43_20261207 | Original Streaming / SAPLMA frozen split comparison | Qwen Math, Science, Logic, Multi-hop, Fact | TRAIN partially accepted; original VAL/TEST retained | [Results](baseline_split_comparison_seed43_20261207/README.md) |
| error_state_filter_trajectory_seed43_20261208 | Error-state filter with correction and re-entry | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_trajectory_seed43_20261208/result/RESULTS.md) |
| error_state_filter_stopgrad_trajectory_seed43_20261208 | Error-state filter with separate Step and Prefix gradients | Qwen five domains | 5/5 independently accepted | [Results](error_state_filter_stopgrad_trajectory_seed43_20261208/result/RESULTS.md) |
| error_state_filter_conditional_ce_trajectory_seed43_20261208 | Stop-gradient error-state filter with conditional CE | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_conditional_ce_trajectory_seed43_20261208/result/RESULTS.md) |
| error_state_filter_event_supervision_seed43_20261208 | Stop-gradient filter with direct correction and re-entry supervision | Qwen five domains | 5/5 independently accepted | [Results](error_state_filter_event_supervision_seed43_20261208/result/RESULTS.md) |
| error_state_filter_simple_events_seed43_20261208 | Current-step event heads with marginal supervision | Qwen five domains | 5/5 independently accepted | [Results](error_state_filter_simple_events_seed43_20261208/result/RESULTS.md) |
| qwen_error_state_filter_gain_seed43_20261209 | Retained-step error filter with VAL-selected readouts | Qwen Math, Science, Logic, Multi-hop, Fact | 2/5 independently accepted | [Results](qwen_error_state_filter_gain_seed43_20261209/result/RESULTS.md) |
| error_state_filter_learnable_aggr_seed43_20261209 | Learnable within-step token pool with three current-step event heads | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_learnable_aggr_seed43_20261209/result/RESULTS.md) |
| error_state_filter_three_learnable_pools_seed43_20261209 | Separate within-step token pools for new error, correction and re-entry | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_three_learnable_pools_seed43_20261209/result/RESULTS.md) |
| error_state_filter_current_step_wd1e2_seed43_20261209 | Current-step filter with Adam weight decay 1e-2 | Qwen five domains | 5/5 independently accepted | [Results](error_state_filter_current_step_wd1e2_seed43_20261209/result/RESULTS.md) |
| error_state_filter_prefix_events_wd1e2_seed43_20261215 | E1, prefix inputs for correction and re-entry, WD 0.01 | Qwen Math, Science, Logic, Multi-hop, Fact | 5/5 independently accepted | [Results](error_state_filter_prefix_events_wd1e2_seed43_20261215/result/RESULTS.md), [Math / Multi-hop](error_state_filter_prefix_events_wd1e2_seed43_20261215/extensions/cetus_math_multihop_20261215/README.md) |
| error_state_filter_current_step_wd1e3_seed43_20261209 | Current-step filter with Adam weight decay 1e-3 | Qwen five domains | 5/5 independently accepted | [Results](error_state_filter_current_step_wd1e3_seed43_20261209/result/RESULTS.md) |
| error_state_filter_cur_state_ce_seed43_20261209 | Step BCE and full C/U/R state CE | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_cur_state_ce_seed43_20261209/result/RESULTS.md) |
| error_state_filter_adjacent_step_heads_20261209 | Adjacent retained-step concatenation for correction and re-entry | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_adjacent_step_heads_20261209/result/RESULTS.md) |
| error_state_filter_adjacent_step_rsp_mlp_20261209 | RSP MLP on adjacent retained-step concatenation for correction and re-entry | Qwen Logic, Fact, Science | 1/3 independently accepted | [Results](error_state_filter_adjacent_step_rsp_mlp_20261209/result/RESULTS.md) |
| error_state_filter_adjacent_last_tokens_20261209 | Adjacent retained-step concatenation for correction and re-entry | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_adjacent_last_tokens_20261209/result/RESULTS.md) |
| error_state_filter_headwise_scalar_mix_20261210 | Independent Step, correction and re-entry scalar mixtures of all 64 layers | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_headwise_scalar_mix_20261210/result/RESULTS.md) |
| error_state_filter_multiple_candidates_20261210 | Multi-candidate error-state filter with source propensities and optional cosine matching | Qwen Logic, Fact, Science | 6/6 independently accepted | [Results](error_state_filter_multiple_candidates_20261210/result/RESULTS.md) |
| error_state_filter_content_memory128_wd1e2_seed43_20261210 | Low-rank error-content memory with Adam weight decay 1e-2 | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_content_memory128_wd1e2_seed43_20261210/result/RESULTS.md) |
| error_state_filter_delta_addressed_memory_sigmoid_seed43_20261210 | Sigmoid-gated delta memory with Adam weight decay 1e-2 | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_delta_addressed_memory_sigmoid_seed43_20261210/result/RESULTS.md) |
| error_state_filter_current_step_apost_rank_seed43_20261210 | Final Prefix A_post pair ranking on the current-step filter | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_current_step_apost_rank_seed43_20261210/result/RESULTS.md) |
| error_state_filter_delta_age_content_seed43_20261210 | Delta v2 error age and content ablations | Qwen Logic, Fact, Science | 2/9 independently verified | [Results](error_state_filter_delta_age_content_seed43_20261210/result/RESULTS.md) |
| error_state_filter_fcmp_wd1e2_seed43_20261211 | Trajectory-mean memory with Adam weight decay 1e-2 | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_fcmp_wd1e2_seed43_20261211/result/RESULTS.md) |
| error_state_filter_gated_delta_wd1e2_seed43_20261212 | Gated delta with Adam weight decay 1e-2 | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_gated_delta_wd1e2_seed43_20261212/result/RESULTS.md) |
| error_state_filter_gated_delta_aux_wd1e2_seed43_20261212 | Gated delta with transition supervision (Adam weight decay 1e-2) | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_gated_delta_aux_wd1e2_seed43_20261212/result/RESULTS.md) |
| error_state_filter_recent_evidence_seed43_20261212 | Recent evidence with VAL-selected half-life | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_recent_evidence_seed43_20261212/result/RESULTS.md) |
| error_state_filter_selective_recovery_seed43_20261212 | Selective recovery | Qwen Logic, Fact, Science | VAL screen only, no TEST | [Results](error_state_filter_selective_recovery_seed43_20261212/result/RESULTS.md) |
| error_state_filter_delta_associative_seed43_20261212 | Associative Delta memory with Adam weight decay 1e-2 | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_delta_associative_seed43_20261212/result/RESULTS.md) |
| error_state_filter_delta_joint64_seed43_20261212 | Joint associative Delta memory with Adam weight decay 1e-2 | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_delta_joint64_seed43_20261212/result/RESULTS.md) |
| error_state_filter_delta_factor_val_seed43_20261212 | Delta factorization | Qwen Logic, Fact, Science | VAL screen only, no TEST | [Results](error_state_filter_delta_factor_val_seed43_20261212/result/RESULTS.md) |
| error_state_filter_delta_transfer_seed43_20261212 | Independent Delta filters | Qwen Logic, Fact, Science | VAL screen only, no TEST | [Results](error_state_filter_delta_transfer_seed43_20261212/result/RESULTS.md) |
| error_state_filter_causal_evidence_seed43_20261212 | Causal evidence | Qwen five domains | VAL screen only, no TEST | [Results](error_state_filter_causal_evidence_seed43_20261212/result/RESULTS.md) |
| error_state_filter_layer_frontier_seed43_20261212 | Layer frontier | Qwen five domains | VAL screen only, no TEST | [Results](error_state_filter_layer_frontier_seed43_20261212/result/RESULTS.md) |
| error_state_filter_local_contrast_seed43_20261212 | Within-trajectory contrasts | Qwen Logic, Fact and Science | VAL screen only, no TEST | [Results](error_state_filter_local_contrast_seed43_20261212/result/RESULTS.md) |
| error_state_filter_token_delta_seed43_20261212 | Token Delta memory | Qwen Logic, Fact and Science | VAL screen only, no TEST | [Results](error_state_filter_token_delta_seed43_20261212/result/RESULTS.md) |
| error_state_filter_retro_revision_seed43_20261212 | E1-E4 retrospective revision | Qwen Logic, Fact and Science | VAL screen only, no TEST | [Results](error_state_filter_retro_revision_seed43_20261212/result/RESULTS.md) |
| error_state_filter_episode_tracking_seed43_20261212 | A-D error episode tracking | Qwen five-domain | VAL screen only, no TEST | [Results](error_state_filter_episode_tracking_seed43_20261212/result/RESULTS.md) |
| error_state_filter_episode_filter_seed43_20261212 | multi-onset episode filter | Qwen Logic, Fact and Science | VAL screen only, no TEST | [Results](error_state_filter_episode_filter_seed43_20261212/result/RESULTS.md) |
| error_state_filter_episode_search_seed43_20261212 | 64-layer episode filter search | Qwen Logic, Fact and Science | VAL screen only, no TEST | [Results](error_state_filter_episode_search_seed43_20261212/result/RESULTS.md) |
| error_state_filter_landmark_memory_seed43_20261212 | landmark memory | Qwen Logic, Fact and Science | VAL screen only, no TEST | [Results](error_state_filter_landmark_memory_seed43_20261212/result/RESULTS.md) |
| error_state_filter_event_depth_seed43_20261212 | separate event depths | Qwen Logic, Fact and Science | VAL screen only, no TEST | [Results](error_state_filter_event_depth_seed43_20261212/result/RESULTS.md) |
| error_state_filter_crossfit_events_seed43_20261212 | cross-fitted event inputs | Qwen Logic, Fact and Science | VAL screen only, no TEST | [Results](error_state_filter_crossfit_events_seed43_20261212/result/RESULTS.md) |
| error_state_filter_observation_update_seed43_20261212 | state observation update | Qwen Logic, Fact and Science | VAL screen only, no TEST | [Results](error_state_filter_observation_update_seed43_20261212/result/RESULTS.md) |
| error_state_filter_token_profile_seed43_20261212 | single-depth token profiles with mismatched projection origins | Qwen Logic, Fact and Science | VAL screen only, no TEST | [Results](error_state_filter_token_profile_seed43_20261212/result/RESULTS.md) |
| error_state_filter_aligned_token_profile_seed43_20261212 | aligned token score profiles | Qwen Science | VAL screen only, no TEST | [Results](error_state_filter_aligned_token_profile_seed43_20261212/result/RESULTS.md) |
| error_state_filter_profile_step_deep_events_seed43_20261212 | profile Step and L32 events | Qwen Science | VAL screen only, no TEST | [Results](error_state_filter_profile_step_deep_events_seed43_20261212/result/RESULTS.md) |
| error_state_filter_profile_temporal_residual_seed43_20261212 | temporal profile residuals | Qwen Science | VAL screen only, no TEST | [Results](error_state_filter_profile_temporal_residual_seed43_20261212/result/RESULTS.md) |
| error_state_filter_within_trajectory_state_seed43_20261212 | Within-trajectory state | Qwen five domains | VAL screen only, no TEST | [Results](error_state_filter_within_trajectory_state_seed43_20261212/result/RESULTS.md) |
| error_state_filter_within_clean_ranking_seed43_20261212 | within-trajectory ranking | Qwen Science | VAL screen only, no TEST | [Results](error_state_filter_within_clean_ranking_seed43_20261212/result/RESULTS.md) |
| error_state_filter_transition_velocity_seed43_20261212 | adjacent transition supervision | Qwen Science | VAL screen only, no TEST | [Results](error_state_filter_transition_velocity_seed43_20261212/result/RESULTS.md) |
| error_state_filter_anchored_profile_memory_seed43_20261212 | anchored profile memory | Qwen Science | VAL screen only, no TEST | [Results](error_state_filter_anchored_profile_memory_seed43_20261212/result/RESULTS.md) |
| error_state_filter_anchored_profile_logic_fact_seed43_20261212 | anchored profile memory | Qwen Logic and Fact | VAL screen only, no TEST | [Results](error_state_filter_anchored_profile_logic_fact_seed43_20261212/result/RESULTS.md) |
| error_state_filter_heldout_anchor_residual_seed43_20261212 | cross-fitted score residuals | Qwen Logic and Fact | VAL screen only, no TEST | [Results](error_state_filter_heldout_anchor_residual_seed43_20261212/result/RESULTS.md) |
| error_state_filter_heldout_anchor_science_seed43_20261212 | cross-fitted score residuals | Qwen Science | VAL screen only, no TEST | [Results](error_state_filter_heldout_anchor_science_seed43_20261212/result/RESULTS.md) |
| error_state_filter_nonlinear_token_residual_seed43_20261212 | nonlinear token residuals | Qwen Logic and Fact | VAL screen only, no TEST | [Results](error_state_filter_nonlinear_token_residual_seed43_20261212/result/RESULTS.md) |
| error_state_filter_transition_identifiability_seed43_20261212 | Transition identifiability | Qwen five domains | VAL screen only, no TEST | [Results](error_state_filter_transition_identifiability_seed43_20261212/result/RESULTS.md) |
| error_state_filter_equilibrium_preserving_filter_seed43_20261212 | Equilibrium-preserving filter | Qwen five domains | VAL screen only, no TEST | [Results](error_state_filter_equilibrium_preserving_filter_seed43_20261212/result/RESULTS.md) |
| error_state_filter_token_evidence_revision_seed43_20261212 | Token evidence revision | Qwen five domains | VAL screen only, no TEST | [Results](error_state_filter_token_evidence_revision_seed43_20261212/result/RESULTS.md) |
| error_state_filter_factorized_persistence_seed43_20261212 | Factorized persistence | Qwen five domains | VAL screen only, no TEST | [Results](error_state_filter_factorized_persistence_seed43_20261212/result/RESULTS.md) |
| error_state_filter_depth_consensus_seed43_20261213 | Depth agreement | Qwen five domains | VAL screen only, no TEST | [Results](error_state_filter_depth_consensus_seed43_20261213/result/RESULTS.md) |
| error_state_filter_position_prior_seed43_20261213 | Position prior | Qwen five domains | VAL screen only, no TEST | [Results](error_state_filter_position_prior_seed43_20261213/result/RESULTS.md) |
| error_state_filter_within_step_dynamics_seed43_20261213 | Within-step dynamics | Qwen five domains | VAL screen only, no TEST | [Results](error_state_filter_within_step_dynamics_seed43_20261213/result/RESULTS.md) |
| error_state_filter_recursive_innovation_train_seed43_20261213 | Recursive innovation | Qwen Logic Fact Science | TRAIN audit only, no VAL or TEST | [Results](error_state_filter_recursive_innovation_train_seed43_20261213/result/RESULTS.md) |
| error_state_filter_recursive_split_heads_train_seed43_20261213 | Recursive split heads | Qwen Logic Fact Science | TRAIN audit only, no VAL or TEST | [Results](error_state_filter_recursive_split_heads_train_seed43_20261213/result/RESULTS.md) |
| error_state_filter_recursive_influence_seed43_20261213 | Trajectory influence | Qwen Logic Fact Science | TRAIN audit only | [Results](error_state_filter_recursive_influence_seed43_20261213/result/RESULTS.md) |
| error_state_filter_temporal_kernel_train_seed43_20261213 | Temporal kernel and weighting | Qwen Logic Fact Science | TRAIN audit only, no VAL or TEST | [Results](error_state_filter_temporal_kernel_train_seed43_20261213/result/RESULTS.md) |
| error_state_filter_prefix_pair_sources_seed43_20261213 | Prefix pair sources | Qwen Logic Fact Science | TRAIN audit only | [Results](error_state_filter_prefix_pair_sources_seed43_20261213/result/RESULTS.md) |
| error_state_filter_cross_pair_refit_train_seed43_20261213 | Cross-trajectory refit | Qwen Logic Fact Science | TRAIN audit only, no VAL or TEST | [Results](error_state_filter_cross_pair_refit_train_seed43_20261213/result/RESULTS.md) |
| error_state_filter_learnable_aggr_wd1e2_seed43_20261213 | Learnable within-step token pool (WD 0.01) with three current-step event heads | Qwen Logic, Fact, Science | 3/3 independently accepted | [Results](error_state_filter_learnable_aggr_wd1e2_seed43_20261213/result/RESULTS.md) |

## Step TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 79.75 | 86.18 | 89.22 | 92.27 | 88.55 |
| Best baseline | 81.09 | 87.01 | 90.28 | 92.87 | 88.55 |
| Simple Streaming (fixed exponential) | 79.53 | 85.35 | 90.44 | 93.52 | 90.19 |
| Simple Streaming (previous-state conditioned) | 79.85 | 85.35 | 91.19 | 93.52 | 90.36 |
| Simple Streaming (relation readout r64 k4) |  |  | 91.55 |  | 90.08 |
| Simple Streaming (c + relation readout r16 k4) |  |  | 89.54 |  | 90.19 |
| Simple Streaming (learnable Step aggregation) |  |  | 90.44 |  | 89.09 |
| Simple Streaming (learnable Prefix over Steps) |  |  | 91.31 |  | 89.86 |
| Simple Streaming (learnable exponential) |  |  | 90.75 |  | 90.19 |
| NoRecovery |  |  | 86.46 |  | 84.28 |
| Recovery1 |  |  | 84.57 |  | 84.36 |
| Simple Streaming (HaMI Step + fixed Prefix) |  |  | 90.63 |  | 89.63 |
| Simple Streaming (shared adapter, fixed queries) |  |  | 90.68 |  | 89.32 |
| Simple Streaming (shared adapter, dual queries) |  |  | 89.25 |  | 88.97 |
| Simple Streaming (Prefix adapter only) |  |  | 90.98 |  | 90.07 |
| Simple Streaming (Prefix adapter residual) |  |  | 91.22 |  | 90.19 |
| Simple Streaming (previous-state conditioned + token-mean Prefix) |  |  | 90.64 |  | 90.36 |
| Simple Streaming (previous-state conditioned + Step-mean Prefix) |  |  | 91.17 |  | 90.36 |
| Simple Streaming (history-conditioned current-Step query) |  |  | 91.17 |  | 90.19 |
| Simple Streaming (causal token encoder64L1) |  | 86.62 | 88.08 |  | 85.73 |
| Fixed exponential (trajectory batch) | 80.57 | 85.84 | 91.18 | 93.77 | 90.11 |
| Fixed exponential (mixed blocks256) |  | 84.97 | 91.28 |  | **90.53** |
| Fixed exponential (mixed blocks512) |  | 85.69 | 91.00 |  | 90.20 |
| Simple Streaming (previous-state conditioned; trajectory batch) | 80.57 | 87.29 | 91.30 | 93.53 | 89.93 |
| Simple Streaming (ReProbe Step + fixed Prefix; trajectory batch) |  |  | 90.72 |  | 89.24 |
| Error-state filter (trajectory batch) |  | 83.04 | 86.94 |  | 88.67 |
| Error-state filter (stop-gradient; trajectory batch) | 80.51 | 87.16 | 90.81 | 93.80 | 90.11 |
| Error-state filter (conditional CE; trajectory batch) |  | 87.30 | 90.32 |  | 90.11 |
| Error-state filter (stop-gradient; trajectory batch) + correction and re-entry supervision | 80.51 | 86.01 | 91.23 | 93.64 | 90.11 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | 80.32 | 87.29 | 90.32 | 93.80 | 90.11 |
| Error-state filter (VAL-selected pooled and token readouts) | **81.11** |  |  | **94.05** |  |
| Error-state filter (learnable step aggregation; current-step heads; stop-gradient; trajectory batch) |  | 87.14 | 92.12 |  | 87.76 |
| Error-state filter (three learnable token pools; current-step heads; stop-gradient; trajectory batch) |  | 86.53 | 90.45 |  | 87.65 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 81.05 | 87.38 | 91.40 | 93.55 | 90.13 |
| Error-state filter (E1, prefix inputs for correction and re-entry; stop-gradient; trajectory batch; weight decay 1e-2) | 79.93 | 87.38 | 91.60 | 93.81 | 90.13 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-3) | 80.43 | 87.16 | 89.86 | 93.80 | 90.11 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; C/U/R state CE) |  | 87.29 | 91.23 |  | 90.11 |
| Error-state filter (adjacent retained-step concat; stop-gradient; trajectory batch) |  | 85.84 | 91.43 |  | 89.93 |
| Error-state filter (adjacent retained-step concat, RSP MLP; stop-gradient; trajectory batch) |  |  |  |  | 89.35 |
| Error-state filter (adjacent retained-step last-token concat; stop-gradient; trajectory batch) |  | 84.33 | 91.00 |  | 89.45 |
| Error-state filter (head-specific 64-layer scalar mix; stop-gradient; trajectory batch) |  | 87.24 | **92.26** |  | 89.41 |
| Error-state filter (multiple candidates; source + cosine; trajectory batch) |  | 86.81 | 90.31 |  | 90.11 |
| Error-state filter (multiple candidates; source only; trajectory batch) |  | 86.81 | 90.31 |  | 90.11 |
| Error-state filter (low-rank error-content memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 86.31 | 91.48 |  | 89.52 |
| Error-state filter (delta error memory, sigmoid gates; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.38 | 91.40 |  | 90.12 |
| Error-state filter (current-step heads; Prefix A_post pair ranking; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.16 | 91.15 |  | 89.47 |
| Error-state filter (Delta v2, age, teacher-forced memory, WD 1e-2) | | | | | |
| Error-state filter (Delta v2, content, teacher-forced memory, WD 1e-2) | | | | | |
| Error-state filter (Delta v2, age + content, teacher-forced memory, WD 1e-2) | | | 91.84 | | 89.87 |
| Error-state filter (trajectory-mean memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 85.63 | 91.74 |  | 89.42 |
| Error-state filter (gated delta; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.19 | 91.61 |  | 90.23 |
| Error-state filter (gated delta with transition supervision; stop-gradient; trajectory batch; weight decay 1e-2) |  | 85.70 | 91.60 |  | 90.13 |
| Error-state filter (recent evidence; VAL-selected half-life; WD 1e-2) |  | 87.38 | 91.40 |  | 90.13 |
| Error-state filter (associative Delta memory, frozen current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 87.34 | 91.41 |  | 90.14 |
| Error-state filter (joint associative Delta memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | **87.39** | 91.32 |  | 90.10 |
| Error-state filter (learnable step aggregation; current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 86.04 | 91.98 |  | 88.69 |

## Prefix TEST AUROC (%)

| Configuration | Math | Science | Logic | Multi-hop | Fact |
|---|---:|---:|---:|---:|---:|
| Streaming | 67.72 | 75.66 | 83.96 | 91.64 | 88.89 |
| Best baseline | 67.72 | 75.66 | 83.96 | 91.64 | 89.05 |
| Simple Streaming (fixed exponential) | 61.34 | 76.35 | 84.04 | 90.78 | 89.00 |
| Simple Streaming (previous-state conditioned) | 61.61 | 75.82 | 84.88 | 90.49 | 89.77 |
| Simple Streaming (relation readout r64 k4) |  |  | 81.98 |  | 89.66 |
| Simple Streaming (c + relation readout r16 k4) |  |  | 80.89 |  | 88.77 |
| Simple Streaming (learnable Step aggregation) |  |  | 83.52 |  | 89.59 |
| Simple Streaming (learnable Prefix over Steps) |  |  | 83.49 |  | 88.42 |
| Simple Streaming (learnable exponential) |  |  | 84.90 |  | 88.97 |
| NoRecovery |  |  | 80.90 |  | 87.08 |
| Recovery1 |  |  | 79.92 |  | 87.80 |
| Simple Streaming (HaMI Step + fixed Prefix) |  |  | 84.15 |  | 89.14 |
| Simple Streaming (shared adapter, fixed queries) |  |  | 83.52 |  | 88.62 |
| Simple Streaming (shared adapter, dual queries) |  |  | 84.61 |  | 89.05 |
| Simple Streaming (Prefix adapter only) |  |  | 84.99 |  | 87.83 |
| Simple Streaming (Prefix adapter residual) |  |  | 81.82 |  | 88.26 |
| Simple Streaming (previous-state conditioned + token-mean Prefix) |  |  | 83.04 |  | 89.70 |
| Simple Streaming (previous-state conditioned + Step-mean Prefix) |  |  | 83.82 |  | 89.38 |
| Simple Streaming (history-conditioned current-Step query) |  |  | 85.00 |  | 90.06 |
| Simple Streaming (causal token encoder64L1) |  | 76.71 | 83.42 |  | 85.59 |
| Fixed exponential (trajectory batch) | 65.34 | 77.67 | 85.03 | 91.02 | 89.14 |
| Fixed exponential (mixed blocks256) |  | 75.62 | 84.80 |  | 89.01 |
| Fixed exponential (mixed blocks512) |  | 77.52 | 84.31 |  | 89.25 |
| Simple Streaming (previous-state conditioned; trajectory batch) | 66.59 | 76.67 | 84.08 | 90.81 | 89.95 |
| Simple Streaming (ReProbe Step + fixed Prefix; trajectory batch) |  |  | 85.03 |  | 88.17 |
| Error-state filter (trajectory batch) |  | 78.36 | 83.87 |  | 90.13 |
| Error-state filter (stop-gradient; trajectory batch) | 67.05 | 77.61 | 86.08 | 91.88 | 90.61 |
| Error-state filter (conditional CE; trajectory batch) |  | 77.58 | 85.96 |  | 90.48 |
| Error-state filter (stop-gradient; trajectory batch) + correction and re-entry supervision | 66.44 | 75.79 | 85.54 | **92.72** | 90.58 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch) | **68.38** | 77.04 | 85.95 | 91.87 | 90.59 |
| Error-state filter (VAL-selected pooled and token readouts) | 68.04 |  |  | 92.53 |  |
| Error-state filter (learnable step aggregation; current-step heads; stop-gradient; trajectory batch) |  | 77.64 | 86.67 |  | 88.71 |
| Error-state filter (three learnable token pools; current-step heads; stop-gradient; trajectory batch) |  | 78.15 | **87.10** |  | 89.91 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) | 68.10 | 77.53 | 86.19 | 92.55 | 90.59 |
| Error-state filter (E1, prefix inputs for correction and re-entry; stop-gradient; trajectory batch; weight decay 1e-2) | 65.42 | 78.60 | 86.63 | 92.17 | 90.53 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; weight decay 1e-3) | 68.07 | 77.60 | 85.65 | 91.89 | 90.58 |
| Error-state filter (current-step heads; stop-gradient; trajectory batch; C/U/R state CE) |  | 77.58 | 86.13 |  | 90.15 |
| Error-state filter (adjacent retained-step concat; stop-gradient; trajectory batch) |  | 77.90 | 85.78 |  | 90.32 |
| Error-state filter (adjacent retained-step concat, RSP MLP; stop-gradient; trajectory batch) |  |  |  |  | 89.79 |
| Error-state filter (adjacent retained-step last-token concat; stop-gradient; trajectory batch) |  | 77.02 | 85.70 |  | 90.30 |
| Error-state filter (head-specific 64-layer scalar mix; stop-gradient; trajectory batch) |  | 77.28 | 86.34 |  | 89.76 |
| Error-state filter (multiple candidates; source + cosine; trajectory batch) |  | 76.26 | 85.58 |  | 90.54 |
| Error-state filter (multiple candidates; source only; trajectory batch) |  | 76.14 | 85.58 |  | 90.54 |
| Error-state filter (low-rank error-content memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 65.72 | 77.86 |  | 81.10 |
| Error-state filter (delta error memory, sigmoid gates; stop-gradient; trajectory batch; weight decay 1e-2) |  | 77.49 | 86.19 |  | 90.58 |
| Error-state filter (current-step heads; Prefix A_post pair ranking; stop-gradient; trajectory batch; weight decay 1e-2) |  | 76.08 | 85.53 |  | 90.02 |
| Error-state filter (Delta v2, age, teacher-forced memory, WD 1e-2) | | | | | |
| Error-state filter (Delta v2, content, teacher-forced memory, WD 1e-2) | | | | | |
| Error-state filter (Delta v2, age + content, teacher-forced memory, WD 1e-2) | | | 86.36 | | 90.54 |
| Error-state filter (trajectory-mean memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | **80.15** | 85.94 |  | 89.62 |
| Error-state filter (gated delta; stop-gradient; trajectory batch; weight decay 1e-2) |  | 75.77 | 83.70 |  | 90.28 |
| Error-state filter (gated delta with transition supervision; stop-gradient; trajectory batch; weight decay 1e-2) |  | 75.67 | 86.74 |  | **90.73** |
| Error-state filter (recent evidence; VAL-selected half-life; WD 1e-2) |  | 77.28 | 86.11 |  | 90.20 |
| Error-state filter (associative Delta memory, frozen current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 78.29 | 86.21 |  | 90.62 |
| Error-state filter (joint associative Delta memory; stop-gradient; trajectory batch; weight decay 1e-2) |  | 77.71 | 86.32 |  | 90.55 |
| Error-state filter (learnable step aggregation; current-step heads; stop-gradient; trajectory batch; weight decay 1e-2) |  | 77.34 | 86.05 |  | 89.23 |

Structural controls are maintained in [structure/](../structure/README.md). Best baseline includes Streaming. Missing cells remain empty; no additional domains are authorized by this record.


## Representation diagnostics

[Correction/continuation linear probes](correction_linear_probe_seed43_20261201/result/RESULTS.md) — a separate correction task, not Step/Prefix detector AUROC.
