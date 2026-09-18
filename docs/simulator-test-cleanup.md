# Simulator test cleanup and release evidence

> Historical validation record: TS1 was subsequently removed. Current multi-echelon
> contract checks use the retail scenario, with rollout tests in
> `tests/regression/test_retail_rollout.py` and profiling/scaling tests in
> `tests/performance/test_retail_structure.py`. TS1-specific topology assertions
> and configuration fixtures were retired; the measurements below remain historical.


This records the Phase 5 test-only disposition against phase base
`5ad5cf4c61cfc82bff361889a3b2bd8bbc068ab7`. Production semantics are unchanged.
Test counts are not an acceptance target; parameterized independent failure cases
may increase collection while repeated setup is removed.

## Dispositions and retained distinctions

| Area | Completed disposition and intentionally distinct coverage |
| --- | --- |
| State / buffers / action / observation / vector contracts | Explicit shape/dtype/device/initial-value tables replace repeated calls. Mutable state is fresh. Masked reset, gradients, invalid inputs, supplier masking and feature ordering remain separate. Vector reward still compares actual output with charged costs. |
| Graph | One baseline/TS1 graph tensor table; endpoint tests reuse complete CSV copy/read/write helpers. Duplicate lane identity remains in the strict identity table. Exact headers, relations, calendar arithmetic, action order and shuffled full tensor equality remain separate. |
| Costs | One zero-input test asserts all five components; local reward self-equality removed. Hand arithmetic, fixed charges per SKU, detailed attribution and actual-versus-forecast costs remain separate. |
| KPI | Key and shape assertions share a state; unused cost argument removed from duplicate key test. End-to-end cost fixtures remain used. Warmup denominators, metric reset, physical reset independence, zero demand and exact fractional-tail oracles remain separate. |
| Samplers | Output contract batch tables; fixed/stochastic and baseline/TS1 configured depths share explicit expectations. Redundant int64/integer checks merged. Projection, authored support, overrides, draw schedule, stochastic variation and replay are distinct and retained. |
| Rollout | Functional cases moved to regression. Exact per-episode keys/shapes and trajectory schema/storage device share each rollout. Sampler-only shape checks removed. Value/conservation, requested/realized shipment, final partial batch and seed boundaries remain. |
| Scenario/catalog | Immutable packaged scenario table shared by compiler, catalog and identity regressions. Source digest, execution digest/tensor hashes, mutation sensitivity, fresh-process loading and installed-wheel loading remain distinct. |
| Property | Small fresh-state runner and policy snapshot shared; identical Hypothesis parameter domains use one loop for nonnegative inventory and finite costs. Explicit conservation/pipeline/rationing tests have different seeds, initial conditions or independent oracles and remain separate. Zero-demand, zero-stock and supplier sentinel tests remain. |
| Serialized bundles | Valid normalized bundle fixture, named independent parameter cases for every original corruption. Graph mapping, strict encoding, missing fields, observation/action agreement, transforms and log-std cases are separate. Evaluation allocation probe still rejects before actor/environment creation. Round trip and raw-index pre-materialization checks remain distinct. |
| Performance | Only profiling/scaling/stress remain in performance modules. Protected ranges and event attribution, real CUDA activity requirements, trajectory parameterization, UUID lock and workload thresholds are unchanged. Incidental partial KPI `aten::slice` assertion/CPU profiler subprocess removed; exact output and inaccessible-state test replaces it. |
| Fixtures | Three unreferenced legacy YAMLs deleted after repository search: `simulator_eval_quick.yaml`, `simulator_train_tiny.yaml`, `training_tiny_ppo.yaml`. Unused `repo_root`, `deterministic_seed` and nonexistent `EXPERIMENT_FIXTURE` removed. The revision already had exactly one `ts1_network_dir`; its used definition remains. Test lead-time depths stay distinct from packaged scenario depths. |
| Migration/source scans | Removed public names share a single table. Broad network-authoring text scan retired because public exports/import rejection, strict config validation, packaged loading and CLI boundaries are direct contracts; library correctness no longer scans agent source for that guard. The unit-explicit lost-sales source/protocol scan remains a library-owned vocabulary boundary with its agent reference-RunSpec glob removed; standalone import scan remains a CLI architecture boundary. |

## Before/after test ID map

IDs are relative to `inventory-lab/tests`; unchanged IDs retain their tests.
The table includes every removed, renamed or relocated test function. Bracketed
parameter cases inherit their replacement table (CPU/CUDA markers are preserved).
The serialized-bundle replacement expands one sequential test into named category
functions and independent parameter cases; its replacement namespace is listed
rather than enumerating runtime values as separate rows.

| Previous ID | Replacement ID / assertions | Retained guarantee |
| --- | --- | --- |
| `performance/test_rollout.py::TestBatchedSampling::test_batched_demand_shape` | `unit/test_demand.py::test_demand_tensor_contract; unit/test_lead_time.py::test_lead_time_tensor_contract` | Moved unchanged functional contract; device fixture/markers preserved; Batched demand/lead shapes owned by sampler units |
| `performance/test_rollout.py::TestBatchedSampling::test_batched_lt_shape` | `unit/test_demand.py::test_demand_tensor_contract; unit/test_lead_time.py::test_lead_time_tensor_contract` | Moved unchanged functional contract; device fixture/markers preserved; Batched demand/lead shapes owned by sampler units |
| `performance/test_rollout.py::TestKPIShapes::test_kpi_keys_present` | `regression/test_rollout.py::TestKPIShapes::test_kpi_contract` | Exact keys and shapes in one identical rollout |
| `performance/test_rollout.py::TestKPIShapes::test_kpi_shapes` | `regression/test_rollout.py::TestKPIShapes::test_kpi_contract` | Moved unchanged functional contract; device fixture/markers preserved; Exact per-episode keys and dimensions, absence of batch tail metrics, one identical rollout |
| `performance/test_rollout.py::TestKPIShapes::test_kpi_values_sensible` | `regression/test_rollout.py::TestKPIShapes::test_kpi_values_sensible` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestMetadata::test_episode_seeds_match` | `regression/test_rollout.py::TestMetadata::test_episode_seeds_match` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestMetadata::test_metadata_fields` | `regression/test_rollout.py::TestMetadata::test_metadata_fields` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestSeedValidation::test_different_seeds_different_results` | `regression/test_rollout.py::TestSeedValidation::test_different_seeds_different_results` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestSeedValidation::test_direct_partial_final_cycle_replays_with_fixed_allocated_batch` | `regression/test_rollout.py::TestSeedValidation::test_direct_partial_final_cycle_replays_with_fixed_allocated_batch` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestSeedValidation::test_excess_seeds_are_not_silently_discarded` | `regression/test_rollout.py::TestSeedValidation::test_excess_seeds_are_not_silently_discarded` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestSeedValidation::test_full_rollout_reproducibility` | `regression/test_rollout.py::TestSeedValidation::test_full_rollout_reproducibility` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestSeedValidation::test_insufficient_seeds_raises` | `regression/test_rollout.py::TestSeedValidation::test_insufficient_seeds_raises` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestSmoke::test_fewer_envs_than_episodes` | `regression/test_rollout.py::TestSmoke::test_fewer_envs_than_episodes` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestSmoke::test_fixed_horizon_executes_exact_transition_count` | `regression/test_rollout.py::TestSmoke::test_fixed_horizon_executes_exact_transition_count` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestSmoke::test_small_rollout_completes` | `regression/test_rollout.py::TestSmoke::test_small_rollout_completes` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestTrajectory::test_requested_action_exceeds_constrained_realized_inbound_shipment` | `regression/test_rollout.py::TestTrajectory::test_requested_action_exceeds_constrained_realized_inbound_shipment` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestTrajectory::test_trajectory_costs_nk_sums_match_global` | `regression/test_rollout.py::TestTrajectory::test_trajectory_costs_nk_sums_match_global` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestTrajectory::test_trajectory_inventory_lost_sales_consistency` | `regression/test_rollout.py::TestTrajectory::test_trajectory_inventory_lost_sales_consistency` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestTrajectory::test_trajectory_lead_times_valid` | `regression/test_rollout.py::TestTrajectory::test_trajectory_lead_times_valid` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestTrajectory::test_trajectory_off_returns_none` | `regression/test_rollout.py::TestTrajectory::test_trajectory_off_returns_none` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestTrajectory::test_trajectory_on_cpu` | `regression/test_rollout.py::TestTrajectory::test_trajectory_on_shapes` | Moved unchanged functional contract; device fixture/markers preserved; All trajectory schema/shapes plus CPU storage checked after same rollout |
| `performance/test_rollout.py::TestTrajectory::test_trajectory_on_shapes` | `regression/test_rollout.py::TestTrajectory::test_trajectory_on_shapes` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestTrajectory::test_trajectory_realized_inbound_shipments_nonnegative` | `regression/test_rollout.py::TestTrajectory::test_trajectory_realized_inbound_shipments_nonnegative` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::TestTrajectory::test_trajectory_with_auto_reset` | `regression/test_rollout.py::TestTrajectory::test_trajectory_with_auto_reset` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_rollout.py::test_partial_kpi_profile_reads_no_physical_or_policy_state` | `unit/test_kpi.py::test_partial_kpis_read_only_accumulators` | Inaccessible physical/policy state plus exact selected prefix costs and daily cost; incidental profiler operation retired |
| `performance/test_rollout.py::test_profile_range_attributes_linked_d2h_device_event` | `unit/test_profiler_helpers.py::test_profile_range_attributes_linked_d2h_device_event` | Same synthetic device correlation and nonzero detection |
| `performance/test_ts1_structure.py::TestConfigLoading::test_cost_holding_shape` | `regression/test_ts1_structure.py::TestConfigLoading::test_cost_holding_shape` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestConfigLoading::test_dc_holding_cost_nonzero` | `regression/test_ts1_structure.py::TestConfigLoading::test_dc_holding_cost_nonzero` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestEdgeTopology::test_inbound_edges` | `regression/test_ts1_structure.py::TestEdgeTopology::test_inbound_edges` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestEdgeTopology::test_primary_dc_to_retailer_edges` | `regression/test_ts1_structure.py::TestEdgeTopology::test_primary_dc_to_retailer_edges` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestEdgeTopology::test_secondary_dc_to_retailer_edges` | `regression/test_ts1_structure.py::TestEdgeTopology::test_secondary_dc_to_retailer_edges` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestEdgeTopology::test_secondary_edges_have_higher_priority_rank` | `regression/test_ts1_structure.py::TestEdgeTopology::test_secondary_edges_have_higher_priority_rank` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestEdgeTopology::test_total_edge_count` | `regression/test_ts1_structure.py::TestEdgeTopology::test_total_edge_count` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestEdgeTopology::test_warehouse_to_dc_edges` | `regression/test_ts1_structure.py::TestEdgeTopology::test_warehouse_to_dc_edges` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestGraphDimensions::test_num_actions` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Moved unchanged functional contract; device fixture/markers preserved; TS1 dimension checks consolidated with baseline table |
| `performance/test_ts1_structure.py::TestGraphDimensions::test_num_edges` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Moved unchanged functional contract; device fixture/markers preserved; TS1 dimension checks consolidated with baseline table |
| `performance/test_ts1_structure.py::TestGraphDimensions::test_num_nodes` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Moved unchanged functional contract; device fixture/markers preserved; TS1 dimension checks consolidated with baseline table |
| `performance/test_ts1_structure.py::TestGraphDimensions::test_num_retailers` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Moved unchanged functional contract; device fixture/markers preserved; TS1 dimension checks consolidated with baseline table |
| `performance/test_ts1_structure.py::TestGraphDimensions::test_num_skus` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Moved unchanged functional contract; device fixture/markers preserved; TS1 dimension checks consolidated with baseline table |
| `performance/test_ts1_structure.py::TestNodeTypes::test_dc_nodes_excluded_from_retailer_mask` | `regression/test_ts1_structure.py::TestNodeTypes::test_dc_nodes_excluded_from_retailer_mask` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestNodeTypes::test_dc_nodes_excluded_from_supplier_mask` | `regression/test_ts1_structure.py::TestNodeTypes::test_dc_nodes_excluded_from_supplier_mask` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestNodeTypes::test_dc_nodes_have_correct_type` | `regression/test_ts1_structure.py::TestNodeTypes::test_dc_nodes_have_correct_type` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestNodeTypes::test_retailer_mask_count` | `regression/test_ts1_structure.py::TestNodeTypes::test_retailer_mask_count` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestNodeTypes::test_retailer_node_types` | `regression/test_ts1_structure.py::TestNodeTypes::test_retailer_node_types` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestNodeTypes::test_supplier_mask_count` | `regression/test_ts1_structure.py::TestNodeTypes::test_supplier_mask_count` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestNodeTypes::test_supplier_node_type` | `regression/test_ts1_structure.py::TestNodeTypes::test_supplier_node_type` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestNodeTypes::test_warehouse_node_types` | `regression/test_ts1_structure.py::TestNodeTypes::test_warehouse_node_types` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestRolloutSmoke::test_rollout_kpis_valid` | `regression/test_ts1_structure.py::TestRolloutSmoke::test_rollout_kpis_valid` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestRolloutSmoke::test_small_rollout_completes` | `regression/test_ts1_structure.py::TestRolloutSmoke::test_small_rollout_completes` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestRolloutSmoke::test_ts1_deterministic_replay` | `regression/test_ts1_structure.py::TestRolloutSmoke::test_ts1_deterministic_replay` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestRolloutSmoke::test_ts1_rollout_reproducible` | `regression/test_ts1_structure.py::TestRolloutSmoke::test_ts1_rollout_reproducible` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestSKUEligibility::test_core_skus_on_inbound_edges` | `regression/test_ts1_structure.py::TestSKUEligibility::test_core_skus_on_inbound_edges` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestSKUEligibility::test_edge_sku_mask_shape` | `regression/test_ts1_structure.py::TestSKUEligibility::test_edge_sku_mask_shape` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestSKUEligibility::test_every_action_lies_on_a_supplier_to_demand_path` | `regression/test_ts1_structure.py::TestSKUEligibility::test_every_action_lies_on_a_supplier_to_demand_path` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestSKUEligibility::test_regional_skus_follow_region_rules` | `regression/test_ts1_structure.py::TestSKUEligibility::test_regional_skus_follow_region_rules` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestSKUEligibility::test_total_eligible_pairs` | `regression/test_ts1_structure.py::TestSKUEligibility::test_total_eligible_pairs` | Moved unchanged functional contract; device fixture/markers preserved |
| `performance/test_ts1_structure.py::TestTS1GpuSmoke::test_gpu_rollout` | `regression/test_ts1_structure.py::TestTS1GpuSmoke::test_gpu_rollout` | Moved unchanged functional contract; device fixture/markers preserved |
| `property/test_property.py::TestCostFinitenessHypothesis::test_costs_finite` | `property/test_property.py::test_random_rollout_inventory_and_costs` | Identical Hypothesis input domains and explicit process/action seeds; single rollout checks inventory+finite costs |
| `property/test_property.py::TestInventoryNonnegativityHypothesis::test_inventory_nonneg` | `property/test_property.py::test_random_rollout_inventory_and_costs` | Identical Hypothesis input domains and explicit process/action seeds; single rollout checks inventory+finite costs |
| `unit/test_actions.py::TestShapeAndDtype::test_output_device` | `unit/test_actions.py::test_decoded_action_tensor_contract` | Shape dtype device all decoders; numerical gradients/validation kept distinct |
| `unit/test_actions.py::TestShapeAndDtype::test_output_dtype` | `unit/test_actions.py::test_decoded_action_tensor_contract` | Shape dtype device all decoders; numerical gradients/validation kept distinct |
| `unit/test_actions.py::TestShapeAndDtype::test_output_shape` | `unit/test_actions.py::test_decoded_action_tensor_contract` | Shape dtype device all decoders; numerical gradients/validation kept distinct |
| `unit/test_buffers.py::TestStepBuffersCreate::test_device_placement` | `unit/test_buffers.py::test_step_buffers_tensor_contract` | All six buffers across batches1/4/16; parity paths unchanged |
| `unit/test_buffers.py::TestStepBuffersCreate::test_dtypes` | `unit/test_buffers.py::test_step_buffers_tensor_contract` | All six buffers across batches1/4/16; parity paths unchanged |
| `unit/test_buffers.py::TestStepBuffersCreate::test_initial_values_zero` | `unit/test_buffers.py::test_step_buffers_tensor_contract` | All six buffers across batches1/4/16; parity paths unchanged |
| `unit/test_buffers.py::TestStepBuffersCreate::test_shapes` | `unit/test_buffers.py::test_step_buffers_tensor_contract` | All six buffers across batches1/4/16; parity paths unchanged |
| `unit/test_config.py::test_legacy_section_models_are_not_public` | `unit/test_config.py::test_removed_models_are_not_public` | Expanded removed-name table retains every previous public-export check |
| `unit/test_config.py::test_removed_network_models_are_not_public` | `unit/test_config.py::test_removed_models_are_not_public` | Removed names share one export-absence table |
| `unit/test_config.py::test_supported_sources_do_not_reference_removed_network_authoring_api` | `unit/test_config.py::test_removed_models_are_not_public; test_removed_network_module_cannot_be_imported; test_legacy_top_level_experiment_shape_is_strictly_rejected` | Retire broad documentation/agent-source text scan; public export/import and actual schema rejection remain |
| `unit/test_costs.py::TestFixedOrderingCost::test_zero_shipments_zero_fixed` | `unit/test_costs.py::test_zero_inputs_have_zero_cost_components; unit/test_vec_env.py::TestStep::test_reward_is_negative_cost` | All five zero cost components and actual adapter reward; nonzero arithmetic/detailed attribution distinct |
| `unit/test_costs.py::TestFullDecompositionAndReward::test_reward_equals_negative_total_cost` | `unit/test_costs.py::test_zero_inputs_have_zero_cost_components; unit/test_vec_env.py::TestStep::test_reward_is_negative_cost` | All five zero cost components and actual adapter reward; nonzero arithmetic/detailed attribution distinct |
| `unit/test_costs.py::TestHoldingCost::test_zero_inventory_zero_holding` | `unit/test_costs.py::test_zero_inputs_have_zero_cost_components; unit/test_vec_env.py::TestStep::test_reward_is_negative_cost` | All five zero cost components and actual adapter reward; nonzero arithmetic/detailed attribution distinct |
| `unit/test_costs.py::TestLostSalesPenalty::test_zero_lost_zero_penalty` | `unit/test_costs.py::test_zero_inputs_have_zero_cost_components; unit/test_vec_env.py::TestStep::test_reward_is_negative_cost` | All five zero cost components and actual adapter reward; nonzero arithmetic/detailed attribution distinct |
| `unit/test_costs.py::TestShippingCost::test_zero_shipments_zero_shipping` | `unit/test_costs.py::test_zero_inputs_have_zero_cost_components; unit/test_vec_env.py::TestStep::test_reward_is_negative_cost` | All five zero cost components and actual adapter reward; nonzero arithmetic/detailed attribution distinct |
| `unit/test_costs.py::TestVariableOrderingCost::test_zero_shipments_zero_variable` | `unit/test_costs.py::test_zero_inputs_have_zero_cost_components; unit/test_vec_env.py::TestStep::test_reward_is_negative_cost` | All five zero cost components and actual adapter reward; nonzero arithmetic/detailed attribution distinct |
| `unit/test_demand.py::TestDevice::test_mu_on_device` | `unit/test_demand.py::test_demand_tensor_contract` | Moments/sample shape, device and float32 for singleton/small/large batches |
| `unit/test_demand.py::TestDevice::test_sample_on_device` | `unit/test_demand.py::test_demand_tensor_contract` | Moments/sample shape, device and float32 for singleton/small/large batches |
| `unit/test_demand.py::TestDevice::test_sigma_on_device` | `unit/test_demand.py::test_demand_tensor_contract` | Moments/sample shape, device and float32 for singleton/small/large batches |
| `unit/test_demand.py::TestInvariants::test_dtype_float32` | `unit/test_demand.py::test_demand_tensor_contract` | Moments/sample shape, device and float32 for singleton/small/large batches |
| `unit/test_demand.py::TestShapes::test_mu_shape` | `unit/test_demand.py::test_demand_tensor_contract` | Moments/sample shape, device and float32 for singleton/small/large batches |
| `unit/test_demand.py::TestShapes::test_sample_batch_1` | `unit/test_demand.py::test_demand_tensor_contract` | Moments/sample shape, device and float32 for singleton/small/large batches |
| `unit/test_demand.py::TestShapes::test_sample_large_batch` | `unit/test_demand.py::test_demand_tensor_contract` | Moments/sample shape, device and float32 for singleton/small/large batches |
| `unit/test_demand.py::TestShapes::test_sample_shape` | `unit/test_demand.py::test_demand_tensor_contract` | Moments/sample shape, device and float32 for singleton/small/large batches |
| `unit/test_demand.py::TestShapes::test_sigma_shape` | `unit/test_demand.py::test_demand_tensor_contract` | Moments/sample shape, device and float32 for singleton/small/large batches |
| `unit/test_graph_compiler.py::TestBaselineDimensions::test_action_edge_shape` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Baseline/TS1 independent dimensions and tensor shapes |
| `unit/test_graph_compiler.py::TestBaselineDimensions::test_action_sku_shape` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Baseline/TS1 independent dimensions and tensor shapes |
| `unit/test_graph_compiler.py::TestBaselineDimensions::test_edge_costs_shape` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Baseline/TS1 independent dimensions and tensor shapes |
| `unit/test_graph_compiler.py::TestBaselineDimensions::test_edge_dst_shape` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Baseline/TS1 independent dimensions and tensor shapes |
| `unit/test_graph_compiler.py::TestBaselineDimensions::test_edge_ship_bounds_shape` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Baseline/TS1 independent dimensions and tensor shapes |
| `unit/test_graph_compiler.py::TestBaselineDimensions::test_edge_sku_mask_shape` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Baseline/TS1 independent dimensions and tensor shapes |
| `unit/test_graph_compiler.py::TestBaselineDimensions::test_edge_src_shape` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Baseline/TS1 independent dimensions and tensor shapes |
| `unit/test_graph_compiler.py::TestBaselineDimensions::test_node_types_shape` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Baseline/TS1 independent dimensions and tensor shapes |
| `unit/test_graph_compiler.py::TestBaselineDimensions::test_num_actions` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Baseline/TS1 independent dimensions and tensor shapes |
| `unit/test_graph_compiler.py::TestBaselineDimensions::test_num_edges` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Baseline/TS1 independent dimensions and tensor shapes |
| `unit/test_graph_compiler.py::TestBaselineDimensions::test_num_nodes` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Baseline/TS1 independent dimensions and tensor shapes |
| `unit/test_graph_compiler.py::TestBaselineDimensions::test_num_skus` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Baseline/TS1 independent dimensions and tensor shapes |
| `unit/test_graph_compiler.py::TestBaselineDimensions::test_retailer_mask_shape` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Baseline/TS1 independent dimensions and tensor shapes |
| `unit/test_graph_compiler.py::TestBaselineDimensions::test_supplier_mask_shape` | `unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Baseline/TS1 independent dimensions and tensor shapes |
| `unit/test_graph_compiler.py::TestErrorCases::test_duplicate_lane_id_raises` | `unit/test_graph_compiler.py::TestStrictCompiledGraphContract::test_duplicate_identities_fail[lane_id]` | Same duplicate lane identity rejection and diagnostic remains in strict table |
| `unit/test_graph_compiler.py::TestErrorCases::test_invalid_from_node_raises` | `unit/test_graph_compiler.py::TestErrorCases::test_invalid_endpoint_raises` | Existing CSV helpers and complete valid graph; single endpoint rejection |
| `unit/test_graph_compiler.py::TestErrorCases::test_invalid_to_node_raises` | `unit/test_graph_compiler.py::TestErrorCases::test_invalid_endpoint_raises` | Existing CSV helpers and complete valid graph; single endpoint rejection |
| `unit/test_kpi.py::TestAllKeysPresent::test_all_keys_with_cost_module` | `unit/test_kpi.py::TestAllKeysPresent::test_output_shapes` | Unused cost fixture removed from key check; keys and shapes checked together |
| `unit/test_kpi.py::TestAllKeysPresent::test_all_keys_without_cost_module` | `unit/test_kpi.py::TestAllKeysPresent::test_output_shapes` | Unused cost fixture removed from key check; keys and shapes checked together |
| `unit/test_kpi.py::TestInventoryTurns::test_inventory_turns_nonzero_without_cost_module` | `unit/test_kpi.py::TestInventoryTurns::test_inventory_turns_nonzero` | Same nonzero inventory-turns oracle; obsolete cost-module wording removed |
| `unit/test_lead_time.py::TestDevice::test_lead_times_on_device` | `unit/test_lead_time.py::test_lead_time_tensor_contract; test_edge_level_metadata_shapes` | Fixed unbatched/stochastic batched output, int64 and device; edge-day moments preserved |
| `unit/test_lead_time.py::TestDevice::test_mu_on_device` | `unit/test_lead_time.py::test_lead_time_tensor_contract; test_edge_level_metadata_shapes` | Fixed unbatched/stochastic batched output, int64 and device; edge-day moments preserved |
| `unit/test_lead_time.py::TestDevice::test_sample_on_device_fixed` | `unit/test_lead_time.py::test_lead_time_tensor_contract; test_edge_level_metadata_shapes` | Fixed unbatched/stochastic batched output, int64 and device; edge-day moments preserved |
| `unit/test_lead_time.py::TestDevice::test_sample_on_device_stochastic` | `unit/test_lead_time.py::test_lead_time_tensor_contract; test_edge_level_metadata_shapes` | Fixed unbatched/stochastic batched output, int64 and device; edge-day moments preserved |
| `unit/test_lead_time.py::TestDevice::test_sigma_on_device` | `unit/test_lead_time.py::test_lead_time_tensor_contract; test_edge_level_metadata_shapes` | Fixed unbatched/stochastic batched output, int64 and device; edge-day moments preserved |
| `unit/test_lead_time.py::TestFixedValues::test_int64_dtype` | `unit/test_lead_time.py::test_lead_time_tensor_contract` | int64 assertion implies integer-valued output, preserved for both modes |
| `unit/test_lead_time.py::TestInvariants::test_stochastic_int64_dtype` | `unit/test_lead_time.py::test_lead_time_tensor_contract` | int64 assertion implies integer-valued output, preserved for both modes |
| `unit/test_lead_time.py::TestInvariants::test_stochastic_integer_valued` | `unit/test_lead_time.py::test_lead_time_tensor_contract` | int64 assertion implies integer-valued output, preserved for both modes |
| `unit/test_lead_time.py::TestLMax::test_compute_lmax_helper` | `unit/test_lead_time.py::test_configured_pipeline_depth` | Independent expected fixed/stochastic fixture depths plus helper/module agreement; changed config/support cases distinct |
| `unit/test_lead_time.py::TestLMax::test_fixed_lmax` | `unit/test_lead_time.py::test_configured_pipeline_depth` | Independent expected fixed/stochastic fixture depths plus helper/module agreement; changed config/support cases distinct |
| `unit/test_lead_time.py::TestLMax::test_stochastic_lmax` | `unit/test_lead_time.py::test_configured_pipeline_depth` | Independent expected fixed/stochastic fixture depths plus helper/module agreement; changed config/support cases distinct |
| `unit/test_lead_time.py::TestLMaxTS1::test_compute_lmax_helper_ts1_fixed` | `unit/test_lead_time.py::test_configured_pipeline_depth` | Independent expected fixed/stochastic fixture depths plus helper/module agreement; changed config/support cases distinct |
| `unit/test_lead_time.py::TestLMaxTS1::test_compute_lmax_helper_ts1_stochastic` | `unit/test_lead_time.py::test_configured_pipeline_depth` | Independent expected fixed/stochastic fixture depths plus helper/module agreement; changed config/support cases distinct |
| `unit/test_lead_time.py::TestLMaxTS1::test_fixed_ts1_lmax` | `unit/test_lead_time.py::test_configured_pipeline_depth` | Independent expected fixed/stochastic fixture depths plus helper/module agreement; changed config/support cases distinct |
| `unit/test_lead_time.py::TestLMaxTS1::test_stochastic_ts1_lmax` | `unit/test_lead_time.py::test_configured_pipeline_depth` | Independent expected fixed/stochastic fixture depths plus helper/module agreement; changed config/support cases distinct |
| `unit/test_lead_time.py::TestShapes::test_edge_level_metadata_shapes` | `unit/test_lead_time.py::test_lead_time_tensor_contract; test_edge_level_metadata_shapes` | Fixed unbatched/stochastic batched output, int64 and device; edge-day moments preserved |
| `unit/test_lead_time.py::TestShapes::test_fixed_sample_shape` | `unit/test_lead_time.py::test_lead_time_tensor_contract; test_edge_level_metadata_shapes` | Fixed unbatched/stochastic batched output, int64 and device; edge-day moments preserved |
| `unit/test_lead_time.py::TestShapes::test_lead_times_ek_shape` | `unit/test_lead_time.py::test_lead_time_tensor_contract; test_edge_level_metadata_shapes` | Fixed unbatched/stochastic batched output, int64 and device; edge-day moments preserved |
| `unit/test_lead_time.py::TestShapes::test_mu_ek_shape` | `unit/test_lead_time.py::test_lead_time_tensor_contract; test_edge_level_metadata_shapes` | Fixed unbatched/stochastic batched output, int64 and device; edge-day moments preserved |
| `unit/test_lead_time.py::TestShapes::test_sigma_ek_shape` | `unit/test_lead_time.py::test_lead_time_tensor_contract; test_edge_level_metadata_shapes` | Fixed unbatched/stochastic batched output, int64 and device; edge-day moments preserved |
| `unit/test_lead_time.py::TestShapes::test_stochastic_sample_shape` | `unit/test_lead_time.py::test_lead_time_tensor_contract; test_edge_level_metadata_shapes` | Fixed unbatched/stochastic batched output, int64 and device; edge-day moments preserved |
| `unit/test_observations.py::TestFeatureContent::test_zero_state_gives_zero_obs` | `unit/test_observations.py::test_zero_observation_tensor_contract` | One zero-state build; feature ordering, masking, scaling, leakage distinct |
| `unit/test_observations.py::TestObsShape::test_device` | `unit/test_observations.py::test_zero_observation_tensor_contract` | One zero-state build; feature ordering, masking, scaling, leakage distinct |
| `unit/test_observations.py::TestObsShape::test_dtype` | `unit/test_observations.py::test_zero_observation_tensor_contract` | One zero-state build; feature ordering, masking, scaling, leakage distinct |
| `unit/test_observations.py::TestObsShape::test_shape` | `unit/test_observations.py::test_zero_observation_tensor_contract` | One zero-state build; feature ordering, masking, scaling, leakage distinct |
| `unit/test_selected_scenario_parity.py::test_baseline_identity_graph_and_key_semantics` | `unit/test_selected_scenario_parity.py::test_selected_scenario_identity_and_semantics; unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Source digest, graph identity, actual demand/depth/cost and supplier initialization; dimensions centrally asserted |
| `unit/test_selected_scenario_parity.py::test_ts1_identity_graph_and_key_semantics` | `unit/test_selected_scenario_parity.py::test_selected_scenario_identity_and_semantics; unit/test_graph_compiler.py::test_packaged_graph_tensor_contract` | Source digest, graph identity, actual demand/depth/cost and supplier initialization; dimensions centrally asserted |
| `unit/test_sim_state.py::TestDevicePlacement::test_all_tensors_on_device` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestDtypes::test_costs_float32` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestDtypes::test_cumulative_cost_float32` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestDtypes::test_done_bool` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestDtypes::test_inventory_after_arrivals_float32` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestDtypes::test_inventory_float32` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestDtypes::test_pipeline_float32` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestDtypes::test_time_step_int64` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestShapes::test_costs_shape` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestShapes::test_cumulative_cost_shape` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestShapes::test_cumulative_demand_shape` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestShapes::test_cumulative_lost_sales_shape` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestShapes::test_demand_shape` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestShapes::test_done_shape` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestShapes::test_inventory_after_arrivals_shape` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestShapes::test_inventory_shape` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestShapes::test_lost_sales_shape` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestShapes::test_measured_metric_shapes` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestShapes::test_pipeline_shape` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestShapes::test_policy_inputs_starts_absent` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestShapes::test_time_step_shape` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestZeroInit::test_costs_all_zero` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestZeroInit::test_cumulative_cost_all_zero` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestZeroInit::test_done_all_false` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestZeroInit::test_inventory_after_arrivals_all_zero` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestZeroInit::test_inventory_all_zero` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestZeroInit::test_pipeline_all_zero` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_sim_state.py::TestZeroInit::test_time_step_all_zero` | `unit/test_sim_state.py::test_zero_state_tensor_contract` | Explicit shape/dtype/device/zero table and absent policy snapshot; fresh state per case; reset tests distinct |
| `unit/test_torchrl_native_mlp_model.py::test_bundle_validation_rejects_incomplete_or_invalid_execution_contracts` | `unit/test_torchrl_native_mlp_model.py::test_invalid_bundle_field_rejected_before_allocation; test_bundle_*` | Every original invalid encoding, missing field, model/transform validation now independent named parameters; valid fixture validates before corruption; same allocation probe |
| `unit/test_vec_env.py::TestReset::test_reset_info_has_cost_components` | `unit/test_vec_env.py::TestReset::test_reset_contract` | Reset tensor contract/info and zero physical prefix; seed replay distinct |
| `unit/test_vec_env.py::TestReset::test_reset_obs_device` | `unit/test_vec_env.py::TestReset::test_reset_contract` | Reset tensor contract/info and zero physical prefix; seed replay distinct |
| `unit/test_vec_env.py::TestReset::test_reset_obs_dtype` | `unit/test_vec_env.py::TestReset::test_reset_contract` | Reset tensor contract/info and zero physical prefix; seed replay distinct |
| `unit/test_vec_env.py::TestReset::test_reset_obs_is_zero` | `unit/test_vec_env.py::TestReset::test_reset_contract` | Reset tensor contract/info and zero physical prefix; seed replay distinct |
| `unit/test_vec_env.py::TestReset::test_reset_obs_shape` | `unit/test_vec_env.py::TestReset::test_reset_contract` | Reset tensor contract/info and zero physical prefix; seed replay distinct |
| `unit/test_vec_env.py::TestSpaces::test_action_space_dtype` | `unit/test_vec_env.py::TestSpaces::test_space_contract` | Observation/action shape dtype, action nonnegative lower bound |
| `unit/test_vec_env.py::TestSpaces::test_action_space_lower_bound` | `unit/test_vec_env.py::TestSpaces::test_space_contract` | Observation/action shape dtype, action nonnegative lower bound |
| `unit/test_vec_env.py::TestSpaces::test_action_space_shape` | `unit/test_vec_env.py::TestSpaces::test_space_contract` | Observation/action shape dtype, action nonnegative lower bound |
| `unit/test_vec_env.py::TestSpaces::test_observation_space_dtype` | `unit/test_vec_env.py::TestSpaces::test_space_contract` | Observation/action shape dtype, action nonnegative lower bound |
| `unit/test_vec_env.py::TestSpaces::test_observation_space_shape` | `unit/test_vec_env.py::TestSpaces::test_space_contract` | Observation/action shape dtype, action nonnegative lower bound |
| `unit/test_vec_env.py::TestStep::test_step_info_has_cost_components` | `unit/test_vec_env.py::TestStep::test_step_output_contract` | Five return values, shapes/types/devices, false truncation, cost info; true simulator reward test stays distinct |
| `unit/test_vec_env.py::TestStep::test_step_obs_shape` | `unit/test_vec_env.py::TestStep::test_step_output_contract` | Five return values, shapes/types/devices, false truncation, cost info; true simulator reward test stays distinct |
| `unit/test_vec_env.py::TestStep::test_step_returns_five_tuple` | `unit/test_vec_env.py::TestStep::test_step_output_contract` | Five return values, shapes/types/devices, false truncation, cost info; true simulator reward test stays distinct |
| `unit/test_vec_env.py::TestStep::test_step_reward_device` | `unit/test_vec_env.py::TestStep::test_step_output_contract` | Five return values, shapes/types/devices, false truncation, cost info; true simulator reward test stays distinct |
| `unit/test_vec_env.py::TestStep::test_step_reward_shape` | `unit/test_vec_env.py::TestStep::test_step_output_contract` | Five return values, shapes/types/devices, false truncation, cost info; true simulator reward test stays distinct |
| `unit/test_vec_env.py::TestStep::test_step_terminated_shape` | `unit/test_vec_env.py::TestStep::test_step_output_contract` | Five return values, shapes/types/devices, false truncation, cost info; true simulator reward test stays distinct |
| `unit/test_vec_env.py::TestStep::test_step_truncated_always_false` | `unit/test_vec_env.py::TestStep::test_step_output_contract` | Five return values, shapes/types/devices, false truncation, cost info; true simulator reward test stays distinct |

## Remaining assertion gaps and validation scope

The Phase 4 report records branch coverage separately from arithmetic assertions.
No goal of 100% coverage is claimed. Defensive malformed runtime objects, unusual
filesystem failure modes, and expensive long-horizon/multi-device/live behavior
are not exhaustively asserted by the bounded release selection. Independent
rationing arithmetic, public consistency rejection before assembly, executable
float32 limits, projected demand dispersion, and reconstructible action/initial
state seeds now cover the reviewed meaningful gaps. Phase 5 adds no production
repair or reference simulator framework.

The agent treatment worker integration is excluded. Slow stress, multi-GPU and
live-service checks require separate resources. Optional dependency consumers
remain supported through minimal-wheel and TorchRL-endpoint checks; a CPU-only
run or all-skipped CUDA selection is insufficient.

## Release evidence

Phase 5 focused contract checks passed 293 cases, organization/property/serialized
checks passed 302, and the final vector/PPO subset passed 27. The final Phase 5
combined selections passed 1076 CPU and 362 CUDA cases with zero skips. The
following Phase 6 evidence validates that combined package source again with
coverage, fresh dependency environments, and actual CUDA execution.

### Tested identity and environment

The release commands ran on branch `codex/implement-simulator-review-repairs-20260911`
in `/home/nvidia/wjcoupe/retail-inventory-lab-simulator-repairs-20260911`, at Phase 6
base `d4c3fdf36c65ad1bc9f85df0af34ec21aa0a7e8b`. The package source tree was
`b12ca0e110e3e2aa587f93066a44994b5c61d802` and test tree was
`166c33859fa17e83b41be5541b5afef661059d0d`. Initial complete worktree fingerprint
was `7b926d3c56aa6f88880ff8214ad04750191caf3e5abaabf926a98eccf4c778dd`
(including coordinator plan bookkeeping). These commands preceded this evidence
append; Phase 6 changes documentation only. The coordinator records validation
of the final documentation snapshot and independent reviews in the run ledger.
This evidence does not itself mark final integration review complete.

`inventory_lab` imported from the assigned worktree's
`inventory-lab/src/__init__.py`, with Python 3.12.3, PyTorch 2.13.0+cu130,
CUDA runtime 13.0, TorchRL 0.12.0, TensorDict 0.12.2, pytest 9.0.3,
coverage 7.13.5 and Hypothesis 6.152.4. Actual CUDA hardware was NVIDIA GB300,
UUID `GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d`. Compute-process inspection found
no existing workload before the release gates or the additional timing capture.
GPU-capable commands and children held the shared UUID-specific `flock` for their
complete lifetime. No other worktree environment was used.

### Commands and outcomes

Run from the worktree root with:

```bash
export PLAN_RUN_DIR=/tmp/implement-plan-2bacfb9d6611409584731ae0cf12e295-yije77vs
export UV_PROJECT_ENVIRONMENT=$PLAN_RUN_DIR/venv
export CUDA_VISIBLE_DEVICES=GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d
```

Each command below ran under
`flock /tmp/inventory-lab-gpu-GPU-ebb3bc08-a901-fe9e-affc-26f932657f5d.lock`.
All eight exited zero. Logs and coverage remain outside the repository under
`PLAN_RUN_DIR`; `phase6-implementation-validation.json` records exact commands,
logs, tested fingerprint, exit codes and elapsed time.

```bash
uv run --directory inventory-lab --extra dev --extra torchrl python -c "import torch; assert torch.cuda.is_available(), 'CUDA required by this plan'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
COVERAGE_FILE=$PLAN_RUN_DIR/simulator-release.coverage uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m "not gpu and not slow and not performance and not multi_gpu and not live" --durations=15 --cov=src/sim --cov=src/config --cov=src/graph --cov=src/envs --cov-branch --cov-report=json:$PLAN_RUN_DIR/simulator-release-coverage.json
uv run --directory inventory-lab --extra dev --extra torchrl python -m pytest -p no:cacheprovider --ignore=tests/regression/test_agent_treatment_worker.py -m "gpu and not slow and not multi_gpu and not live"
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode minimal --output-dir $PLAN_RUN_DIR/simulator-release-minimal
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/check_release_dependencies.py --mode torchrl-bounds --output-dir $PLAN_RUN_DIR/simulator-release-torchrl
uv run --directory inventory-lab --extra dev --extra torchrl python -m ruff check src tests examples scripts
uv run --directory inventory-lab --extra dev --extra torchrl python scripts/run_mypy.py
git diff --check
```

| Gate | Executed result |
| --- | --- |
| CUDA availability | Actual GB300 detected; PyTorch/CUDA versions printed |
| CPU library selection with branch coverage | 1076 passed, 364 deselected, zero skipped; 31.63 seconds; four upstream TorchRL deprecation warnings |
| CUDA library selection | 362 passed, 1078 deselected, zero skipped; 63.69 seconds; includes invalid-action subprocesses, nonzero CPU/CUDA parity and bounded performance gates |
| Installed-wheel scenario regression | Passed within CPU selection, loading both packaged scenarios independently of editable imports |
| Minimal wheel | Fresh Python 3.11.16 / PyTorch 2.14.0+cpu environment; TorchRL absent; imports, vector reset/step and actionable missing-extra error all passed |
| TorchRL lower endpoint | Fresh Python 3.11.16 / PyTorch 2.14.0+cpu / TorchRL 0.8.1 / TensorDict 0.8.3; 12 passed, zero skipped/deselected |
| TorchRL upper endpoint | Fresh Python 3.11.16 / PyTorch 2.14.0+cpu / TorchRL 0.12.0 / TensorDict 0.12.4; 12 passed, zero skipped/deselected |
| Ruff / mypy / whitespace | Passed; mypy checked 58 source files and one additional source file |

Fresh checker directories were `simulator-release-minimal/minimal-3pn_zze8` and
`simulator-release-torchrl/torchrl-bounds-dx0upfr3` under `PLAN_RUN_DIR`.
Their version probes assert installed imports are beneath each disposable
interpreter prefix (`lib/python3.11/site-packages/inventory_lab/__init__.py`).
Both endpoint XML reports include all four baseline/TS1 and KPI boundary cases.
These are CPU compatibility checks, separate from the actual CUDA suite.

### Original finding and test-review dispositions

Every regression below passed in the combined selections or fresh dependency
gates above. Test paths are relative to `inventory-lab/tests`.

| ID | Completed repair/disposition and retained evidence |
| --- | --- |
| R001 | Simulator `_var_cvar` consumes exactly the upper 5% empirical mass, including fractional boundary atoms; evaluation delegates. `unit/test_kpi.py::TestVarCvar` tail cases and evaluation tests cover the 19-zero/1000 outlier, ties, constants, singleton, fractional 21/30 cases, CPU/CUDA and float32/64. VaR and empty behavior are preserved; corrected CVaR can change reported values. |
| R002 | Fixed-shape supplier reduction, measured on-hand accumulator denominator and cached retailer indices replace dynamic selection. Warmed rollout and configured-resolver profiler gates reject linked synchronization/D2H/nonzero; trajectory false and true both execute. |
| R003 | Episode IDs and seed provenance remain Python integers through evaluation, Parquet records and manifest JSON. `regression/test_evaluation.py::test_large_episode_identity_survives_evaluation_and_artifacts` covers adjacent values at 2**53 and near signed-int64 maximum; metric values remain floats and RNG/version-4 topology is unchanged. |
| R004 | GPU transition/cost tests pass explicit current policy and cost inputs. Nonzero parity asserts inventory 12/0, pipeline 8, lost sales 2, charged components [6,100,80,8,8], and reward -202. |
| R005 | Invalid CUDA action cases use bounded fresh interpreters and validate expected assertion diagnostics plus completion sentinel. All later CUDA cases pass in the same combined suite; production asynchronous validation is unchanged. |
| T001 | Library CI installs dev plus TorchRL and checks its import. Fresh no-extra wheel and both supported TorchRL endpoint gates pass without skips; GPU execution remains an external release gate. |
| T002 | Shared device fixture collects explicit CPU and GPU-marked CUDA cases; consolidated graph/device contracts retain CUDA parameters. The two complementary marker selections execute 1076/362 cases with no skips. |
| T003 | `unit/test_rationing.py` independently checks unequal allocations, zero/ample rows, min/max cancellation, weighted pools, bucket boundaries/wraparound and buffered/unbuffered behavior. Transition tests assert realized proportions and inventory balance. |
| T004 | Scenario, runtime, config, demand and lead-time parameter tables reject single invalid causes; public loader consistency tests reject before assembly. Numeric cost assembly and configured pipeline depths have separate expected values. |
| T005 | Actual adapter reward/nonzero parity and independent fulfillment balance replace self-comparisons. Shuffled CSV tests compare stable mappings/action indices/tensors; fixture depths are explicit and distinct from packaged scenarios. |
| T006 | Hypothesis action/initial state draws are reconstructible; process generators are separate. Demand tests assert floor/round/ceil and seeded mean/dispersion; property conservation and boundary cases retain independent oracles. |
| T007 | The before/after ID map above preserves each distinct guarantee across consolidation. Dead legacy fixtures and duplicated setup are removed; serialized invalid-bundle cases fail independently against fresh valid fixtures. |
| T008 | Functional rollout/TS1 checks moved into regression discovery; one transitive profiler helper owns CUDA attribution. Whole-rollout CPU allowance and incidental partial-KPI slice assertion are removed; inaccessible-state/exact-output assertions remain. |

### Coverage and remaining assertion gaps

Coverage comes from the CPU process only, excluding subprocess execution and the
separate CUDA/compatibility processes. It measures execution, not oracle quality.
The baseline in the plan used a different test inventory, so these counts do not
claim a matched-workload improvement or complete branch coverage.

| Area | Covered lines | Covered branches |
| --- | --- | --- |
| Simulator | 1027 / 1050 (97.81%) | 243 / 270 (90.00%) |
| Configuration | 1005 / 1040 (96.63%) | 272 / 310 (87.74%) |
| Graph | 452 / 492 (91.87%) | 151 / 180 (83.89%) |
| Environment adapters | 357 / 367 (97.28%) | 66 / 76 (86.84%) |

Meaningful remaining gaps include the graph compiler's empty-capacity-table
construction and some low-level malformed node/lane/CSV cases, direct TorchRL
reset with a supplied TensorDict seed, malformed catalog variants, and direct
rollout invalid-size/device guards. Several public preallocation validators make
later defensive compiler guards redundant for validated inputs. These paths are
not claimed covered merely because related public rejections pass. Missing-extra
behavior runs in a disposable subprocess and therefore is absent from this CPU
coverage report despite its explicit passing probe. No production changes were
introduced to force coverage. Slow 4096x365 baseline and 1024x90 TS1 stress,
multi-GPU/distributed hardware and live-service behavior are excluded; the
agent-owned treatment worker is out of scope. This is a bounded library release
selection, not an unrestricted repository suite or a new GPU CI deployment.


### Bounded GPU event and scaling capture

A runtime-only pytest observation plugin captured profiler events and passing
stdout from unchanged `tests/performance` (5 passed, 2 slow cases deselected,
zero skipped, 49.35 seconds). This supplementary run supplies event counts and
timing omitted by passing-test capture; the unmodified combined GPU gate remains
the release gate. No instrumentation was committed and no protected range,
workload, warmup or threshold changed.

| Protected range | Linked CUDA activities | Dynamic nonzero |
| --- | --- | --- |
| Default configured resolver (views only) | 0 | 0 |
| Warmed rollout, trajectory false | 1644 | 0 |
| Warmed rollout, trajectory true | 1814 | 0 |
| TS1 configured resolver | 64 | 0 |

All scoped synchronization and D2H assertions passed. The view-only default
resolver legitimately contains no device kernel; the other ranges require linked
CUDA activity, preventing a vacuous profiler pass.

TS1 used 32 episodes, horizon 64, seeds 0–31, trajectories and retained rollout
results disabled, one untimed warmup and five CUDA-event measurements per batch.
Median environment steps/second and maximum allocated CUDA bytes were:

| Batch | Median environment steps/s | Peak allocated bytes | Ratio to batch 1 |
| --- | --- | --- | --- |
| 1 | 314.78 | 1,361,408 | 1.00 |
| 8 | 2407.55 | 9,905,152 | 7.65 |
| 32 | 8727.09 | 38,893,056 | 27.72 |

Throughput was monotonic and batch 32 exceeded the unchanged 1.25x threshold.
These are batch-scaling results on this GPU/runtime, not before/after speedups or
portable latency guarantees. Raw events, attribution summary, measurements and
process inspection remain in `phase6-profiler-events.jsonl`,
`phase6-profiler-summary.json`, `phase6-scaling-output.txt`,
`phase6-diagnostic-gpu-processes.log` and `phase6-diagnostic.log` in `PLAN_RUN_DIR`.
