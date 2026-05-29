# Trainable Policy Orchestrator

Read and follow `docs/agent_governance.md` before using this skill.

Use this skill when a TS1 discovery claim depends on a trained neural policy or
checkpoint-backed candidate rather than direct candidate-local policy code.

## Required Inputs

- Discovery config, normally `configs/discovery/baseline.yaml`.
- Discovery run directory under `artifacts/discovery/<run_id>`.
- Repo-local training experiment YAML, normally
  `configs/experiments/ts1_multigpu_fast_experiment.yaml` on the 8-GPU TS1
  discovery host.
- Trainable stage name, normally `ts1_ranking_training`.

## Workflow

1. Verify the discovery config has `trainable.enabled: true` and a
   ranking-eligible `trainable.ts1_ranking_training` stage.
2. Run the first-class checkpoint workflow:

   ```bash
   uv run inventory-lab discover-trainable-checkpoint \
     configs/discovery/baseline.yaml \
     --run-dir artifacts/discovery/<run_id> \
     --training-experiment configs/experiments/ts1_multigpu_fast_experiment.yaml \
     --stage ts1_ranking_training
   ```

3. Inspect `trainable_checkpoints/<candidate_id>/workflow.json`,
   `candidate_record.json`, `score.json`, `training_stage.json`,
   `training_curve.json`, and the generated `checkpoint_candidate.py`.
4. Confirm `training_evidence_tier == "ts1_ranking_training"`,
   `training_ranking_eligible == true`, and checkpoint and training-config
   hashes are present.
5. Confirm `candidate_evidence/candidate_evidence_pack.json` includes the new
   candidate before the next `discover-plan-candidates` call.

## Fail-Closed Checks

- Do not use `trainable_smoke` as ranking evidence.
- Do not hand-author absolute checkpoint paths in candidate metadata.
- Do not wrap this discovery command with `scripts/train.sh`; the evaluator
  launches DDP itself for multi-GPU training experiments.
- Do not relabel a centralized MLP checkpoint as `gnn_policy` or
  `decentralized_mlp`; the committed automated checkpoint loader is MLPPolicy.
- Do not make promotion claims from search evidence. Hidden held-out promotion
  and human review still apply.
