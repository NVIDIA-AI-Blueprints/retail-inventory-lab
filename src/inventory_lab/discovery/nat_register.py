"""NAT runtime registrations for inventory-lab discovery functions.

These functions are narrow artifact IO boundaries. They validate structured
inputs and write/read explicit artifacts; they do not invent agent decisions or
replace live model reasoning.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nat.builder.builder import Builder
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig
from pydantic import ConfigDict

from .artifacts import DiscoveryArtifactStore
from .ideas import write_idea_records
from .models import (
    AnalysisReport,
    CodingTaskPacket,
    IdeaRecord,
    NatTraceRecord,
    ReviewRecord,
    SelectorDecision,
)
from .nat_tools import (
    NatAnalysisReportInput,
    NatAnalysisReportOutput,
    NatEvaluationIntentInput,
    NatEvaluationIntentOutput,
    NatPromotionDraftInput,
    NatPromotionDraftOutput,
    NatPromptArtifactInput,
    NatPromptArtifactOutput,
    NatReadRedactedArtifactsInput,
    NatRedactedArtifactsOutput,
    NatReviewRecordInput,
    NatReviewRecordOutput,
    NatSelectorDecisionInput,
    NatSelectorDecisionOutput,
    NatTaskPacketInput,
    NatTaskPacketOutput,
    NatToolInputBase,
    NatTraceWriteInput,
    NatTraceWriteOutput,
    NatWriteIdeaRecordInput,
    NatWriteIdeaRecordOutput,
    read_redacted_artifacts,
    resolve_hidden_seed_ids_for_nat_payload,
)
from .selector import write_selector_decision


class _StrictFunctionConfig(FunctionBaseConfig):
    """Strict NAT function config base for inventory-lab tools."""

    model_config = ConfigDict(extra="forbid")


class ReadRedactedArtifactsConfig(_StrictFunctionConfig, name="read_redacted_artifacts"):
    """Read artifact previews with hidden promotion details redacted."""


class WriteIdeaRecordConfig(_StrictFunctionConfig, name="write_idea_record"):
    """Write IdeaRecord artifacts supplied by a NAT agent."""


class SelectHypothesesConfig(_StrictFunctionConfig, name="select_hypotheses"):
    """Write a SelectorDecision artifact supplied by a NAT agent."""


class WritePromptArtifactConfig(_StrictFunctionConfig, name="write_prompt_artifact"):
    """Write prompt markdown and metadata artifacts supplied by a NAT agent."""


class WriteTaskPacketConfig(_StrictFunctionConfig, name="write_task_packet"):
    """Write a CodingTaskPacket artifact supplied by a NAT agent."""


class WriteReviewRecordConfig(_StrictFunctionConfig, name="write_review_record"):
    """Write a ReviewRecord artifact supplied by a NAT agent."""


class ScheduleEvaluationCommandConfig(
    _StrictFunctionConfig,
    name="schedule_evaluation_command",
):
    """Write evaluator command-intent artifacts supplied by a NAT agent."""


class WriteAnalysisReportConfig(_StrictFunctionConfig, name="write_analysis_report"):
    """Write an AnalysisReport artifact supplied by a NAT agent."""


class DraftPromotionPackageConfig(_StrictFunctionConfig, name="draft_promotion_package"):
    """Write promotion draft artifacts supplied by a NAT agent."""


class WriteNatTraceConfig(_StrictFunctionConfig, name="write_nat_trace"):
    """Write a NatTraceRecord artifact supplied by a NAT workflow."""


def _hidden_seed_ids_for_payload(payload: NatToolInputBase) -> list[int]:
    return resolve_hidden_seed_ids_for_nat_payload(
        Path(payload.run_dir),
        payload.input_artifacts,
    )


def _read_redacted_artifacts_for_payload(
    payload: NatReadRedactedArtifactsInput,
) -> list[dict[str, Any]]:
    store = DiscoveryArtifactStore(Path(payload.run_dir))
    return read_redacted_artifacts(
        store,
        [artifact.path or artifact.artifact_id for artifact in payload.input_artifacts],
        hidden_seed_ids=_hidden_seed_ids_for_payload(payload),
        max_chars=payload.max_chars,
    )


@register_function(config_type=ReadRedactedArtifactsConfig)
async def register_read_redacted_artifacts(
    _config: ReadRedactedArtifactsConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatReadRedactedArtifactsInput) -> NatRedactedArtifactsOutput:
        summaries = _read_redacted_artifacts_for_payload(payload)
        return NatRedactedArtifactsOutput(
            summaries=summaries,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Read artifact previews with hidden promotion details redacted.",
        input_schema=NatReadRedactedArtifactsInput,
    )


@register_function(config_type=WriteIdeaRecordConfig)
async def register_write_idea_record(
    _config: WriteIdeaRecordConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatWriteIdeaRecordInput) -> NatWriteIdeaRecordOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
        ideas = [IdeaRecord.model_validate(record) for record in payload.idea_records]
        write_idea_records(store, ideas, hidden_seed_ids=hidden_seed_ids)
        return NatWriteIdeaRecordOutput(
            idea_ids=[idea.idea_id for idea in ideas],
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write schema-valid IdeaRecord artifacts supplied by NAT.",
        input_schema=NatWriteIdeaRecordInput,
    )


@register_function(config_type=SelectHypothesesConfig)
async def register_select_hypotheses(
    _config: SelectHypothesesConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatSelectorDecisionInput) -> NatSelectorDecisionOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
        decision = SelectorDecision.model_validate(payload.selector_decision)
        write_selector_decision(store, decision, hidden_seed_ids=hidden_seed_ids)
        return NatSelectorDecisionOutput(
            selector_decision_id=decision.selector_decision_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write a schema-valid SelectorDecision supplied by NAT.",
        input_schema=NatSelectorDecisionInput,
    )


@register_function(config_type=WritePromptArtifactConfig)
async def register_write_prompt_artifact(
    _config: WritePromptArtifactConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatPromptArtifactInput) -> NatPromptArtifactOutput:
        prompt_dir = Path(payload.run_dir) / "prompts"
        prompt_dir.mkdir(parents=True, exist_ok=True)
        (prompt_dir / f"{payload.prompt_id}.md").write_text(
            payload.prompt_markdown + "\n",
            encoding="utf-8",
        )
        (prompt_dir / f"{payload.prompt_id}.json").write_text(
            json.dumps(
                {**payload.prompt_metadata, "prompt_id": payload.prompt_id},
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return NatPromptArtifactOutput(
            prompt_id=payload.prompt_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write prompt markdown and metadata supplied by NAT.",
        input_schema=NatPromptArtifactInput,
    )


@register_function(config_type=WriteTaskPacketConfig)
async def register_write_task_packet(
    _config: WriteTaskPacketConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatTaskPacketInput) -> NatTaskPacketOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        hidden_seed_ids = _hidden_seed_ids_for_payload(payload)
        task_packet = CodingTaskPacket.model_validate(payload.task_packet)
        store.write_json(
            Path("task_packets") / f"{task_packet.task_packet_id}.json",
            task_packet,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=True,
        )
        return NatTaskPacketOutput(
            task_packet_id=task_packet.task_packet_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write a schema-valid CodingTaskPacket supplied by NAT.",
        input_schema=NatTaskPacketInput,
    )


@register_function(config_type=WriteReviewRecordConfig)
async def register_write_review_record(
    _config: WriteReviewRecordConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatReviewRecordInput) -> NatReviewRecordOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        review = ReviewRecord.model_validate(payload.review_record)
        store.write_json(Path("reviews") / f"{review.review_id}.json", review)
        return NatReviewRecordOutput(
            review_id=review.review_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write a schema-valid ReviewRecord supplied by NAT.",
        input_schema=NatReviewRecordInput,
    )


@register_function(config_type=ScheduleEvaluationCommandConfig)
async def register_schedule_evaluation_command(
    _config: ScheduleEvaluationCommandConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatEvaluationIntentInput) -> NatEvaluationIntentOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        store.write_json("evaluation/command_intent.json", payload.command_intent)
        return NatEvaluationIntentOutput(
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write evaluator command intent supplied by NAT.",
        input_schema=NatEvaluationIntentInput,
    )


@register_function(config_type=WriteAnalysisReportConfig)
async def register_write_analysis_report(
    _config: WriteAnalysisReportConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatAnalysisReportInput) -> NatAnalysisReportOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        report = AnalysisReport.model_validate(payload.analysis_report)
        relative_dir = Path("analysis") / report.candidate_id
        store.write_json(
            relative_dir / "analysis_report.json",
            report,
        )
        from .analysis import _render_markdown_report

        markdown_path = Path(payload.run_dir) / relative_dir / "report.md"
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(_render_markdown_report(report), encoding="utf-8")
        return NatAnalysisReportOutput(
            analysis_report_id=report.analysis_report_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write a schema-valid AnalysisReport supplied by NAT.",
        input_schema=NatAnalysisReportInput,
    )


@register_function(config_type=DraftPromotionPackageConfig)
async def register_draft_promotion_package(
    _config: DraftPromotionPackageConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatPromotionDraftInput) -> NatPromotionDraftOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        review_id = str(payload.champion_review.get("promotion_review_id", "promotion_review"))
        output_dir = (
            Path(payload.output_dir)
            if payload.output_dir is not None
            else (Path(payload.run_dir) / "promotion")
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        review_path = output_dir / "champion_review.json"
        review_path.write_text(
            json.dumps(payload.champion_review, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        store.write_json("promotion/champion_review.json", payload.champion_review)
        pr_path = output_dir / "champion_pr.md"
        pr_path.parent.mkdir(parents=True, exist_ok=True)
        pr_path.write_text(payload.champion_pr_markdown + "\n", encoding="utf-8")
        return NatPromotionDraftOutput(
            promotion_review_id=review_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status="passed",
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write promotion draft artifacts supplied by NAT.",
        input_schema=NatPromotionDraftInput,
    )


@register_function(config_type=WriteNatTraceConfig)
async def register_write_nat_trace(
    _config: WriteNatTraceConfig,
    _builder: Builder,
) -> Any:
    async def _run(payload: NatTraceWriteInput) -> NatTraceWriteOutput:
        store = DiscoveryArtifactStore(Path(payload.run_dir))
        trace = NatTraceRecord.model_validate(payload.trace_record)
        store.append_jsonl("nat/traces/runtime.jsonl", trace)
        return NatTraceWriteOutput(
            trace_id=trace.trace_id,
            output_artifact_ids=payload.output_artifact_ids,
            redaction_status=trace.redaction_status,
        )

    yield FunctionInfo.from_fn(
        _run,
        description="Write a schema-valid NatTraceRecord supplied by NAT.",
        input_schema=NatTraceWriteInput,
    )
