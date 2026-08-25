"""Strict assistant-owned run specifications for managed execution."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, JsonValue, PositiveInt, field_validator, model_validator

from inventory_lab.config import (
    DynamicSSPolicyConfig,
    EvaluationProtocol,
    FreshMLPPolicyConfig,
    RuntimeConfig,
    ScenarioReference,
    SerializedMLPPolicyConfig,
    TrackingProtocol,
    TrainingProtocol,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")


def _safe_relative_path(value: str, *, field_name: str) -> str:
    if not value or "\\" in value:
        raise ValueError(f"{field_name} must be a non-empty POSIX-relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or path == PurePosixPath(".") or ".." in path.parts or path.as_posix() != value:
        raise ValueError(f"{field_name} must be a safe POSIX-relative path")
    return value


def _sha256(value: str, *, field_name: str) -> str:
    if not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{field_name} must be a lowercase SHA-256 digest")
    return value


class RunMetadata(BaseModel):
    """Experiment identity for one managed run draft."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_id: str = Field(min_length=1)


class FileReference(BaseModel):
    """Workspace-relative, digest-bound input file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    digest: str

    @field_validator("path")
    @classmethod
    def path_is_safe(cls, value: str) -> str:
        value = _safe_relative_path(value, field_name="path")
        if PurePosixPath(value).parts[0] != "runs":
            raise ValueError("bound input paths must resolve inside runs/")
        return value

    @field_validator("digest")
    @classmethod
    def digest_is_sha256(cls, value: str) -> str:
        return _sha256(value, field_name="digest")


class NoTreatment(BaseModel):
    """Explicit marker for a run with no decision-context treatment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["none"] = "none"


class DecisionContextTreatment(BaseModel):
    """Digest-bound policy-visible treatment inputs owned by the assistant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["decision_context"] = "decision_context"
    treatment_id: str
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    driver: FileReference

    @field_validator("treatment_id")
    @classmethod
    def treatment_id_is_safe(cls, value: str) -> str:
        if not _SAFE_ID_RE.fullmatch(value):
            raise ValueError("treatment_id must be a safe identifier")
        return value

TreatmentSpec: TypeAlias = Annotated[NoTreatment | DecisionContextTreatment, Field(discriminator="kind")]


class SerializedMLPRunPolicy(SerializedMLPPolicyConfig):  # type: ignore[misc]
    """Serialized Inventory Lab policy selection with assistant-owned identity."""

    bundle_digest: str

    @field_validator("bundle_path")
    @classmethod
    def bundle_path_is_safe(cls, value: str) -> str:
        value = _safe_relative_path(value, field_name="bundle_path")
        if PurePosixPath(value).parts[0] != "runs":
            raise ValueError("bundle_path must resolve inside runs/")
        return value

    @field_validator("bundle_digest")
    @classmethod
    def bundle_digest_is_sha256(cls, value: str) -> str:
        return _sha256(value, field_name="bundle_digest")


class LocalPythonRunPolicy(BaseModel):
    """Digest-bound trusted local Python policy for managed evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["local_python_policy"] = "local_python_policy"
    source: FileReference
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    assets: dict[str, FileReference] = Field(default_factory=dict)

    @field_validator("source")
    @classmethod
    def source_is_python(cls, value: FileReference) -> FileReference:
        if PurePosixPath(value.path).suffix != ".py":
            raise ValueError("source.path must name a .py source file")
        return value

    @field_validator("assets")
    @classmethod
    def asset_names_are_safe(cls, value: dict[str, FileReference]) -> dict[str, FileReference]:
        for name in value:
            if not _SAFE_ID_RE.fullmatch(name):
                raise ValueError("asset names must be safe identifiers")
        return value

    @model_validator(mode="after")
    def input_paths_are_unique(self) -> LocalPythonRunPolicy:
        paths = [self.source.path, *(reference.path for reference in self.assets.values())]
        if len(paths) != len(set(paths)):
            raise ValueError("local policy source and asset paths must be unique")
        return self


RunPolicy: TypeAlias = Annotated[
    DynamicSSPolicyConfig | FreshMLPPolicyConfig | SerializedMLPRunPolicy | LocalPythonRunPolicy,
    Field(discriminator="kind"),
]


class ArtifactRouting(BaseModel):
    """Safe workspace-relative destinations for managed run artifacts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_output_dir: str
    checkpoint_dir: str | None = None
    policy_bundle_path: str | None = None

    @field_validator("run_output_dir", "checkpoint_dir")
    @classmethod
    def run_paths_are_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = _safe_relative_path(value, field_name="run artifact path")
        if PurePosixPath(value).parts[0] != "runs":
            raise ValueError("run artifact paths must resolve inside runs/")
        return value

    @field_validator("policy_bundle_path")
    @classmethod
    def policy_bundle_path_is_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = _safe_relative_path(value, field_name="policy_bundle_path")
        if PurePosixPath(value).parts[0] != "runs":
            raise ValueError("policy_bundle_path must resolve inside runs/")
        return value


class _RunSpecCommon(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1]
    metadata: RunMetadata
    base_seed: int
    horizon: PositiveInt
    scenario: ScenarioReference
    scenario_digest: str
    policy: RunPolicy
    runtime: RuntimeConfig
    tracking: TrackingProtocol = Field(default_factory=TrackingProtocol)
    treatment: TreatmentSpec = Field(default_factory=NoTreatment)
    artifacts: ArtifactRouting

    @field_validator("scenario_digest")
    @classmethod
    def scenario_digest_is_sha256(cls, value: str) -> str:
        return _sha256(value, field_name="scenario_digest")

    @model_validator(mode="after")
    def values_are_canonical_json(self) -> _RunSpecCommon:
        try:
            json.dumps(
                self.model_dump(mode="json", exclude_none=False),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("RunSpec values must be finite canonical JSON") from exc
        return self


class EvaluateRunSpec(_RunSpecCommon):
    """Managed evaluation intent."""

    mode: Literal["evaluate"] = "evaluate"
    policy: Annotated[
        DynamicSSPolicyConfig | SerializedMLPRunPolicy | LocalPythonRunPolicy,
        Field(discriminator="kind"),
    ]
    evaluation_protocol: EvaluationProtocol

    @model_validator(mode="after")
    def protocol_is_executable(self) -> EvaluateRunSpec:
        if self.artifacts.checkpoint_dir is not None or self.artifacts.policy_bundle_path is not None:
            raise ValueError("evaluate artifacts support only run_output_dir")
        self.evaluation_protocol.validate_for_execution(horizon=self.horizon, world_size=self.runtime.world_size)
        return self


class TrainRunSpec(_RunSpecCommon):
    """Managed fresh-MLP training intent."""

    mode: Literal["train"] = "train"
    policy: FreshMLPPolicyConfig
    training_protocol: TrainingProtocol
    post_training_evaluation_protocol: EvaluationProtocol | None = None
    resume_checkpoint: FileReference | None = None

    @model_validator(mode="after")
    def protocols_are_executable(self) -> TrainRunSpec:
        self.training_protocol.local_minibatch_size(world_size=self.runtime.world_size)
        if self.post_training_evaluation_protocol is not None:
            self.post_training_evaluation_protocol.validate_for_execution(
                horizon=self.horizon, world_size=self.runtime.world_size
            )
        return self


RunSpec: TypeAlias = Annotated[EvaluateRunSpec | TrainRunSpec, Field(discriminator="mode")]


def validate_run_spec(value: Any) -> EvaluateRunSpec | TrainRunSpec:
    """Validate an arbitrary mapping as schema-version-1 evaluate/train intent."""
    from pydantic import TypeAdapter

    return TypeAdapter(RunSpec).validate_python(value)


def canonical_run_spec_bytes(run_spec: EvaluateRunSpec | TrainRunSpec) -> bytes:
    """Return the exact canonical JSON bytes used for identity and snapshots."""
    return json.dumps(
        run_spec.model_dump(mode="json", exclude_none=False),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def run_spec_digest(run_spec: EvaluateRunSpec | TrainRunSpec) -> str:
    """Return the canonical assistant RunSpec identity."""
    return hashlib.sha256(canonical_run_spec_bytes(run_spec)).hexdigest()


__all__ = [
    "ArtifactRouting",
    "DecisionContextTreatment",
    "EvaluateRunSpec",
    "FileReference",
    "LocalPythonRunPolicy",
    "NoTreatment",
    "RunMetadata",
    "RunSpec",
    "SerializedMLPRunPolicy",
    "TrainRunSpec",
    "canonical_run_spec_bytes",
    "run_spec_digest",
    "validate_run_spec",
]
