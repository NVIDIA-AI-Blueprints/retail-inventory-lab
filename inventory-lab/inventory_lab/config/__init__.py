# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration layer for inventory-lab.

Provides validated Pydantic models for every config section.
Malformed configs are rejected with clear ValidationError before
simulation starts.

Scenario models own simulator truth; callers compose runtime, policy, and
protocol models separately.
"""

from .cost import ObjectiveConfig, ShippingCostConfig, VariableOrderCostConfig
from .demand import (
    ActualDemandConfig,
    DemandSkuParams,
    TargetNodeDemandParams,
)
from .evaluation import AggregationConfig, EvaluationProtocol
from .lead_time import (
    ActualLeadTimeConfig,
    EdgeGroupParams,
    EdgeOverrideParams,
)
from .policy import (
    ActionConfig,
    BaselineSSPolicyConfig,
    FreshMLPPolicyConfig,
    LocalPythonPolicyConfig,
    ObservationConstructionConfig,
    SerializedMLPPolicyConfig,
)
from .runtime import ResolvedRuntime, RuntimeConfig, resolve_launcher_runtime
from .scenario import (
    SCENARIO_COMPONENTS_DIGEST_ALGORITHM,
    SCENARIO_COMPONENTS_DIGEST_SCHEMA_VERSION,
    LoadedScenario,
    ScenarioCatalog,
    ScenarioComponents,
    ScenarioConfig,
    ScenarioReference,
    load_scenario,
    load_scenario_components,
    scenario_bundle_digest,
    scenario_components_digest,
)
from .simulator import InitialStateConfig, SupplierModelConfig
from .tracking import (
    MLflowConfig,
    MLflowTrackingConfig,
    TensorBoardConfig,
    TensorBoardTrackingConfig,
    TrackingConfig,
    TrackingProtocol,
)
from .training import (
    OptimizerConfig,
    PolicyArchConfig,
    PPOTrainingParams,
    TrainingProtocol,
)

__all__ = [
    "SCENARIO_COMPONENTS_DIGEST_ALGORITHM",
    "SCENARIO_COMPONENTS_DIGEST_SCHEMA_VERSION",
    "ActionConfig",
    "ActualDemandConfig",
    "ActualLeadTimeConfig",
    "AggregationConfig",
    "BaselineSSPolicyConfig",
    "DemandSkuParams",
    "EdgeGroupParams",
    "EdgeOverrideParams",
    "EvaluationProtocol",
    "FreshMLPPolicyConfig",
    "InitialStateConfig",
    "LoadedScenario",
    "LocalPythonPolicyConfig",
    "MLflowConfig",
    "MLflowTrackingConfig",
    "ObjectiveConfig",
    "ObservationConstructionConfig",
    "OptimizerConfig",
    "PPOTrainingParams",
    "PolicyArchConfig",
    "ResolvedRuntime",
    "RuntimeConfig",
    "ScenarioCatalog",
    "ScenarioComponents",
    "ScenarioConfig",
    "ScenarioReference",
    "SerializedMLPPolicyConfig",
    "ShippingCostConfig",
    "SupplierModelConfig",
    "TargetNodeDemandParams",
    "TensorBoardConfig",
    "TensorBoardTrackingConfig",
    "TrackingConfig",
    "TrackingProtocol",
    "TrainingProtocol",
    "VariableOrderCostConfig",
    "load_scenario",
    "load_scenario_components",
    "resolve_launcher_runtime",
    "scenario_bundle_digest",
    "scenario_components_digest",
]
