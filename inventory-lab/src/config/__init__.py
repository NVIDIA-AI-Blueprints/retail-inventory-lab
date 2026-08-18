"""Configuration layer for inventory-lab.

Provides validated Pydantic models for every config section.
Malformed configs are rejected with clear ValidationError before
simulation starts.

Usage::

    from inventory_lab.config import load_experiment
    experiment = load_experiment("configs/experiments/baseline_experiment.yaml")
"""

from .compute import (
    DEFAULT_COMPUTE_CONFIG_PATH,
    DEVICE_SOURCE_SENTINEL,
    ComputeConfig,
    load_compute_config,
)
from .cost import (
    AccountingConfig,
    CostConfig,
    ObjectiveConfig,
    ShippingCostConfig,
    VariableOrderCostConfig,
)
from .demand import (
    ActualDemandConfig,
    DemandConfig,
    DemandSamplingConfig,
    DemandSkuParams,
    TargetNodeDemandParams,
)
from .evaluation import AggregationConfig, EvaluationConfig, StressTestConfig
from .experiment import ExecutionConfig, ExperimentConfig, MetadataConfig, load_experiment
from .lead_time import (
    ActualLeadTimeConfig,
    EdgeGroupParams,
    EdgeOverrideParams,
    LeadTimeConfig,
    LeadTimeSamplingConfig,
)
from .network import EdgeConfig, NetworkConfig, NodeConfig
from .policy import DynamicSSPolicyConfig
from .scenario import (
    LoadedScenario,
    ScenarioCatalog,
    ScenarioComponents,
    ScenarioConfig,
    ScenarioReference,
    load_scenario,
    load_scenario_components,
    scenario_bundle_digest,
)
from .simulator import (
    InitialInventoryConfig,
    InitialStateConfig,
    SimulatorConfig,
    SupplierModelConfig,
)
from .tracking import MLflowConfig, TensorBoardConfig, TrackingConfig
from .training import (
    ActionConfig,
    OptimizerConfig,
    PolicyArchConfig,
    RuntimeConfig,
    TrainingConfig,
    TrainingParams,
)

__all__ = [
    "DEFAULT_COMPUTE_CONFIG_PATH",
    "DEVICE_SOURCE_SENTINEL",
    "AccountingConfig",
    "ActionConfig",
    "ActualDemandConfig",
    "ActualLeadTimeConfig",
    "AggregationConfig",
    "ComputeConfig",
    "CostConfig",
    "DemandConfig",
    "DemandSamplingConfig",
    "DemandSkuParams",
    "DynamicSSPolicyConfig",
    "EdgeConfig",
    "EdgeGroupParams",
    "EdgeOverrideParams",
    "EvaluationConfig",
    "ExecutionConfig",
    "ExperimentConfig",
    "InitialInventoryConfig",
    "InitialStateConfig",
    "LeadTimeConfig",
    "LeadTimeSamplingConfig",
    "LoadedScenario",
    "MLflowConfig",
    "MetadataConfig",
    "NetworkConfig",
    "NodeConfig",
    "ObjectiveConfig",
    "OptimizerConfig",
    "PolicyArchConfig",
    "RuntimeConfig",
    "ScenarioCatalog",
    "ScenarioComponents",
    "ScenarioConfig",
    "ScenarioReference",
    "ShippingCostConfig",
    "SimulatorConfig",
    "StressTestConfig",
    "SupplierModelConfig",
    "TargetNodeDemandParams",
    "TensorBoardConfig",
    "TrackingConfig",
    "TrainingConfig",
    "TrainingParams",
    "VariableOrderCostConfig",
    "load_compute_config",
    "load_experiment",
    "load_scenario",
    "load_scenario_components",
    "scenario_bundle_digest",
]
