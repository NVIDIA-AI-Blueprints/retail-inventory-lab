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
from .cost import AccountingConfig, CostConfig, ShippingCostConfig, VariableOrderCostConfig
from .demand import DemandConfig, DemandSamplingConfig, DemandSkuParams, TargetNodeDemandParams
from .discovery import (
    AutomationLevel,
    CandidateFamily,
    CandidateVisibleSplit,
    DiscoveryAutomationConfig,
    DiscoveryCandidateConfig,
    DiscoveryConfig,
    DiscoveryContextBudgetConfig,
    DiscoveryGateBudgetConfig,
    DiscoveryGateConfig,
    DiscoveryNatConfig,
    DiscoverySeedBundleConfig,
    DiscoverySeedsConfig,
    DiscoveryTargetConfig,
    SeedSplit,
)
from .evaluation import AggregationConfig, EvaluationConfig, StressTestConfig
from .experiment import ExecutionConfig, ExperimentConfig, MetadataConfig, load_experiment
from .lead_time import EdgeGroupParams, EdgeOverrideParams, LeadTimeConfig, LeadTimeSamplingConfig
from .network import EdgeConfig, NetworkConfig, NodeConfig
from .policy import SSNodeParams, SSPolicyConfig, SSSkuParams
from .simulator import (
    InitialInventoryConfig,
    SimulatorConfig,
    SupplierModelConfig,
)
from .tracking import MLflowConfig, TensorBoardConfig, TrackingConfig
from .training import (
    OptimizerConfig,
    PolicyArchConfig,
    RuntimeConfig,
    TrainingConfig,
    TrainingParams,
)
from .tuning import SchedulerConfig, SearchDimension, TuningConfig

__all__ = [
    "DEFAULT_COMPUTE_CONFIG_PATH",
    "DEVICE_SOURCE_SENTINEL",
    "AccountingConfig",
    "AggregationConfig",
    "AutomationLevel",
    "CandidateFamily",
    "CandidateVisibleSplit",
    "ComputeConfig",
    "CostConfig",
    "DemandConfig",
    "DemandSamplingConfig",
    "DemandSkuParams",
    "DiscoveryAutomationConfig",
    "DiscoveryCandidateConfig",
    "DiscoveryConfig",
    "DiscoveryContextBudgetConfig",
    "DiscoveryGateBudgetConfig",
    "DiscoveryGateConfig",
    "DiscoveryNatConfig",
    "DiscoverySeedBundleConfig",
    "DiscoverySeedsConfig",
    "DiscoveryTargetConfig",
    "EdgeConfig",
    "EdgeGroupParams",
    "EdgeOverrideParams",
    "EvaluationConfig",
    "ExecutionConfig",
    "ExperimentConfig",
    "InitialInventoryConfig",
    "LeadTimeConfig",
    "LeadTimeSamplingConfig",
    "MLflowConfig",
    "MetadataConfig",
    "NetworkConfig",
    "NodeConfig",
    "OptimizerConfig",
    "PolicyArchConfig",
    "RuntimeConfig",
    "SSNodeParams",
    "SSPolicyConfig",
    "SSSkuParams",
    "SchedulerConfig",
    "SearchDimension",
    "SeedSplit",
    "ShippingCostConfig",
    "SimulatorConfig",
    "StressTestConfig",
    "SupplierModelConfig",
    "TargetNodeDemandParams",
    "TensorBoardConfig",
    "TrackingConfig",
    "TrainingConfig",
    "TrainingParams",
    "TuningConfig",
    "VariableOrderCostConfig",
    "load_compute_config",
    "load_experiment",
]
