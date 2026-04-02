"""Configuration layer for inventory-lab.

Provides validated Pydantic models for every config section.
Malformed configs are rejected with clear ValidationError before
simulation starts.

Usage::

    from inventory_lab.config import load_experiment
    experiment = load_experiment("configs/experiments/paper_reproduction.yaml")
"""

from .cost import AccountingConfig, CostConfig, ShippingCostConfig, VariableOrderCostConfig
from .demand import DemandConfig, DemandSamplingConfig, DemandSkuParams, TargetNodeDemandParams
from .evaluation import AggregationConfig, EvaluationConfig, StressTestConfig
from .experiment import ExecutionConfig, ExperimentConfig, MetadataConfig, load_experiment
from .lead_time import EdgeGroupParams, EdgeOverrideParams, LeadTimeConfig, LeadTimeSamplingConfig
from .network import EdgeConfig, NetworkConfig, NodeConfig
from .policy import SSNodeParams, SSPolicyConfig, SSSkuParams
from .simulator import (
    BatchingConfig,
    ExecutionFlags,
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
    "AccountingConfig",
    "AggregationConfig",
    "BatchingConfig",
    "CostConfig",
    "DemandConfig",
    "DemandSamplingConfig",
    "DemandSkuParams",
    "EdgeConfig",
    "EdgeGroupParams",
    "EdgeOverrideParams",
    "EvaluationConfig",
    "ExecutionConfig",
    "ExecutionFlags",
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
    "load_experiment",
]
