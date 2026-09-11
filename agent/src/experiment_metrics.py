"""Pure, configured definitions for assistant experiment result metrics."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MetricDirection = Literal["minimize", "maximize", "none"]
MetricFormat = Literal["number", "percentage"]


class MetricDefinition(BaseModel):
    """Numeric metric metadata; percentages are expressed in percentage points."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    label: str
    description: str | None = None
    unit: str | None = None
    format: MetricFormat
    minimum: float | None = Field(default=None, strict=True, allow_inf_nan=False)
    maximum: float | None = Field(default=None, strict=True, allow_inf_nan=False)
    direction: MetricDirection
    display_order: int = Field(ge=0, strict=True)
    leaderboard_priority: int | None = Field(default=None, gt=0, strict=True)

    @field_validator("label", "description", "unit")
    @classmethod
    def _nonblank_text(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("metric text must be nonblank")
        return value

    @model_validator(mode="after")
    def _consistent_definition(self) -> Self:
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("minimum cannot exceed maximum")
        if self.direction == "none" and self.leaderboard_priority is not None:
            raise ValueError("direction none cannot have a leaderboard priority")
        if self.format == "percentage":
            if self.minimum is None or self.maximum is None or self.minimum < 0 or self.maximum > 100:
                raise ValueError("percentage metrics require bounds within [0, 100]")
            if self.unit is not None:
                raise ValueError("percentage metrics cannot specify a unit")
        return self


def default_inventory_lab_metrics() -> list[MetricDefinition]:
    """Return independent Inventory Lab defaults for an omitted catalog."""
    return [
        MetricDefinition(
            key="mean_total_cost", label="Mean total cost", format="number", minimum=0,
            direction="minimize", display_order=0, leaderboard_priority=1,
        ),
        MetricDefinition(
            key="mean_fill_rate_percentage", label="Mean fill rate percentage", format="percentage",
            minimum=0, maximum=100, direction="maximize", display_order=1, leaderboard_priority=2,
        ),
        MetricDefinition(
            key="mean_service_level_percentage", label="Mean service level percentage", format="percentage",
            minimum=0, maximum=100, direction="maximize", display_order=2, leaderboard_priority=3,
        ),
        MetricDefinition(
            key="total_cost_std", label="Total cost std", format="number", minimum=0,
            direction="minimize", display_order=3,
        ),
        MetricDefinition(
            key="cvar_95_total_cost", label="CVaR 95 total cost", format="number", minimum=0,
            direction="minimize", display_order=4,
        ),
    ]


class MetricCatalog(BaseModel):
    """Ordered metric configuration with one primary metric unless empty."""

    model_config = ConfigDict(extra="forbid")

    metrics: list[MetricDefinition] = Field(default_factory=default_inventory_lab_metrics)

    @model_validator(mode="after")
    def _unique_catalog(self) -> Self:
        for field in ("key", "display_order", "leaderboard_priority"):
            values = [getattr(metric, field) for metric in self.metrics if getattr(metric, field) is not None]
            if len(values) != len(set(values)):
                raise ValueError(f"duplicate metric {field}")
        if self.metrics and sum(metric.leaderboard_priority == 1 for metric in self.metrics) != 1:
            raise ValueError("a nonempty catalog requires exactly one priority-1 primary metric")
        return self
