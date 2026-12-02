# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the result an evaluation process prints as its final response."""

from __future__ import annotations

from pydantic import ValidationError

from ...models import EvaluationResult


def parse_evaluation_metrics(output: str, request_id: str) -> dict[str, float]:
    """Return the metrics of a valid final response for one request.

    Raises ``ValueError`` with a short reason when the response is not a
    complete result for ``request_id`` with finite numeric metrics.
    """
    try:
        result = EvaluationResult.model_validate_json(output)
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(str(part) for part in item['loc']) or 'output'}: {item['msg']}" for item in error.errors()
        )
        raise ValueError(f"stdout is not a complete JSON evaluation result ({details})") from None
    if result.request_id != request_id:
        raise ValueError(f"the result is for request {result.request_id!r}, not {request_id!r}")
    return dict(result.metrics)
