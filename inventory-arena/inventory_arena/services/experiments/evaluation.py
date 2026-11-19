# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persist tool-independent evaluation requests with experiment records."""

from ..evaluation import EvaluationRequest


class EvaluationSpec(EvaluationRequest):
    """Record one frozen evaluation attempt independently of development jobs."""
