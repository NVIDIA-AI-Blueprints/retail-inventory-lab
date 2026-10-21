# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private execution-setup device resolution; never called by step hot paths."""

import torch


def resolve_execution_device(device: torch.device | str) -> torch.device:
    """Bind an unqualified CUDA request to the current ordinal once."""
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved
