# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a saved imitation policy with Inventory Lab metrics."""

from common.evaluate_policy import main as evaluate_policy


def main() -> None:
    evaluate_policy(__doc__)


if __name__ == "__main__":
    main()
