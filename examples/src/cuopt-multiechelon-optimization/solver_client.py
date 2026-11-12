# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use the existing isolated cuOpt worker with this experiment's original settings."""

import pickle
import socket
import subprocess
from pathlib import Path


class SolverClient:
    """One local solver process for the duration of an evaluation."""

    def __init__(self, python: str):
        """Start the same worker used by the deterministic LP example."""
        self.connection, child = socket.socketpair()
        worker = Path(__file__).parents[1] / "cuopt-lp" / "solver_worker.py"
        self.process = subprocess.Popen(
            [python, str(worker), str(child.fileno())], pass_fds=(child.fileno(),)
        )
        child.close()
        self.reader = self.connection.makefile("rb")
        self.writer = self.connection.makefile("wb")
        self.runtime = pickle.load(self.reader)

    def solve(self, matrix, arrays: list, parameters: dict) -> dict:
        """Send the original sparse problem; acceptance remains owned by the policy."""
        request = dict(
            parameters=parameters,
            matrix=(matrix.data, matrix.indices, matrix.indptr),
            **dict(
                zip(
                    ("objective", "lower", "upper", "row_lower", "row_upper"),
                    arrays,
                    strict=True,
                )
            ),
        )
        pickle.dump(request, self.writer, protocol=5)
        self.writer.flush()
        response = pickle.load(self.reader)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def close(self) -> None:
        """Release the worker when the evaluation finishes."""
        self.writer.close()
        self.reader.close()
        self.connection.close()
        self.process.wait(timeout=30)
