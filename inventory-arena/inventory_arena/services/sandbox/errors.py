# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exceptions raised by the sandbox service and the commands it runs. Messages are fixed sentences without secrets."""


class SandboxUnavailable(RuntimeError):
    """A subagent's sandbox could not be created; the message is a short reason."""


class SandboxRefusedError(RuntimeError):
    """``sandbox.enable: true`` and the subagent's sandbox is unavailable, so its process must not start."""


class CliError(RuntimeError):
    """Base class for OpenShell wrapper failures; messages are fixed sentences."""


class CliNotFound(CliError):
    """The openshell executable is not on PATH."""

    def __init__(self) -> None:
        super().__init__("the openshell CLI is not on PATH")


class CliTimeout(CliError):
    """An openshell call did not finish within its time limit."""

    def __init__(self, action: str) -> None:
        super().__init__(f"openshell {action} did not finish in time")


class CliFailed(CliError):
    """An openshell call exited with a nonzero status; its output is not included."""

    def __init__(self, action: str, returncode: int) -> None:
        super().__init__(f"openshell {action} exited with status {returncode}")
        self.returncode = returncode


class CliParseError(CliError):
    """openshell printed output that does not have the expected shape."""

    def __init__(self) -> None:
        super().__init__("openshell printed output that Arena could not read")


class VolumeError(RuntimeError):
    """The volume or its directory could not be prepared; the message is a fixed sentence."""


class ImageError(RuntimeError):
    """The sandbox image could not be pulled; the message is a fixed sentence."""
