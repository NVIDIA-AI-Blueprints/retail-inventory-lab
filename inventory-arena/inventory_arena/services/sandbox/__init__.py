# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run ACP subagents in OpenShell sandboxes: one long-lived sandbox per subagent.

``service`` creates the sandboxes at startup, gives each sandboxed subagent an
executor that starts its processes there, and deletes the sandboxes at
shutdown; ``host`` reads what they mount from the host; ``openshell``,
``policy``, ``volume``, ``gpus`` and ``image`` build the CLI calls, the policy, the home
volume, the GPU flags, and the image pull.
"""

from .service import SandboxService, login_argv

__all__ = ["SandboxService", "login_argv"]
