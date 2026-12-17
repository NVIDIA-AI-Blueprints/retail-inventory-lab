#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


# Install Inventory Arena after validating its required host tools.

set -euo pipefail

readonly UV_INSTALLER_URL="https://astral.sh/uv/install.sh"
readonly NVM_INSTALLER_URL="https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh"
readonly DEFAULT_PACKAGE_SPEC="git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git@main#subdirectory=inventory-arena"
readonly PACKAGE_SPEC="${INVENTORY_AGENT_PACKAGE:-$DEFAULT_PACKAGE_SPEC}"
readonly OPENSHELL_INSTALLER_URL="https://raw.githubusercontent.com/ai-openshell/openshell/main/install.sh"
readonly OPENSHELL_GATEWAY_CONFIG="${OPENSHELL_GATEWAY_CONFIG:-$HOME/.config/openshell/gateway.toml}"
readonly OPENSHELL_GATEWAY_SERVICE="openshell-gateway"

info() {
    printf 'inventory-arena: %s\n' "$*"
}

warn() {
    printf 'inventory-arena: WARNING: %s\n' "$*" >&2
}

require_git() {
    if ! command -v git >/dev/null 2>&1; then
        printf 'inventory-arena: ERROR: git is required to install Inventory Arena\n' >&2
        return 1
    fi
}

# Ask a yes/no question on the controlling terminal: 0 for yes, 1 for no, 2 without a terminal.
ask() {
    local answer
    # Read the controlling terminal so curl | bash cannot consume the answer as code.
    if ! { printf 'inventory-arena: %s [y/N] ' "$1" >/dev/tty; } 2>/dev/null; then
        return 2
    fi
    if ! IFS= read -r answer </dev/tty; then
        return 1
    fi
    case "$answer" in
        y|Y|yes|YES|Yes) return 0 ;;
        *) return 1 ;;
    esac
}

confirm_install() {
    local status=0
    ask "$1" || status=$?
    case "$status" in
        0) return 0 ;;
        2) warn "confirmation requires a terminal; install the missing prerequisite manually and rerun" ;;
        *) warn "installation cancelled" ;;
    esac
    return 1
}

check_node_runtime() {
    local tool version_output
    # A binary on PATH can still fail to load in a minimal container.
    for tool in node npx; do
        if ! command -v "$tool" >/dev/null 2>&1; then
            warn "$tool is missing; install a working Node.js and npm before rerunning"
            return 1
        fi
        if ! version_output="$("$tool" --version 2>&1)"; then
            warn "$tool --version failed: $version_output"
            if [[ "$version_output" == *libatomic.so.1* ]]; then
                warn "On Debian/Ubuntu, install the missing runtime: sudo apt-get update && sudo apt-get install -y libatomic1"
            else
                warn "repair your Node.js/npm installation and verify node --version and npx --version before rerunning"
            fi
            return 1
        fi
    done
}

require_npx() {
    if command -v npx >/dev/null 2>&1; then
        check_node_runtime || return 1
        return
    fi

    confirm_install "npx is missing. Install Node.js LTS and npm using nvm (may update your shell profile)?" || return 1
    # nvm installs Node/npm under the user's account without sudo.
    export NVM_DIR="${NVM_DIR:-$HOME/.nvm}"
    if [[ ! -s "$NVM_DIR/nvm.sh" ]]; then
        info "installing nvm from ${NVM_INSTALLER_URL}"
        curl -LsSf "$NVM_INSTALLER_URL" | bash
    fi
    # Load nvm in this process so npx is available to the remaining installer steps.
    # shellcheck disable=SC1091
    source "$NVM_DIR/nvm.sh"
    if ! nvm install --lts; then
        warn "Node.js installation failed; resolve the diagnostic above before rerunning"
        warn "For libatomic.so.1 errors on Debian/Ubuntu: sudo apt-get update && sudo apt-get install -y libatomic1"
        return 1
    fi
    if ! command -v npx >/dev/null 2>&1; then
        warn "Node.js installation completed, but npx was not found"
        return 1
    fi
    check_node_runtime || return 1
    info "restart your shell after installation to load Node.js and npm"
}

find_uv() {
    if command -v uv >/dev/null 2>&1; then
        command -v uv
        return
    fi

    local install_dir
    install_dir="${UV_INSTALL_DIR:-${XDG_BIN_HOME:-$HOME/.local/bin}}"
    confirm_install "uv is missing. Install it from ${UV_INSTALLER_URL}?" >&2 || return 1
    info "uv was not found; installing it from ${UV_INSTALLER_URL}" >&2
    curl -LsSf "$UV_INSTALLER_URL" | env UV_INSTALL_DIR="$install_dir" sh >&2 || return 1

    if [[ ! -x "$install_dir/uv" ]]; then
        warn "uv installation completed, but $install_dir/uv was not found"
        return 1
    fi
    printf '%s\n' "$install_dir/uv"
}

# Offer to install OpenShell, which runs Arena's agents in sandboxes. It is optional, so nothing here stops the install.
offer_openshell() {
    local status=0
    command -v openshell >/dev/null 2>&1 && return 0
    info "OpenShell is not installed. Arena can run its agents in OpenShell sandboxes, which limit the files,"
    info "network, and credentials they reach. OpenShell's installer adds a system package with sudo and starts"
    info "its gateway as a user service."
    ask "Install OpenShell from ${OPENSHELL_INSTALLER_URL}?" || status=$?
    if [[ "$status" -ne 0 ]]; then
        info "skipped OpenShell; Arena's agents run on this machine until it is installed"
        return 0
    fi
    if ! curl -LsSf "$OPENSHELL_INSTALLER_URL" | sh; then
        warn "OpenShell installation failed; Arena's agents run on this machine until it is installed"
        return 0
    fi
    hash -r
    if ! command -v openshell >/dev/null 2>&1; then
        warn "OpenShell was installed, but openshell is not on PATH; restart the shell and rerun this installer"
    fi
}

# Check (--check) or set the gateway settings that Arena's sandboxes need. Other settings in the file are kept.
openshell_gateway_settings() {
    python3 - "$1" "$OPENSHELL_GATEWAY_CONFIG" <<'PYTHON'
import pathlib, re, sys

mode, path = sys.argv[1], pathlib.Path(sys.argv[2])
text = path.read_text() if path.exists() else ""
wanted = {
    "openshell": {"version": "2"},
    "openshell.drivers.docker": {"allow_driver_config": "true", "enable_bind_mounts": "true"},
    "openshell.drivers.docker.resource_admission": {"enabled": "false"},
}
configured = True
for table, keys in wanted.items():
    header = re.compile(rf"^\[{re.escape(table)}\][ \t]*$", re.M)
    match = header.search(text)
    if match is None:
        configured = False
        text = text.rstrip("\n") + f"\n\n[{table}]\n"
        match = header.search(text)
    start = match.end()
    following = re.compile(r"^\[", re.M).search(text, start)
    end = following.start() if following else len(text)
    body = text[start:end]
    for key, value in keys.items():
        line = re.compile(rf"^{key}[ \t]*=[ \t]*(.*?)[ \t]*$", re.M)
        found = line.search(body)
        if found is None or found.group(1) != value:
            configured = False
        body = line.sub(f"{key} = {value}", body) if found else body.rstrip("\n") + f"\n{key} = {value}\n"
    text = text[:start] + body + text[end:]
if mode == "--check":
    sys.exit(0 if configured else 1)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(text.lstrip("\n"))
PYTHON
}

# Offer to let an installed OpenShell gateway run Arena's sandboxes, and to restart it. Nothing here stops the install.
configure_openshell() {
    local status=0
    command -v openshell >/dev/null 2>&1 || return 0
    if ! command -v python3 >/dev/null 2>&1; then
        warn "python3 is missing, so the OpenShell gateway was not configured; see the Arena reference's gateway prerequisites"
        return 0
    fi
    if openshell_gateway_settings --check; then
        info "the OpenShell gateway already allows Arena's sandboxes"
        return 0
    fi
    info "OpenShell is installed. Arena needs gateway configuration version 2 and the gateway's Docker driver"
    info "to allow driver configuration and bind mounts, with resource admission off; Arena's own mount checks then"
    info "guard the mounts. This changes ${OPENSHELL_GATEWAY_CONFIG} and keeps its other settings."
    ask "Update the OpenShell gateway configuration for Arena?" || status=$?
    if [[ "$status" -ne 0 ]]; then
        warn "the OpenShell gateway was not configured; Arena's agents run on the host until it is"
        return 0
    fi
    if ! openshell_gateway_settings --write; then
        warn "could not update ${OPENSHELL_GATEWAY_CONFIG}; see the Arena reference's gateway prerequisites"
        return 0
    fi
    info "updated ${OPENSHELL_GATEWAY_CONFIG}"
    if ! command -v systemctl >/dev/null 2>&1 || ! systemctl --user cat "$OPENSHELL_GATEWAY_SERVICE" >/dev/null 2>&1; then
        info "restart the OpenShell gateway to apply the change"
        return 0
    fi
    status=0
    ask "Restart the OpenShell gateway now? Sandboxes that are running are interrupted." || status=$?
    if [[ "$status" -ne 0 ]]; then
        info "restart it later to apply the change: systemctl --user restart ${OPENSHELL_GATEWAY_SERVICE}"
    elif systemctl --user restart "$OPENSHELL_GATEWAY_SERVICE"; then
        info "restarted the OpenShell gateway"
    else
        warn "the OpenShell gateway did not restart; run systemctl --user restart ${OPENSHELL_GATEWAY_SERVICE}"
    fi
}

# OpenShell is optional and auto mode can fall back to the host, where Codex uses its own sandbox.
# This is advisory: never change host security policy or require sudo during the check.
check_host_sandbox() {
    local restricted probe_output
    [[ -r /proc/sys/kernel/apparmor_restrict_unprivileged_userns ]] || return 0
    read -r restricted </proc/sys/kernel/apparmor_restrict_unprivileged_userns || return 0
    [[ "$restricted" == 1 ]] || return 0

    if command -v bwrap >/dev/null 2>&1 && command -v timeout >/dev/null 2>&1; then
        # Unsharing the network exercises loopback setup, including the reported RTM_NEWADDR failure.
        if probe_output="$(timeout --kill-after=1s 5s bwrap --die-with-parent --unshare-user --unshare-net \
            --ro-bind / / -- /bin/true 2>&1)"; then
            info "host Bubblewrap user/network namespace probe passed (not a full Codex sandbox test)"
            return 0
        fi
        warn "host Bubblewrap user/network namespace probe failed: ${probe_output:-no diagnostic (possibly timed out)}"
        warn "AppArmor restricts unprivileged user namespaces; a missing or conflicting profile may be the cause."
    else
        warn "AppArmor restricts unprivileged user namespaces; host sandbox compatibility is unverified (bwrap or timeout missing)."
    fi

    warn "Codex agents running on the host, including the judge, may fail to execute commands."
    warn "This also matters when OpenShell auto mode falls back to the host. OpenShell sessions use sandbox_mode instead."
    warn "On Ubuntu, install distribution Bubblewrap first: sudo apt-get update && sudo apt-get install -y bubblewrap"
    warn "On Ubuntu 24.04, if AppArmor denies bwrap and no existing profile covers it, install and load the extra profile:"
    warn "sudo apt-get install -y apparmor-profiles apparmor-utils"
    warn "sudo install -m 644 /usr/share/apparmor/extra-profiles/bwrap-userns-restrict /etc/apparmor.d/bwrap-userns-restrict"
    warn "sudo apparmor_parser -r /etc/apparmor.d/bwrap-userns-restrict"
    warn "For Ubuntu 24.04 AppArmor profile setup and verification, see:"
    warn "https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab/blob/main/docs/arena/getting-started.md#host-sandbox-compatibility"
    warn "No AppArmor profiles or system settings were changed; installation will continue."
}

main() {
    local uv_bin tool_bin_dir
    require_git
    require_npx
    uv_bin="$(find_uv)"

    info "installing ${PACKAGE_SPEC} with uv"
    "$uv_bin" tool install --force "$PACKAGE_SPEC"
    offer_openshell
    configure_openshell
    check_host_sandbox

    echo -en '\n\n\n\n\n---RESULTS'; printf '%.0s-' {1..70}; echo ""

    tool_bin_dir="$("$uv_bin" tool dir --bin)"
    case ":$PATH:" in
        *":$tool_bin_dir:"*) ;;
        *)
            "$uv_bin" tool update-shell >/dev/null
            info "updated the shell PATH; restart the shell before running inventory-arena"
            ;;
    esac

    info "installation complete"
    info "next: inventory-arena edit config"
}

main "$@"
