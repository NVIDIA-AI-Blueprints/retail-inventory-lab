#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


# Install Inventory Arena after validating its required host tools.

set -euo pipefail

readonly UV_INSTALLER_URL="https://astral.sh/uv/install.sh"
readonly NVM_INSTALLER_URL="https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh"
readonly DEFAULT_PACKAGE_SPEC="git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git@main#subdirectory=inventory-arena"
readonly PACKAGE_SPEC="${INVENTORY_AGENT_PACKAGE:-$DEFAULT_PACKAGE_SPEC}"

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

confirm_install() {
    local answer
    # Read the controlling terminal so curl | bash cannot consume the answer as code.
    if ! { printf 'inventory-arena: %s [y/N] ' "$1" >/dev/tty; } 2>/dev/null; then
        warn "confirmation requires a terminal; install the missing prerequisite manually and rerun"
        return 1
    fi
    if ! IFS= read -r answer </dev/tty; then
        return 1
    fi
    case "$answer" in
        y|Y|yes|YES|Yes) return 0 ;;
        *) warn "installation cancelled"; return 1 ;;
    esac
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

main() {
    local uv_bin tool_bin_dir
    require_git
    require_npx
    uv_bin="$(find_uv)"

    info "installing ${PACKAGE_SPEC} with uv"
    "$uv_bin" tool install --force "$PACKAGE_SPEC"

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
