#!/usr/bin/env bash

# Install Inventory Agent after validating its required host tools.

set -euo pipefail

readonly UV_INSTALLER_URL="https://astral.sh/uv/install.sh"
readonly DEFAULT_PACKAGE_SPEC="git+https://github.com/NVIDIA-AI-Blueprints/retail-inventory-lab.git@main#subdirectory=agent"
readonly PACKAGE_SPEC="${INVENTORY_AGENT_PACKAGE:-$DEFAULT_PACKAGE_SPEC}"

info() {
    printf 'inventory-agent: %s\n' "$*"
}

warn() {
    printf 'inventory-agent: WARNING: %s\n' "$*" >&2
}

require_git() {
    if ! command -v git >/dev/null 2>&1; then
        printf 'inventory-agent: ERROR: git is required to install Inventory Agent\n' >&2
        return 1
    fi
}

require_npx() {
    if ! command -v npx >/dev/null 2>&1; then
        printf 'inventory-agent: ERROR: npx is required to run the default Codex developer subagent; install Node.js and npm first\n' >&2
        return 1
    fi
}

require_docker() {
    if ! command -v docker >/dev/null 2>&1; then
        printf 'inventory-agent: ERROR: Docker is required; install and configure Docker first\n' >&2
        return 1
    fi
    if ! docker compose version >/dev/null 2>&1; then
        printf 'inventory-agent: ERROR: Docker Compose v2 is required but was not detected\n' >&2
        return 1
    fi
    if ! docker info >/dev/null 2>&1; then
        printf 'inventory-agent: ERROR: Docker is not configured for the current user; ensure the daemon is running and the user has permission\n' >&2
        return 1
    fi

    info "Docker and Compose detected"
}

find_uv() {
    if command -v uv >/dev/null 2>&1; then
        command -v uv
        return
    fi

    local install_dir
    install_dir="${UV_INSTALL_DIR:-${XDG_BIN_HOME:-$HOME/.local/bin}}"
    info "uv was not found; installing it from ${UV_INSTALLER_URL}" >&2
    curl -LsSf "$UV_INSTALLER_URL" | env UV_INSTALL_DIR="$install_dir" sh >&2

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
    require_docker
    uv_bin="$(find_uv)"

    info "installing ${PACKAGE_SPEC} with uv"
    "$uv_bin" tool install --force "$PACKAGE_SPEC"

    echo -en '\n\n\n\n\n---RESULTS'; printf '%.0s-' {1..70}; echo ""

    tool_bin_dir="$("$uv_bin" tool dir --bin)"
    case ":$PATH:" in
        *":$tool_bin_dir:"*) ;;
        *)
            "$uv_bin" tool update-shell >/dev/null
            info "updated the shell PATH; restart the shell before running inventory-agent"
            ;;
    esac

    info "installation complete"
    info "next: inventory-agent edit config"
}

main "$@"
