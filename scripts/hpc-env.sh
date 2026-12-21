# shellcheck shell=bash

hpc_flake=$HPC_LOCAL_DIR/flake
hpc_flake_shell=path:$hpc_flake#devShells.x86_64-linux.hpc
hpc_gcroots=/nix/var/nix/gcroots

hpc_step() {
    local message=$1 start=$SECONDS
    shift
    [[ -t 2 ]] && printf '%s... ' "$message" >&2
    "$@" || return 1
    printf '\r%s... done (%ss)\n' "$message" "$((SECONDS - start))" >&2
}

hpc_build_dev_shell() {
    if [[ -n ${SLURM_JOB_ID:-} ]]; then
        echo "error: .hpc/store.tar does not match the flake and compute nodes are offline;" >&2
        echo "       run ./scripts/hpc-shell on the login node first" >&2
        return 1
    fi

    hpc_step "fetching nix-output-monitor (the first run downloads nixpkgs)" \
        nix build --quiet --log-format raw --inputs-from "path:$hpc_flake" nixpkgs#nix-output-monitor \
        --out-link "$hpc_gcroots/hpc-nom" || return 1

    echo "building the dev shell:" >&2
    nix build -vv --log-format internal-json --out-link "$hpc_gcroots/hpc-devshell" \
        "$hpc_flake_shell" 2>&1 | "$hpc_gcroots/hpc-nom/bin/nom" --json
    ((PIPESTATUS[0] == 0))
}

hpc_print_dev_env() { hpc_env=$(nix print-dev-env --quiet --log-format raw "$hpc_flake_shell"); }

hpc_pack_store() {
    local archive=$HPC_DIR/store.tar
    tar -cf "$archive.$$" -C "$HPC_LOCAL_DIR" nix || return 1
    mv "$archive.$$" "$archive"
    printf '%s\n' "$HPC_FLAKE_SUMS" >"$HPC_DIR/store.sums"
    touch "$HPC_LOCAL_DIR/ready"
}

cd "$HPC_ROOT" || exit 1
mkdir -p "$hpc_flake" && cp flake.nix flake.lock "$hpc_flake/" || exit 1

if [[ -e $HPC_LOCAL_DIR/ready ]]; then
    hpc_print_dev_env || exit 1
else
    hpc_build_dev_shell || exit 1
    hpc_step "evaluating the dev shell" hpc_print_dev_env || exit 1
    hpc_step "packing the store into .hpc/store.tar for the other nodes" hpc_pack_store || exit 1
fi

if [[ $- == *i* ]]; then
    PS1='[hpc \h \W]\$ '
    HISTFILE=$HPC_DIR/bash_history
fi

eval "$hpc_env"

export LD_LIBRARY_PATH=$HPC_DRIVER_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

unset hpc_flake hpc_flake_shell hpc_gcroots hpc_env
unset -f hpc_step hpc_build_dev_shell hpc_print_dev_env hpc_pack_store

# vim: ft=bash
