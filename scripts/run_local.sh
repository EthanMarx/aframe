#!/bin/bash
# Start a run made by `aframe-init snakemake --profile pipeline/profiles/local`
# in the environment made by scripts/setup_local_env.sh.
#
# Usage: AFRAME_LOCAL_ENV=<env> scripts/run_local.sh RUN_DIR [snakemake args]
set -euo pipefail
RUN_DIR=$(realpath -e "$1")
shift
export PATH="${AFRAME_LOCAL_ENV:?set to the environment made by setup_local_env.sh}/bin:$PATH"

# The environment installs the projects from the local repo. As in the
# containers, have the run's own copy of the code win.
# code/ doesn't exist before the first start, so list the repo's packages.
cd "$(dirname "$0")/.."
for package in projects/* libs/*; do
    PYTHONPATH=$RUN_DIR/code/$package${PYTHONPATH:+:$PYTHONPATH}
done
export PYTHONPATH
exec "$RUN_DIR/run.sh" "$@"
