#!/bin/sh
set -eu
cd "$(dirname "$0")"
for script in audit score perturb diagnostics windows issue coverage check markers availability; do
    python3 "$script.py"
done
if [ "${1:-}" = "--refit" ]; then
    for script in refit refit_scores further; do
        python3 "$script.py"
    done
fi
