#!/bin/bash
# Runs every study in order. Set PY to choose the interpreter.
set -e
cd "$(dirname "$0")"; PY=${PY:-python3}; CASES="square hexagonal dome vault bridge"
$PY src/test_solvers.py
for c in $CASES; do $PY src/uniform_benchmark.py $c; done
$PY src/uniform_benchmark.py merge
$PY src/uniform_statistics.py
$PY src/small_instance.py
$PY src/uniform_design.py
for c in $CASES; do $PY src/reference_designs.py $c; $PY src/restart_study.py $c; $PY src/uniform_start.py $c; $PY src/engineering_checks.py $c; $PY src/engagement_sweep.py $c; for v in 0 1 2 3 4 5; do $PY src/robustness.py $c $v; done; done
$PY src/engineering_checks.py bridge2
$PY src/bridge_mechanism.py
$PY src/mass_effect.py
for c in $CASES; do for m in exact exact_kick decode decode_kick decode_multi block block_kick single single_reduced; do $PY src/move_limit.py $c 1 $m; $PY src/move_limit.py $c 3 $m; [ $m = single ] || $PY src/move_limit.py $c 1 $m uniform; done; done
$PY src/move_summary.py
$PY src/fixed_point.py
$PY src/energy_shares.py
$PY src/opensees_check.py linear
$PY src/opensees_check.py nonlinear bridge
