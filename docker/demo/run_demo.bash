#!/usr/bin/env bash
# README "Run Pybullet Simulation" without --GUI: generate the acados code, simulate, evaluate.
# DEMO_RUNS (default 2): the simulation is in lock step, the second run checks that it repeats.
# STRICT=1: the exit code covers all criteria; by default it leaves out the two final errors (see evaluate.py).
set -eo pipefail
source /opt/ros/humble/setup.bash
source /home/osrr/sm2ith_ws/install/setup.bash
# the setup files put their folders first; robotpkg must stay ahead of the pip casadi
export PYTHONPATH=/home/osrr/shim:/opt/openrobots/lib/python3.10/site-packages:$PYTHONPATH
export LD_LIBRARY_PATH=/opt/acados/lib:/opt/openrobots/lib:$LD_LIBRARY_PATH

OUT="${DEMO_OUT:-$(mktemp -d)}"
CONFIG="${WORKSPACE}/sm2ith_bmpc/sm2ith_run/config/simulation_stretch.yaml"
RUNS="${DEMO_RUNS:-2}"

echo "[demo] generating the acados solvers (log: ${OUT}/generate.log)"
cd "${WORKSPACE}/sm2ith_bmpc/sm2ith_control/scripts"
python3 generate_acados_code.py -c "${CONFIG}" > "${OUT}/generate.log" 2>&1 || { tail -30 "${OUT}/generate.log"; exit 1; }

folders=()
for i in $(seq 1 "${RUNS}"); do
    echo "[demo] simulation ${i}/${RUNS}"
    mkdir -p "${OUT}/run${i}"
    python3 "${WORKSPACE}/docker/demo/run_sim.py" --config "${CONFIG}" --out "${OUT}/run${i}" \
        > "${OUT}/run${i}/console.log" 2>&1 || tail -20 "${OUT}/run${i}/console.log"
    folders+=("${OUT}/run${i}")
done
python3 "${WORKSPACE}/docker/demo/evaluate.py" "${folders[@]}"
