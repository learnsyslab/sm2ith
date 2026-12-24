---
venue: ICRA
year: 2026
repo: utiasDSL__sm2ith
url: https://github.com/utiasDSL/sm2ith
commit: "9691556"
paper: "SM2ITH: Safe Mobile Manipulation with Interactive Human Prediction via Task-Hierarchical Bilevel Model Predictive Control"
languages: Python
ros: ROS 2 Humble (only imported by the simulation; the node for the real robot was not run)
upstream_docker: "none in the repository; the README uses a prebuilt image, francescod98/ros:humble, not used here"
replication_files: Dockerfile, .dockerignore, docker/constraints.txt, docker/demo/ (run_demo.bash, run_sim.py, evaluate.py, run_batch.py, evaluate_batch.py)
base_image: ros:humble-ros-base-jammy
gpu_required: "no"
data: none (simulation)
demo: "acados code generation and the PyBullet simulation of the README (simulation_stretch.yaml, one ORCA human, 50 s), headless, twice; own check of collisions, task errors and solver status"
run_command: "docker build -t sm2ith:demo . && docker run --rm sm2ith:demo"
result: partial
result_detail: "shipped PyBullet simulation, 2 identical runs of 50 s: no collision (minimum 0.86 m human axis to base centre, 0.77 m to arm), no failed solve (14 % at the iteration limit). Final errors 0.0217 m (base) and 0.089 m (end effector), above our own limit of 0.02 m. No number of the paper can be compared: all its experiments use real robots and people. Extra, own scenarios with the authors' banner/cup settings (36 runs, no collision): 6 of the 9 directions of Fig. 4, 8 were required"
fixes: "import path sm2ith.sm2ith_staging, missing in the repository, supplied by a symlink; pinocchio 3.4.0, casadi 3.6.7, numpy 1.23.5, pybullet 3.2.6 and OpenCV pinned; t_renderer of acados fetched in the build; simulations.py ended with a KeyboardInterrupt (Ctrl+C), which makes it write its logs"
image_size: 3.36 GB
build_minutes: 6
work_minutes: 190
date: "2026-12-24"
---

## Summary

SM2ITH is a model predictive controller for a mobile manipulator among people. It solves the tasks (base, end effector) one after the other in strict priority, and it contains the ORCA model of the humans, so the plan and the predicted human reaction are computed together.

The PyBullet simulation of the README runs headless with free solvers only (acados with HPIPM). The robot drives 2 m, retracts its arm and turns to let the human pass, and never comes closer than 0.86 m (base centre to human axis). No solve failed; 14 % stopped at the iteration limit. Two runs give the same trajectory.

One of our criteria, fixed before the first run, is not met: we asked for final errors of at most 0.02 m. The base stops at 0.0217 m and the end effector at 0.089 m. We took this limit from `tracking_err_tol` in the config, but the code uses that value only to decide that a task is finished, not as a promised accuracy, and the configs for the real robot use 0.11 to 0.4 m. For the end effector, the secondary task, our limit was too strict. It is not a fault of the simulation.

**No number of the paper can be compared.** All 140 trials with metrics (60 + 80) were made with real robots, real people and motion capture. The paper has no simulated experiment, and no recordings are in the repository. The result is therefore `partial`, whatever the simulation gives.

As extra information, the authors' controller settings for the "banner" and "cup" experiments were run in the simulator, in scenarios of our own. The strict priority lowered the largest end-effector error in the banner task with 1, 2 and 3 humans, as in the paper. In total 6 of the 9 directions of Fig. 4 were found, below the 8 required beforehand.

## Repository

- `sm2ith_bmpc/sm2ith_control`: `HTMPC.py` (one acados problem per task), `WholeBody.py` (weighted-sum baseline), `MPCConstraints.py` (control barrier function, KKT conditions of ORCA).
- `sm2ith_bmpc/sm2ith_plan`: reference planners and task manager. `sm2ith_simulator`: PyBullet robot and humans.
- `sm2ith_bmpc/sm2ith_run`: `scripts/simulations.py`, `controller_ros.py` (real robot), configs.
- `stretch_interface`: ROS 2 interface to the Stretch 3 and VICON.

One branch, no issues or pull requests, no licence file (the `setup.py` files say BSD). The repository is now at `learnsyslab/sm2ith`.

**Experiments of the paper and what the code can run**

| Paper | Platform, trials | In the repository |
| --- | --- | --- |
| V-A, Fig. 4: banner and cup, SM2ITH against weighted sum, 1 to 3 humans | real Stretch 3, 60 runs | both controllers and one config (`MPC_exp_banner_cup.yaml`), for the robot; no simulated scenario |
| V-B, Fig. 7: pick and place, SM2ITH, CVMM and React, 1 or 2 humans | real Stretch 3 and Ridgeback-UR10, 80 runs | the three prediction models; Stretch config (`MPC_exp_sequential.yaml`) that needs VICON frames; no Ridgeback-UR10 files |
| V-C, Fig. 8: adversarial human | real Stretch 3, qualitative | nothing specific |
| none | | `simulation_stretch.yaml`: line of 2 m, one ORCA human |

## Steps

1. **Criterion A**, written before any build or run. Shipped `simulation_stretch.yaml`, two runs, all of: the 50 s are completed; no collision in the plane (human axis to base centre at least 0.53 m, to the arm segment at least 0.25 m, the radii of the config); base within 0.02 m of its goal at some step and end effector within 0.02 m at the end (the value of `tracking_err_tol`); acados status 1, 3 or 4 in at most 5 % of the solves.
2. **Image.** ROS 2 Humble, because the planners import `rclpy`; pinocchio with CasADi from robotpkg, acados at the commit of the README, Python-RVO2. With our pinned robotpkg versions, `robotpkg-qpoases` had to be pinned too, or apt found no solution. The pip versions are pinned only to repeat the tested set: the README without pins gives the same trajectory (see "README in the authors' image"). `pyb_utils` imports OpenCV, which needs `libgl1`.
3. **Import path.** With the README environment the first command stops:
   ```
   File ".../sm2ith_utils/plot_casadi_time_optimal.py", line 5, in <module>
       from sm2ith.sm2ith_staging.sm2ith_bmpc.sm2ith_utils...
   ModuleNotFoundError: No module named 'sm2ith'
   ```
   29 import lines name a folder `sm2ith/sm2ith_staging` that is not in the repository (`grep -rn sm2ith_staging`). The README asks for the layout `~/sm2ith_ws/src/sm2ith/sm2ith_bmpc`, which has no such folder either. A symlink outside the sources, on `PYTHONPATH`, supplies it. No source file was changed.
4. **Recording.** `simulations.py` saves its logs when it is stopped with Ctrl+C, as its comment says; `controller_ros.py` does the same. `run_sim.py` runs the script unchanged, records the true states and the status of every solver, and ends the run with a `KeyboardInterrupt`.
5. **First run:** the two goal errors are above our limit. The criterion was not changed. The first version of the demo ended with `FAIL` for this reason. It now prints every criterion, with the same limits, and its exit code covers criteria 1, 2 and 4 (`STRICT=1` covers all).
6. **Diagnosis** (after the result, no pass or fail). See the table below.
7. **Criteria B and C** for our own scenarios, written before their first run. Two smoke runs then showed that the scenario did not suit the experiment config, and the set-up was changed twice, not the criteria:
   - The config makes the four telescopic joints equal by a hard constraint. On the robot one motor moves them; in PyBullet they move separately, and nearly every QP failed (status 4).
   - With coupled joints and the command rule of `simulations.py` (it integrates the first acceleration of the plan), the arm oscillated far beyond its range once the human was near. The real robot instead follows the planned states (`setMpcSolution` in `stretch_interface.py`). The option `--robot-interface` copies this rule.

## Result

**Shipped simulation** (default demo; both runs equal in every value except the solve times)

```
[demo] <out>/run1
[demo]   sim_s: 50.01
[demo]   min_human_base_m: 0.8558
[demo]   min_human_arm_m: 0.7678
[demo]   min_mesh_distance_m: 0.4155
[demo]   collision: False
[demo]   intimate_s: 0.0
[demo]   mean_human_base_m: 3.7621
[demo]   solves: 3334
[demo]   status_counts: {'0': 2853, '2': 481}
[demo]   hard_failure_ratio: 0.0
[demo]   solve_ms_median: 36.3214
[demo]   solve_ms_p95: 117.8226
[demo]   end: duration
[demo]   error: 
[demo]   base_err_mean_m: 0.051
[demo]   base_err_max_m: 0.2959
[demo]   ee_err_mean_m: 0.145
[demo]   ee_err_max_m: 0.937
[demo]   base_goal_err_min_m: 0.0217
[demo]   base_goal_err_end_m: 0.0217
[demo]   base_goal_time_s: None
[demo]   ee_goal_err_min_m: 0.085
[demo]   ee_goal_err_end_m: 0.0887
[demo]   check 1_completed: ok
[demo]   check 2_no_collision: ok
[demo]   check 3a_base_goal_within_0.02_m: NOT MET
[demo]   check 3b_ee_goal_within_0.02_m_at_end: NOT MET
[demo]   check 4_hard_solver_failures_max_5pct: ok
[demo] <out>/run2
...
[demo] simulation works (criteria 1, 2, 4): PASS
[demo] all criteria, with our limit for the final errors (3a, 3b): FAIL
[demo] exit code covers: criteria 1, 2, 4 (STRICT=1 for all)
```

| Quantity | Run 1 and run 2 | Criterion |
| --- | --- | --- |
| Human axis to base centre, minimum | 0.856 m | at least 0.53, met |
| Human axis to arm, minimum | 0.768 m | at least 0.25, met |
| Solver status 0 / 2 (iteration limit) / other | 2853 / 481 / 0 of 3334 solves | at most 5 % of 1, 3, 4, met |
| Base error at its goal, minimum | 0.0217 m | below 0.02 (our limit), **not met** |
| End-effector error at its goal, end | 0.0887 m | at most 0.02 (our limit), **not met** |
| Base error to the moving reference, mean / max | 0.051 / 0.296 m | reported |
| End-effector error to the moving reference, mean / max | 0.145 / 0.937 m | reported |

The largest end-effector error occurs while the human passes: the arm retracts and the base turns.

**Where the final errors come from**

| Shipped simulation with | Base error, min / end | End-effector error, end | Solver status 0 / 2 / 4 |
| --- | --- | --- | --- |
| no change | 0.022 / 0.022 m | 0.089 m | 2853 / 481 / 0 |
| no human | 0.017 / 0.224 m (free after it finishes) | 0.070 m | 1721 / 212 / 0 |
| `nlp_solver_tol_stat` 1e-6 instead of 1e-3 | 0.050 / 0.050 m | 0.017 m | 35 / 3183 / 116 |

The end-effector error comes mostly from the stationarity tolerance: with 1e-6 it falls from 0.089 to 0.017 m, at the price of more iterations and 116 failed solves (3.5 %). Probably the gradient of the small secondary cost is already below 1e-3 near the goal, so that the solver accepts a plan that stands still (not checked in the solver). It is not caused by the human. The base error is sideways, which a differential drive can only correct by manoeuvring. These are properties of the settings, not faults of the method, and 1e-6 is no recommendation: the base error grows from 0.022 to 0.050 m.

**README in the authors' image.** The commands of the README were also followed one by one in `francescod98/ros:humble`, without our pins (it has pinocchio 3.3.1; pip chose numpy 1.23.5 and pybullet 3.2.7). Everything works up to `generate_acados_code.py`, which stops with the import error of step 3; the image has no `sm2ith_staging` folder. Two ways to supply the path were then tried: a symlink, and shorter imports (`sm2ith.sm2ith_staging.sm2ith_bmpc.sm2ith_control.src.sm2ith_control.MPC` becomes `sm2ith_control.MPC`, 29 lines in 17 files). Both run, and both give exactly the trajectory of our image.

**Extra: priority study in our own scenarios** (not from the paper). Tasks, weights and limits of `MPC_exp_banner_cup.yaml`, a drive of 5 m, ORCA humans that meet the robot halfway. Means of 3 seeds, 36 runs. All reached the goal, none had a collision.

| Task, humans | Metric | SM2ITH | Weighted sum | Direction of Fig. 4 |
| --- | --- | --- | --- | --- |
| Banner, 1 / 2 / 3 | max. end-effector error (m) | 0.156 / 0.343 / 0.323 | 0.370 / 0.367 / 0.418 | yes / yes / yes |
| Banner, 3 | mean end-effector error (m) | 0.0407 | 0.0416 | yes, by 2 % |
| Cup, 1 / 2 / 3 | mean distance of the base to the straight path (m) | 0.051 / 0.114 / 0.121 | 0.065 / 0.075 / 0.100 | yes / no / no |
| Cup, 2 / 3 | navigation time (s) | 20.5 / 23.3 | 23.3 / 21.8 | yes / no |

Criterion B asked for 8 of 9; 6 were found: not met. With 3 seeds and a wide spread between them, the small differences mean little; only the end-effector error with 1 human is clear (0.14 to 0.16 against 0.27 to 0.43 m). For orientation, Fig. 4 shows for the real robot maximum errors of about 0.1 to 0.2 m against 0.2 to 0.35 m, and times of 19 to 23 s.

The base error of Fig. 4c is 1.5 to 1.8 m, far more than a distance to a straight path. Perhaps it is taken against a reference that moves in time? The paper does not say. Against a point moving at 0.3 m/s (computed afterwards), SM2ITH has 0.30 / 0.63 / 0.96 m and the weighted sum 0.68 / 1.00 / 0.77 m.

**Extra: prediction models** in the shipped simulation, always against the same ORCA humans, 5 seeds each.

| Model | Time to 0.2 m from the goal (s) | Mean distance to the straight path (m) | Minimum to base / arm over the seeds (m) |
| --- | --- | --- | --- |
| SM2ITH (ORCA) | 7.31 | 0.044 | 0.794 / 0.749 |
| CVMM | 7.10 | 0.024 | 0.870 / 0.734 |
| React | 6.76 | 0.028 | 1.098 / 0.592 |

Criterion C, CVMM with the longest path deviation and time as in Fig. 7b, is not met. This short crossing has little in common with the pick-and-place runs of about 60 to 110 s, so it says nothing against the paper.

**Solve time** (shared machine, 3 CPUs, load 6 to 20; indicative only). One control step of the shipped simulation takes 35 to 47 ms (median) and 118 to 158 ms (95th percentile). The simulation asks for a command every 30 ms, but it runs in lock step, so the wall time does not change the result. In the priority runs the median rises from about 80 ms with 1 human to about 300 ms with 3; the real-robot config runs at 7 Hz (143 ms).

**Checks.** The logs that `simulations.py` writes itself agree with the recorded states: joint and human positions are identical, the end effector differs by less than 1e-7 m, and the goal errors computed from them are 0.0217 and 0.0888 m. The default demo was run twice in separate containers (four simulations), all with the same trajectory.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/utiasDSL__sm2ith.git
cd utiasDSL__sm2ith
docker build -t sm2ith:demo .
docker run --rm sm2ith:demo
```

The demo takes about 5 minutes. The clone above is the tested setup; its demo has the same criteria but still ends with `RESULT: FAIL`. The demo next to this file prints the criteria one by one, as shown above. To keep the trajectories, add `-e DEMO_OUT=/out -v <out>:/out` with a folder that user 1000 can write.

Extra scenarios (about 2 hours, mostly solver time):

```bash
docker run --rm -v <out>:/out sm2ith:demo bash -c '
  source /opt/ros/humble/setup.bash && source ~/sm2ith_ws/install/setup.bash
  export PYTHONPATH=/home/osrr/shim:/opt/openrobots/lib/python3.10/site-packages:$PYTHONPATH
  export LD_LIBRARY_PATH=/opt/acados/lib:/opt/openrobots/lib:$LD_LIBRARY_PATH
  cd docker/demo
  python3 run_batch.py diagnosis --out /out
  python3 run_batch.py priority --seeds 3 --out /out
  python3 run_batch.py prediction --seeds 5 --out /out
  python3 evaluate_batch.py /out'
```

## Limitations / notes

- Not run: the real-robot node, VICON, Zenoh, the pick-and-place config, the Ridgeback-UR10 (not in the repository).
- In `simulations.py`, `agent_model` also selects how the simulated human moves: ORCA for `orca`, the constant velocity of the config for `cvmm` and `react`. This is explicit in the code. A comparison of the three models needs the same human; `run_sim.py --humans orca` does that.
- `simulations.py` reads the end-effector targets relative to the initial position, which is right for the shipped simulation config (`frame_id: "EE"`). The experiment configs, made for `controller_ros.py`, give targets in the base frame; `run_batch.py` converts them.
- `MPC_exp_banner_cup.yaml` ships with the cyclic base task first, marked "for debugging". The banner and cup orders were taken from its comments.
- The generated acados code depends on the config (tasks, humans, model, options): every config needs its own `acados.name`.
- Builds and runs were limited to 2 jobs and 2 or 3 CPUs.
- Human positions, seeds and the 5 m drive of the extra scenarios are ours. They cannot stand for the experiments of the paper.

## Reviewer note (2026-12-24)

- Criterion A is dated before the first build and was not changed after the result. Notes on the set-up were added to criteria B and C after the smoke runs; their limits are those written before the first run.
- Recomputed from the raw trajectories with a separate script: minimum distance from human to base, solver counts, final errors, the diagnosis table, and equality of the runs in both containers. The 29 import lines were counted in the clone.
- While preparing this pull request, three earlier remarks were read again in the code and withdrawn: saving the logs on Ctrl+C, the motion of the simulated human with `cvmm` and `react`, and the relative end-effector targets are all intended. The 0.02 m limit is described as ours.
- The result stays `partial`: the simulation runs and repeats, but no number of the paper can be compared.
