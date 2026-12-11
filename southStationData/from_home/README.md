# South Station files from home (2026-12-11)

## Data (copies of home:C:\Users\Alan\TetherWork\backend-ba2\work\full_v2)
| file here | source |
|---|---|
| backend-ba2_full_v2/fe_joint/fwd_dense.tum | fe_joint/fwd_dense.tum (316,669 poses, 20 Hz, 32.6 MB) |
| backend-ba2_full_v2/fe_joint/meta.json | fe_joint/meta.json (time base t_first 1794891739.9426045, calibration, code 88d4e6f) |
| backend-ba2_full_v2/ba_joint/traj_ba.tum | ba_joint/traj_ba.tum (316,669 poses, 32.6 MB) |

The gt_v1 manifest (home:C:\Users\Alan\TetherWork\_rigsolve-shared\ground_truth\southstation\gt_v1\manifest.json)
names these two .tum files as its inits: init_b = fwd_dense.tum, init_a = traj_ba.tum. It also records
`frame: "GT cloud frame; pose = T_W_I (IMU body -> GT)"` and `code_commit: a5ab2a85`.

Checked: `fe_row` in gt_keyframes.csv is a **0-based row index into fwd_dense.tum**. On every 500th keyframe (32
checked), the row's timestamp equals the keyframe's t, with 0 mismatches. For example, kf 0 has t 1794891741.142604589 and
fe_row 20, and fwd_dense row 20 (0-based) is 1794891741.142604589.

## RigSolve code (E:\GitClones\RigSolve, paths kept under rigsolve_code/)
| file | branch / commit | notes |
|---|---|---|
| tools/colour/colourise.py | origin/lane/colour 458d3fe | **The colouriser.** `level()`: roll levelled to gravity, keeping the camera heading. `pose_pitch()`: reads XMP PosePitchDegrees. `T_I_C()`: camera = T_I_L @ T_L_C. The per-photo camera pose is built inline in `main()`: `R = level(Rw @ TIC[:3,:3]) @ Rot.from_euler('x', pose_pitch(photo), degrees=True)`, and the position is `pw + Rw @ TIC[:3,3]`, with Rw / pw the trajectory slerp / interp at the photo's lidar time + dt. |
| tools/colour/offset_sweep.py | origin/lane/colour 458d3fe | uses PosePitchDegrees (time-offset sweep) |
| tools/colour/HANDOFF_colour.md | origin/lane/colour 458d3fe | the colour lane's handoff (mentions PosePitchDegrees) |
| tools/colour/run_colour.cmd | origin/lane/colour 458d3fe | how it was run, including which calib json |
| src/rigsolve/io.py | origin/lane/colour 458d3fe | `io.R_I_L()` / `io.T_IL`, used by `T_I_C()` (colourise.py imports it from a rigsolve-clean2 checkout) |
| tools/gopro_unlevel.py | lane/generic-solve 2799809 (same blob b0d21e7 on 12 branches) | also uses PosePitchDegrees |
| tools/ortho/poses.py | lane/soffit-relief c272932 (same blob 74a7766 on 4 branches) | also uses PosePitchDegrees |
| rig/calib/gopro_check.py | lane/backend-ba2 (same blob 49d402c on every branch that has it; not on main) | projects cloud points into an equirect GoPro image. It does **not** use the levelling helper: no level() and no PosePitchDegrees |
| rig/calib/results/gopro-lidar-calib.json | main fa0023a | the calib in the repo |
| E_RigSolveData_calib/gopro-lidar-calib.json | home:E:\RigSolveData\calib\gopro-lidar-calib.json | **the calib run_colour.cmd actually uses**; differs from the repo copy |
| tools/gt/make_gt.py | a5ab2a8 | writes gt_keyframes.csv, gt_traj.tum (t, xyz, quat of the valid keyframes, no extra offset) and manifest.json (frame = T_W_I) |
| tools/gt/validate_gt.py | a5ab2a8 | reads gt_traj.tum |

Not in git, so not copied, but these also use PosePitchDegrees on home:
- rigsolve/sites/ihp/rigsolve-colour/code/colourise.py, offset_sweep.py (the working copies run_colour.cmd calls)
- rigsolve/sites/everett/everett-photos/psviewer_ea680c6/ (the original PSViewer gopro_colorize_gpu.py,
  gopro_refine_orientation.py, tag_sightings.py, core.py)

All paths are under C:\Users\Alan\TetherWork.
