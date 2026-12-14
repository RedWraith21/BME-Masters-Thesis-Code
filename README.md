# Disc Golf Drive Analysis: Pipeline Code

Code for a master's thesis on analyzing disc golf backhand drives with OpenCap markerless motion
capture: key frame detection (reach back, plant step, power pocket, release), the metrics measured
at each key frame, and their validation against manual annotation and Vicon marker-based capture.

Snapshot of 2026-12-01, plus the key frame agreement and QA flag scripts (section 9). It holds the
Python source, the configuration files the scripts read, and the two scratchpad folders the
working scripts import. Results, data, videos and OpenCap's own model and setup files are not
included (see Requirements for opencap-core).

## Layout

The folder structure is the one the scripts ran in, so their imports work unchanged:

```
work/                 the working folder (core pipeline at the top level, Vicon work in vicon/)
scratchpad/ikvm/      the hand-marked video reference (Throwers 9 and 12; imported by candidates/ and despike/)
scratchpad/checks/    plan_checks.py (imported by vicon/rescale/verdicts.py and exclude_t6/)
```

**Paths.** Many scripts add absolute paths to `sys.path`, such as `/path/to/project/work` and
`/path/to/project/scratchpad/ikvm`, and the config JSONs hold absolute data paths. Every one
starts with the placeholder `/path/to/project`; to run on another computer, replace it with
your own folder, for example:

```
grep -rl "/path/to/project" . | xargs sed -i "s|/path/to/project|$PWD|g"
```

The core pipeline (section 1) imports only its own neighbors and needs no edits.

**Participant IDs.** Throwers are identified only as T1 to T13 (Thrower 1 to Thrower 13), and
the code expects data folders and OpenCap files named the same way (e.g. `T9/T9_Drive6.trc`).
T9 and T12 are two sessions of one participant, recorded on different days. Throwers 3 and 6
are the two throwers also recorded with Vicon.

**Heights.** `vicon/armlen/session_lengths.py`, `hold_test.py` and `no_ik_test.py` hold each
thrower's height (from OpenCap's sessionMetadata), keyed by thrower ID.

## Requirements

- Python 3.13 with numpy 2.5, scipy 1.18, openpyxl 3.1, matplotlib 3.11, opencv-python
  (cv2, investigation scripts only), pytest.
- LibreOffice, to recalculate the workbooks' formulas.
- OpenSim 4.5 GUI (Windows) for the Vicon scaling and IK and the candidate runs. The setup
  scripts write `run_opensim.py`, which is run from the GUI's scripting window.
- [opencap-core](https://github.com/stanfordnmbl/opencap-core) (Apache License 2.0), tested at
  commit `e5d29f12`. It is not included here. `vicon/opensim_setup.py` reads five of its files
  from `opensimPipeline/`, and the candidate and shoulder setup scripts take the checkout as their
  `OPENCAP_CORE` argument:

  | File | Folder in opencap-core |
  |---|---|
  | `LaiUhlrich2022.osim` | `opensimPipeline/Models/` |
  | `LaiUhlrich2022_markers_mocap.xml` | `opensimPipeline/Models/` |
  | `Setup_scaling_LaiUhlrich2022.xml` | `opensimPipeline/Scaling/` |
  | `Setup_IK.xml` | `opensimPipeline/IK/` |
  | `Setup_IK_Mocap.xml` | `opensimPipeline/IK/` |

  Clone it next to this repository's folder, or set the `OPENCAP_CORE` environment variable to
  your checkout:

  ```
  git clone https://github.com/stanfordnmbl/opencap-core
  git -C opencap-core checkout e5d29f12
  ```

## Run order (base OpenCap, thesis scope)

Each thrower folder in `DATA_DIR` holds OpenCap's `<CODE>_Drive<n>.trc`/`.mot` and the
session's `LaiUhlrich2022_scaled.osim`. The commands below use `python3 -I` (isolated mode, so
only the script's own folder is on the import path); plain `python3` works too.

1. Metrics for every drive:
   `python3 -I metrics_export_analyze.py DATA_DIR all_trials.pkl`
2. Metrics of Interest workbook:
   `python3 -I metrics_export_build.py all_trials.pkl Metrics_of_Interest_Results.xlsx`,
   then recalculate it in LibreOffice.
3. Tests: `python3 -m pytest test_throw_metrics.py` (89 tests) and, in `vicon/`,
   `python3 -m pytest test_compare.py test_qa.py` (17 tests; one needs opencap-core and is
   skipped without it). All pass on this snapshot.
4. Vicon validation:
   1. `vicon/opensim_setup.py` writes the OpenSim folder (scaling and IK of the Vicon trials).
   2. Run `run_opensim.py` in the OpenSim GUI.
   3. `vicon/qa.py` checks the Vicon trials and their match to the OpenCap drives.
   4. `vicon/rescale/` refits the Vicon torso and pelvis scales (`rescale_fit.py`,
      `make_test.py`, OpenSim, `evaluate.py`). The final factors are in `fit_*_final.json`.
   5. `python3 -I vicon/comparison_run.py vicon/comparison_config_<...>.json results.json`
      runs the comparison for each config.
   6. `vicon/comparison_build.py` writes the comparison workbook, and `vicon/verify_workbook.py`
      checks it after recalculation.
5. Accuracy:
   `python3 vicon/accuracy/accuracy_verdicts.py comparison_results_both_rescale.json base_accuracy.json`,
   then `python3 vicon/accuracy/band_options.py base_accuracy.json`.
6. Key frame timing agreement against the manual annotations, from the annotation workbook
   (sheet "Manual vs Pipeline Times", rows labeled `<CODE> Drive <n>`), in `work/keyframe_agreement/`:
   `python3 -I agree.py WORKBOOK.xlsx [session|person] > agreement.json`,
   `python3 -I pooled.py WORKBOOK.xlsx` and `python3 -I groups.py WORKBOOK.xlsx`.
7. QA flag counts over the valid drives: `python3 -I qa_flag_counts.py DATA_DIR`.

Run the commands from `work/` (step 6 from `work/keyframe_agreement/`). Each script's docstring
gives its exact usage and options.

## File index


### 1. Core pipeline: OpenCap to key frames, metrics and workbook

In thesis scope.

| File | Purpose |
|---|---|
| `work/folder_run.py` | Key frames, pull onset, QA flags and diagnostics for one data folder with the current code. |
| `work/ik_model.py` | Forward kinematics of an OpenSim model (.osim) driven by an inverse-kinematics .mot: the world position and orientation of every body, joint center and model marker at every frame. Used to measure angles on the OpenCap skeleton (see ANGLE SOURCE in throw_metrics.py). |
| `work/metrics_export_analyze.py` | Run the current pipeline on every valid trial and save what the metrics workbook needs. Every angle is measured on the OpenCap IK skeleton: each thrower folder holds its session's scaled model (MODEL_FILE) next to the .trc/.mot files. |
| `work/metrics_export_build.py` | Build the metrics workbook (master averages, key frame metrics and raw data per thrower). |
| `work/outlier_rule_check.py` | Check the outlier highlight rule by evaluating it in LibreOffice on a test copy. |
| `work/test_throw_metrics.py` | Tests for throw_events (key-frame detection) and throw_metrics (metric definitions, sign conventions, QA, and the pipeline), on synthetic data. |
| `work/throw_events.py` | Key-frame detection for disc golf throws from OpenCap .trc marker data (plus, optionally, the .mot inverse-kinematics elbow angle for reach back). |
| `work/throw_metrics.py` | Metrics of Interest for disc golf drives, computed from OpenCap output: key frames and distances from the .trc markers; every angle, when the trial's .mot and scaled .osim are supplied, from the inverse-kinematics skeleton (see ELBOW FLEXION SOURCE and ANGLE SOURCE). |

### 2. Reports, plots and figures

In thesis scope.

| File | Purpose |
|---|---|
| `work/drive_report.py` | Single-page report for one drive: four metric cards and a power pocket quadrant map. |
| `work/make_synced_animation.py` | Animate a single-drive chart above the drive's skeleton video, with a yellow band that slides along the chart in step with the video. |
| `work/plot_elbow_flexion.py` | Plot one metric against time for every drive of one thrower, aligned on release. |
| `work/plot_sessions_mean_sd.py` | Plot the mean +-1 SD of one metric for two or more sessions on one chart, aligned on release. |
| `work/plot_single_drive.py` | Plot one metric against time for a single drive of one thrower, aligned on release. |
| `work/topdown_diagram.py` | Diagram of the Elbow-Shoulder Line to Shoulder Line Top-Down Angle (-180 to +180 scale): 0 = elbow straight in front, - = toward the trail (non-throwing) shoulder, + = away from it, +-180 = straight behind. |

### 3. Vicon validation: sync, QA, OpenSim setup, comparison

In thesis scope.

| File | Purpose |
|---|---|
| `work/vicon/t6_armswap_sync.json` | Time-sync results (lag s, RMS m, runner-up RMS) for ten of Thrower 6's drives from a sync check; kept as a record, not read by any script. |
| `work/vicon/c3d.py` | Minimal C3D reader (Intel float or integer files): header, parameters, 3D point data. |
| `work/vicon/compare.py` | Agreement between OpenCap and Vicon on one drive, at the same instants, with the same definitions. |
| `work/vicon/comparison_build.py` | Build the OpenCap vs Vicon comparison workbook. |
| `work/vicon/comparison_config.json` | First comparison config (4 of Thrower 3's drives); superseded by the configs below. |
| `work/vicon/comparison_config_t6_matched.json` | Drive list for comparison_run.py: Thrower 6's 15 drives, Vicon run on the matched scaling. |
| `work/vicon/comparison_config_t6_rescale.json` | Thrower 6's 15 drives, Vicon run on the rescaled model; the adopted comparison. |
| `work/vicon/comparison_config_t3.json` | Drive list for comparison_run.py: Thrower 3's 12 drives, Vicon run from the OpenSim folder of opensim_setup.py. |
| `work/vicon/comparison_config_t3_matched.json` | As above, Vicon run on the matched scaling (OpenSim Matched). |
| `work/vicon/comparison_config_t3_rescale.json` | As above, Vicon run on the rescaled model (OpenSim Rescale Test); the adopted comparison. |
| `work/vicon/comparison_run.py` | Run compare.py on every matched drive listed in a JSON config; write one results JSON. |
| `work/vicon/opensim_setup.py` | Write everything OpenSim needs to scale the LaiUhlrich2022 model to a Vicon (Plug-in Gait) static trial and run inverse kinematics on that thrower's Vicon drives, plus one check that reproduces OpenCap's own IK for a drive, then a script that runs it all inside the OpenSim GUI. |
| `work/vicon/qa.py` | Quality check of a thrower's Vicon trials and their match to the OpenCap drives. |
| `work/vicon/sync.py` | Time-align a Vicon trial with its OpenCap trial and map Vicon markers into OpenCap's frame. |
| `work/vicon/test_compare.py` | Tests for compare.py (run: python -m pytest test_compare.py). |
| `work/vicon/test_qa.py` | Tests for qa.py (run: python -m pytest test_qa.py). |
| `work/vicon/verify_workbook.py` | Check the recalculated comparison workbook against a direct computation from the results. |
| `work/vicon/vicon_exclusions.json` | Vicon marker frames dropped before the OpenSim conversion (opensim_setup.py --exclude), per drive and marker, with the rule in its _note. |

### 4. Vicon model rescale (used by the adopted 'both_rescale' comparison)

In thesis scope.

| File | Purpose |
|---|---|
| `scratchpad/checks/plan_checks.py` | Reliability diagnostics on the pooled OpenCap - Vicon differences (aligned frame), for the 25 rated metrics. |
| `work/vicon/rescale/bias_change.py` | Agreement (OpenCap - Vicon, aligned frame) before and after the Vicon rescale, per thrower, metric and key frame: bias, SD of differences, and the between-thrower bias gap. |
| `work/vicon/rescale/evaluate.py` | Check an OpenSim static scaling result: seed-marker errors in the solved static pose, pose, scale factors, and the anatomical checks of rescale_fit.checks. |
| `work/vicon/rescale/fit_T6_final.json` | rescale_fit.py result for Thrower 6, as above. |
| `work/vicon/rescale/fit_T3_final.json` | rescale_fit.py result for Thrower 3: marker errors and anatomical checks for the current and refitted scale factors. |
| `work/vicon/rescale/fk.py` | Forward kinematics of an OpenSim .osim model (CustomJoint, PinJoint, WeldJoint) from .mot coordinates: world pose of every body, and world positions of the model's markers. |
| `work/vicon/rescale/make_test.py` | OpenSim test folder for the refitted torso, pelvis and arm scale factors (static trial only). |
| `work/vicon/rescale/rescale_fit.py` | Refit Vicon torso and pelvis scale factors so the scaled model's markers match the static trial. |
| `work/vicon/rescale/verdicts.py` | Reliability labels for the OpenCap - Vicon differences, for one or more results files. |

### 5. Accuracy verdicts and band options

In thesis scope.

| File | Purpose |
|---|---|
| `work/vicon/accuracy/accuracy_verdicts.py` | Accuracy verdicts for base OpenCap (OpenCap's own IK) against Vicon, per metric. |
| `work/vicon/accuracy/band_options.py` | Verdict counts for base OpenCap under candidate accuracy bands (nothing adopted). Threshold options: verdict from the worse thrower; single throw from RMSE, session average from /offset/. |

### 6. Arm-model candidates, v1 to v4.5 (future work)

Outside thesis scope; nothing here is adopted.

| File | Purpose |
|---|---|
| `work/vicon/armlen/hold_test.py` | Test only (not adopted): drive-keypoint arm lengths with the standing hold left out. Rule (set before the results): a frame is a hold frame when the right wrist keypoint (12 Hz) moves slower than V m/s and sits at or above the right elbow keypoint (hand raised, not hanging at the side) |
| `work/vicon/armlen/length_check.py` | How well the Vicon rescaled model's arm reproduces the Vicon arm markers during the throws: per frame, experimental minus model distance for marker pairs spanning the upper arm and the forearm, at the Vicon IK pose, from reach back to release and within 0.05 s of each key frame. |
| `work/vicon/armlen/length_sources.py` | Candidate right-arm lengths (GH-elbow / elbow-wrist, mm) for Throwers 3 and 6 vs Vicon's model: height ratios (Winter: 0.186 H, 0.146 H); keypoints at the neutral scaling window; keypoint medians over every frame of every drive; and the drive-median split rescaled to Winter's total (0.332 H). |
| `work/vicon/armlen/make_armlen_test.py` | OpenSim test folder: OpenCap's scaling + IK recipe (as in make_shoulder_test.py) with the arm segments given fixed scale factors instead of OpenCap's humerus and radius measurements. |
| `work/vicon/armlen/make_configs.py` | Copies of the Throwers 3 and 6 comparison configs with OpenCap's .mot and scaled model taken from an OpenSim test folder. |
| `work/vicon/armlen/metrics_armlen.py` | Test only (not adopted): every pipeline metric with OpenCap's IK re-run in OpenSim 4.5 on models whose arm segments carry Vicon's scale factors, and on the unchanged-recipe replication, written as copies of the comparison results with the OpenCap values replaced. |
| `work/vicon/armlen/no_ik_report.py` | Report for no_ik_test.py: the current IK pipeline (workbook) next to the three no-IK variants, for the 25 rated metrics. The IK column is recomputed with the same functions from all_trials.pkl and comparison_results_both_rescale.json, and checked against the workbook's SDs. |
| `work/vicon/armlen/no_ik_test.py` | Test only (not adopted): every metric without inverse kinematics, with and without fixed arm segment lengths, against Vicon (Throwers 3 and 6) and under the two reliability rules. |
| `work/vicon/armlen/seglen_armlen.py` | Right upper-arm (GH-elbow) and forearm (elbow-wrist) joint-center lengths: OpenCap server model, OpenSim 4.5 replication, arm-length test, Vicon rescaled model. |
| `work/vicon/armlen/session_lengths.py` | Arm segment lengths per session from the drives (adopted 2026-11-30 as the length source for candidates 1 and 2) |
| `work/vicon/armlen/summarize.py` | Per metric and thrower: mean OpenCap - Vicon (aligned) difference for each results file. |
| `work/vicon/candidates/videoref_any.py` | The video reference (Throwers 9 and 12; ikvm/compare2.py) with any .mot folder and scaled-model path (shoulder-model FK handling installed). Key frames stay the marked instants. |
| `work/vicon/candidates/videoref_summary.py` | The video reference (Throwers 9 and 12): IK error (IK - reference) per variant for the arm angles, by key frame, and the paired change in /error/ against the unchanged recipe (positive = variant closer), with a 95% CI from resampling whole drives. |
| `work/vicon/candidates/videoref_variant.py` | The hand-marked video reference (Throwers 9 and 12; scratchpad ikvm/compare2.py) re-run with one variant's IK: the .mot and scaled model are taken from the candidate folder instead of OpenCap's. Key frames stay the marked instants. CAND_DIR overrides the .mot folder. |
| `work/vicon/candidates/arm_lengths.json` | Adopted right-arm segment lengths per thrower (session_lengths.py output), read by make_variants.py and check_models.py. |
| `work/vicon/candidates/check_models.py` | Scaled candidate models: arm joint-center lengths vs the adopted lengths, keypoint markers at the joint centers, and the base models vs OpenCap's own scaled models (Throwers 9 and 12). |
| `work/vicon/candidates/config_c1_w010_t6.json` | Comparison config for candidate `c1_w010`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c1_w010_t3.json` | Comparison config for candidate `c1_w010`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c1_w020_t6.json` | Comparison config for candidate `c1_w020`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c1_w020_t3.json` | Comparison config for candidate `c1_w020`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c1_w050_t6.json` | Comparison config for candidate `c1_w050`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c1_w050_t3.json` | Comparison config for candidate `c1_w050`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c2_kp_t6.json` | Comparison config for candidate `c2_kp`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c2_kp_t3.json` | Comparison config for candidate `c2_kp`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c3_combo_t6.json` | Comparison config for candidate `c3_combo`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c3_combo_t3.json` | Comparison config for candidate `c3_combo`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c3_t2_t6.json` | Comparison config for candidate `c3_t2`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c3_t2_t3.json` | Comparison config for candidate `c3_t2`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c4_e020_t6.json` | Comparison config for candidate `c4_e020`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c4_e020_t3.json` | Comparison config for candidate `c4_e020`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c4_e020_t2_t6.json` | Comparison config for candidate `c4_e020_t2`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c4_e020_t2_t3.json` | Comparison config for candidate `c4_e020_t2`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c4_e050_t6.json` | Comparison config for candidate `c4_e050`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c4_e050_t3.json` | Comparison config for candidate `c4_e050`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c4_e050_t2_t6.json` | Comparison config for candidate `c4_e050_t2`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c4_e050_t2_t3.json` | Comparison config for candidate `c4_e050_t2`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c5_e020_t2_t6.json` | Comparison config for candidate `c5_e020_t2`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c5_e020_t2_t3.json` | Comparison config for candidate `c5_e020_t2`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c5_e050_t2_t6.json` | Comparison config for candidate `c5_e050_t2`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_c5_e050_t2_t3.json` | Comparison config for candidate `c5_e050_t2`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v3_1_t6.json` | Comparison config for candidate `v3_1`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v3_1_t3.json` | Comparison config for candidate `v3_1`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v3_2_t6.json` | Comparison config for candidate `v3_2`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v3_2_t3.json` | Comparison config for candidate `v3_2`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v3_2_s50_t6.json` | Comparison config for candidate `v3_2_s50`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v3_2_s50_t3.json` | Comparison config for candidate `v3_2_s50`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v3_2_s70_t6.json` | Comparison config for candidate `v3_2_s70`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v3_2_s70_t3.json` | Comparison config for candidate `v3_2_s70`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v4_1_t6.json` | Comparison config for candidate `v4_1`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v4_1_t3.json` | Comparison config for candidate `v4_1`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v4_2_t6.json` | Comparison config for candidate `v4_2`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v4_2_t3.json` | Comparison config for candidate `v4_2`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v4_3_t6.json` | Comparison config for candidate `v4_3`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v4_3_t3.json` | Comparison config for candidate `v4_3`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v4_4_t6.json` | Comparison config for candidate `v4_4`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v4_4_t3.json` | Comparison config for candidate `v4_4`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v4_5_t6.json` | Comparison config for candidate `v4_5`, Thrower 6 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/config_v4_5_t3.json` | Comparison config for candidate `v4_5`, Thrower 3 (vicon_configs.py / make_hybrid4.py output). |
| `work/vicon/candidates/hybrid_sens.py` | Sensitivity of Combination v3.2 to its switch angle: hard switch at 50 and 70 deg (v3.2 uses 60). |
| `work/vicon/candidates/make_hybrid.py` | Combination v3.1 (test only): per-frame blend of two IK solutions on the same arm-scaled model. Folded arm: Combination v1 (c3_combo, elbow keypoint). Extended arm: Candidate 1 v1.1 (c1_w050, augmented arm markers x0.5, no keypoints) |
| `work/vicon/candidates/make_hybrid4.py` | Combination v4.x (test only): v3.2's hard switch (whole coordinate set from the folded-arm solution when the mean elbow flexion of the two solutions is >= 60 deg, else from the extended-arm solution) with new folded-arm solutions; both solutions on the same model. v4.1 option 1 sh_fold + sh_ext (shoulder model) v4.2 option 2 x0.2 fold_w020 + c1_w050 (standard arm-scaled model) v4.3 option 2 x0.1 fold_w010 + c1_w050 v4.4 1+2 x0.2 sh_fold_w020 + sh_ext v4.5 1+2 x0.1 sh_fold_w010 + sh_ext Writes the hybrid .mot files and Thrower 3 and 6 comparison configs. |
| `work/vicon/candidates/make_variants.py` | OpenSim test folder for the arm candidates (test only; nothing adopted). |
| `work/vicon/candidates/make_variants2.py` | Second round of arm candidates (test only; nothing adopted). IK setups only: every variant uses the arm-scaled models already made in OpenSim Candidates/scale_arm (make_variants.py) |
| `work/vicon/candidates/make_variants3.py` | Round 4 of the arm candidates (test only; nothing adopted): replacements for the folded-arm half of Combination v3.2, plus the extended-arm partner on the shoulder model. |
| `work/vicon/candidates/run_compare_any.py` | comparison_run.py with the shoulder-model FK handling installed (harmless for the standard model). |
| `work/vicon/candidates/shoulder_patch.py` | Shoulder-model handling for the pipeline's own FK (test copy, nothing edited on disk): scapula translations sh_t* are lengths, and the glenohumeral joint center stands in for acromial_*. Importing this module applies it to ik_model and, if it is importable, the ikvm fk module. |
| `work/vicon/candidates/versions.json` | Names and definitions of the arm-candidate versions (v0 to v4.5). |
| `work/vicon/candidates/vicon_configs.py` | Throwers 3 and 6 comparison configs for one candidate variant: OpenCap's .mot and scaled model from the candidate folder (CAND_DIR; scaled models always from OpenSim Candidates). |
| `work/vicon/collapse/flag_test.py` | Test only: can bone-length consistency flag the collapse frames without using Vicon? Per drive, keypoint upper-arm (RShoulder-RElbow) and forearm (RElbow-RWrist) lengths from the .trc, relative to that drive's median over the whole trial. A frame is flagged when either deviates by more than THR. |
| `work/vicon/despike/videoref_despike.py` | The video reference (Throwers 9 and 12; ikvm/compare2.py) with the elbow despike applied to the IK elbow coordinate (the reference frames stay the marked instants). VARIANT 'opencap' = OpenCap's own .mot and model; otherwise a candidate folder variant and its scaling. |
| `work/vicon/despike/despike.py` | Selective spike removal on the elbow flexion series (test only; not adopted). |
| `work/vicon/despike/report.py` | Despike test report: power-pocket changes in all 13 sessions; Throwers 3 and 6 against Vicon; both reliability rules (each version's own SDs over the 13 sessions where it exists). |
| `work/vicon/despike/run_all.py` | All 13 sessions, current pipeline (OpenCap's .mot and scaled model), with the elbow despike installed. Saves per-trial per_frame / plant_step and the despike flags. |
| `work/vicon/despike/run_compare.py` | comparison_run.py with the elbow despike installed. |
| `work/vicon/reach_fill/reach_fill.py` | Test only: gap-fill the shoulder-to-wrist reach across the pocket, then recompute elbow flexion from the reach and the segment lengths (law of cosines). Reach: OpenCap IK skeleton shoulder (GH) to wrist joint-center distance per frame. |
| `work/vicon/shoulder/analyze_shoulder.py` | Test only (not adopted): power-pocket elbow and reach with OpenCap's IK rerun on LaiUhlrich2022 (replication) and LaiUhlrich2022_shoulder, against OpenCap's original .mot and the rescaled Vicon IK. |
| `work/vicon/shoulder/compare_models.py` | Replication check: body scale factors and marker locations of a rebuilt scaled model vs the scaled model OpenCap produced. |
| `work/vicon/shoulder/make_shoulder_test.py` | OpenSim test folder: OpenCap's scaling + IK recipe, run on the existing augmented marker files, for the original LaiUhlrich2022 model (replication check) and LaiUhlrich2022_shoulder. |
| `work/vicon/shoulder/metrics_shoulder.py` | Test only (not adopted): every pipeline metric at every key frame with OpenCap's IK on LaiUhlrich2022_shoulder vs the current OpenCap IK, both against Vicon (rescaled run). |
| `work/vicon/smoothing/evaluate.py` | Summarize smooth_test.py: per method, OpenCap - Vicon (same method) and OpenCap - Vicon (unsmoothed at the instant), per thrower, plus s_w and s_b of the differences (one-way ANOVA, Bland & Altman 2007). |
| `work/vicon/smoothing/group_test.py` | Test only: effect of each smoothing method on every thrower's power-pocket elbow flexion (all_trials.pkl, current pipeline), and the two reliability rules with the OpenCap-Vicon differences of Throwers 3 and 6 (same method on both systems; peak windows +-6 frames here) |
| `work/vicon/smoothing/smooth_test.py` | Test only (not adopted): smoothing the elbow-flexion curve before taking the power-pocket value. |

### 7. Investigations and diagnostics (PP elbow, neutral landmarks, video reference)

Supporting analyses; not part of the run order.

| File | Purpose |
|---|---|
| `scratchpad/ikvm/camproj.py` | Project OpenCap .trc-frame 3D points (m) into a camera image (pixels of the portrait frame). |
| `scratchpad/ikvm/check.py` | Triangulate one image's marks (original px, both views): ray gap per point and segment lengths, as a consistency check on the marking. |
| `scratchpad/ikvm/check_proj.py` | Overlay the .trc's triangulated keypoints on a synced video frame and compare with the 2D keypoints OpenCap detected (pose pickle). |
| `scratchpad/ikvm/compare.py` | Compare the marker (.trc) and IK (.mot + scaled model) versions of each angle with a manual reference: joint centers marked by hand on both calibrated camera views at the key frames and triangulated. |
| `scratchpad/ikvm/compare2.py` | Marker (.trc) vs IK (.mot + scaled model) angles against a manual video reference, over every marked key frame. |
| `scratchpad/ikvm/composite.py` | Side-by-side Cam0 / Cam1 image per key frame (grid labels are original pixel coordinates). |
| `scratchpad/ikvm/fit_calib.py` | Which calibration goes with which synced view, and the .trc -> checkerboard transform, fitted on OpenCap's own 2D keypoints vs the .trc's triangulated keypoints. |
| `scratchpad/ikvm/fk.py` | Forward kinematics of an OpenSim .osim model (CustomJoint, PinJoint, WeldJoint) from .mot coordinates: world pose of every body, and world positions of the model's markers. |
| `scratchpad/ikvm/overlay.py` | Draw the marker (red) and IK (blue) shoulder line and upper arm on both camera views at one key frame, plus OpenCap's own 2D keypoints (white) for reference. |
| `scratchpad/ikvm/prep.py` | Per drive: match each synced view to its raw video, fit the .trc vertical shift on OpenCap's 2D keypoints, and write clean gridded key-frame images for manual marking (no overlays). |
| `scratchpad/ikvm/safe_pickle.py` | Load a pickle while allowing only numpy arrays and plain Python containers. |
| `scratchpad/ikvm/sides.py` | Coarse (50 px) positions of left/right limbs per crop, to label limbs before marking. |
| `scratchpad/ikvm/stats2.py` | Per-angle error summary of marker and IK angles against the video reference. Paired difference = /marker error/ - /IK error/ (positive favors IK); its 95% CI comes from a bootstrap that resamples whole drives, since the key frames of one drive share a recording. |
| `scratchpad/ikvm/zoom.py` | Upper-body zoom of a composite: Cam0 / Cam1 crops above a given original y, upscaled. |
| `work/vicon/elbow_pp/t9_t12/jc_vs_kp_t9_t12.py` | Throwers 9 and 12 (no Vicon), power pocket: OpenCap model elbow vs OpenCap's own triangulated keypoints, and both vs the manual video reference; projected model and keypoint elbows in both views. |
| `work/vicon/elbow_pp/t9_t12/montage_t9_t12.py` | Elbow-region tiles at the power pocket for the drives of Throwers 9 and 12, Cam0 / Cam1, from the clean key-frame crops (ikvm/digit*). cyan = OpenCap triangulated elbow keypoint (.trc RElbow), red = OpenCap model elbow joint center (IK), magenta = manual elbow mark. |
| `work/vicon/elbow_pp/t9_t12/swap_parts.py` | Power pocket: split (model skeleton angle - keypoint angle) into the parts from swapping each keypoint for the model joint center in turn (elbow, then shoulder, then wrist). |
| `work/vicon/elbow_pp/camproj.py` | Project OpenCap .trc-frame 3D points (m) into a camera image (pixels of the portrait frame). |
| `work/vicon/elbow_pp/decompose.py` | Power-pocket elbow flexion, OpenCap vs Vicon, split into its sources. |
| `work/vicon/elbow_pp/fix/arm_ik_test.py` | Test only (not adopted): re-solve the right-arm coordinates of OpenCap's IK at the power pocket with different arm targets, keeping pelvis, legs and lumbar from OpenCap's .mot. |
| `work/vicon/elbow_pp/fix/reach.py` | Test only: shoulder-to-wrist distance at the power pocket in each system (frame-free, so no sync error). Elbow flexion of a two-segment arm follows from this distance and the segment lengths. |
| `work/vicon/elbow_pp/fix/reach_unfiltered.py` | Test only: is the short OpenCap shoulder-wrist distance at the power pocket already in the unfiltered 2D keypoints? Re-triangulates RShoulder and RWrist from OpenCap's 2D detections (corrected calibration, no filtering) over PP +- 6 frames (0.1 s) and compares the minimum distance with OpenCap's filtered .trc keypoints and Vicon's RSHO to wrist-bar midpoint. |
| `work/vicon/elbow_pp/fix/seglen.py` | Right upper-arm (GH-elbow joint centers) and forearm (elbow-wrist joint centers) lengths of each scaled model, at the default pose (lengths do not depend on pose). |
| `work/vicon/elbow_pp/fixcal.py` | Corrected cameras: rotate one camera about its own center to make the two views consistent (fit on scene + marker matches). Returns [cam0, cam1] dicts like tri.cams(). |
| `work/vicon/elbow_pp/heads_face.py` | Add face-only mask boxes to overlay point files: per detected person, a box covering the eyes, nose, ears and mouth. e = eye-midpoint-to-nose distance (at least 0.15 x head-to-neck distance and 8 px): x from the outermost face keypoint - 1.2 e to the other + 1.2 e; y from the highest face keypoint - 1.4 e (eyebrows) to max(nose + 2.4 e (mouth), ear + 1.2 e (lobes)), each side padded 4 px. |
| `work/vicon/elbow_pp/heads_tight.py` | Add tight head boxes to overlay point files: per detected person, a box over the head only (nose, eyes, ears), from 1.5 d above the head center to 0.65 d below it (just above the chin), half-width max(0.75 d, 1.2 x keypoint spread / 2, 45 px); d = head center to neck distance (70 px when the neck is missing). |
| `work/vicon/elbow_pp/jc_vs_kp.py` | OpenCap at the power pocket: model joint centers vs OpenCap's own triangulated keypoints. |
| `work/vicon/elbow_pp/kp_match.py` | Line up each camera's OpenCap 2D keypoints (OutputPkl) with the drive's .trc keypoints. |
| `work/vicon/elbow_pp/overlay_points.py` | 2D points to draw on the power-pocket frames of one drive, per camera, plus head-mask boxes. |
| `work/vicon/elbow_pp/retri.py` | Power-pocket arm from OpenCap's own 2D keypoints: detection confidence, and the elbow angle re-triangulated with OpenCap's calibration and with the corrected one (Cam1 rotated 2.36 deg). |
| `work/vicon/elbow_pp/safe_pickle.py` | Load a pickle while allowing only numpy arrays and plain Python containers. |
| `work/vicon/elbow_pp/tri.py` | Two-view triangulation in the OpenCap .trc frame (m), with ray-miss distance. |
| `work/vicon/elbow_pp/visual/annotate.py` | Mark candidate elbow centers on the approved gridded PP sheets (no new video access). |
| `work/vicon/elbow_pp/visual/montage.py` | Elbow-region tiles from the annotated sheets: one row per drive, Cam0 / Cam1, centered on the OpenPose elbow, +-R original px. |
| `work/vicon/elbow_pp/where/elbow_height.py` | Test: elbow height relative to the shoulder at the power pocket, per source (vertical distances need no alignment between systems). Negative = elbow below the shoulder. |
| `work/vicon/elbow_pp/where/segment_drift.py` | Test: does each observed segment keep its length from reach back to the power pocket? Frame-free (distances within each system). OpenCap: .trc keypoints RShoulder-RElbow, RElbow-RWrist, RShoulder-RWrist. Vicon: RSHO-RELB, RELB-wrist-bar midpoint, RSHO-wrist bar. |
| `work/vicon/elbow_pp/where/shoulder_drift.py` | Test: is it the shoulder keypoint that moves? Change from reach back to the power pocket of the right shoulder's distance to trunk points, OpenCap keypoints vs Vicon markers (frame-free) |
| `work/vicon/elbow_pp/where/tri_sensitivity.py` | Test: how strongly does a 2D keypoint error change the triangulated upper-arm length? At reach back and at the power pocket (OpenCap's 2D detections matched to each .trc frame, corrected calibration): angle between the shoulder-to-elbow line and each camera's line of sight to the elbow (near 0 = the upper arm points at that camera), and the change in the triangulated shoulder-to-elbow distance per pixel of elbow error in each camera (largest over image directions) |
| `work/vicon/elbow_pp/where/which_point.py` | Test: which OpenCap point makes the shoulder-to-wrist reach short at the power pocket. |
| `work/vicon/exclude_t6/t3_only.py` | Reliability per metric with Thrower 6's drives left out of the Vicon comparison (Thrower 3 only). Same differences as verdicts.py (OpenCap - Vicon aligned, Top-Down wrapped) and the same pooled within-thrower SD and group SD from the metrics workbook (all 13 throwers' OpenCap data) |
| `work/vicon/neutral_landmarks/camproj.py` | Project OpenCap .trc-frame 3D points (m) into a camera image (pixels of the portrait frame). |
| `work/vicon/neutral_landmarks/fig_leg.py` | Figure: Thrower 6's left leg (Cam0 side view) with joint heights above the floor from each source. |
| `work/vicon/neutral_landmarks/final_marks.py` | Hand-marked joint centers (orig px): {person: {joint: [cam0 xy, cam1 xy]}}. |
| `work/vicon/neutral_landmarks/fixcal.py` | Corrected cameras: rotate one camera about its own center to make the two views consistent (fit on scene + marker matches). Returns [cam0, cam1] dicts like tri.cams(). |
| `work/vicon/neutral_landmarks/fk.py` | Forward kinematics of an OpenSim .osim model (CustomJoint, PinJoint, WeldJoint) from .mot coordinates: world pose of every body, and world positions of the model's markers. |
| `work/vicon/neutral_landmarks/heights.py` | Joint heights above the floor in standing: video (OpenPose keypoints triangulated with the corrected calibration), Vicon static markers, Vicon model joint centers (static pose), and the OpenCap model joint centers (OpenCap neutral markers mapped into the video frame). |
| `work/vicon/neutral_landmarks/heights2.py` | Standing joint-center heights above the floor (mm) by source, and the chains between them. |
| `work/vicon/neutral_landmarks/kp_effect.py` | Segment lengths from OpenCap's own neutral 2D keypoints, triangulated with the original calibration and with the corrected one (Cam1 rotated 2.4 deg). |
| `work/vicon/neutral_landmarks/marktool.py` | Eye-marking helper. Stage A: zoomed tiles (absolute px grid) around guesses in their view. Stage B: tiles in the other view with the epipolar line of each stage-A mark drawn. Spec JSON: {name: {"A": view, "a": [x, y] (guess or final), "b": [x, y] (guess, stage B)}}. |
| `work/vicon/neutral_landmarks/model_table.py` | Segment lengths and joint-center spacings (mm) of the OpenCap and Vicon (matched) scaled models of Throwers 3 and 6, side by side, at the default pose. Run from this folder. |
| `work/vicon/neutral_landmarks/models.py` | Joint centers and markers of a scaled LaiUhlrich2022 model at a given pose. |
| `work/vicon/neutral_landmarks/refine.py` | Refine Cam1's pose relative to Cam0 from two-view correspondences (bundle adjustment). |
| `work/vicon/neutral_landmarks/safe_pickle.py` | Load a pickle while allowing only numpy arrays and plain Python containers. |
| `work/vicon/neutral_landmarks/silh.py` | Joint centers from limb silhouettes in two views. |
| `work/vicon/neutral_landmarks/static.py` | Mean Vicon static-trial marker positions (m) from an OpenSim .trc. |
| `work/vicon/neutral_landmarks/strips.py` | Straightened scan strips for reading limb edges by eye. |
| `work/vicon/neutral_landmarks/tri.py` | Two-view triangulation in the OpenCap .trc frame (m), with ray-miss distance. |
| `work/vicon/neutral_landmarks/tri_marks.py` | Triangulate the hand-marked joint centers (final_marks.py) with the corrected calibration and write them to joints3d.json (mm, OpenCap .trc frame), with the ray gap of each point. Run from this folder. |
| `work/vicon/neutral_landmarks/variants.py` | Which calibration parameters explain the ray misses? Fit parameter subsets on scene matches plus marker correspondences. Parameters: focal scale per camera, Cam1 rotation, Cam1 center. |
| `work/vicon/neutral_mark/zoom.py` | Zoom on a region of a face-masked neutral frame: original-pixel grid every 5 px (labels every 20). Reads the crop PNG (2x, offset by its box in the info JSON). |
| `work/vicon/openpose_test/op_drive5.py` | OpenPose vs HRNet (both OpenCap pipelines) vs Vicon for T6 Drive 5 at the power pocket. Each OpenCap run gets its own key frames (pipeline) and its own sync to Vicon (sync.align). |
| `work/vicon/openpose_test/spike.py` | Test: is the power-pocket elbow value a brief spike in OpenCap but not in Vicon? For each drive: OpenCap IK elbow flexion and Vicon IK elbow flexion (at the synced instants) from 6 frames (0.1 s) before to 6 frames after OpenCap's power pocket. |

### 8. Independent verification scripts

Independent checks of the workbooks the pipeline builds, recomputed from the pickled results.

| File | Purpose |
|---|---|
| `work/tests_scratch/flag_rule_check.py` | Evaluate the light orange flag rules in LibreOffice and compare with Python. |
| `work/tests_scratch/ik_all/verify_ik_all.py` | Independent check of the workbook rebuilt with every angle from the IK skeleton. |
| `work/tests_scratch/ik_arm/verify_ik_arm.py` | Workbook check for the IK upper-arm switch: every cell that differs from the previous workbook must sit on an Elbow-Shoulder Line row (or be a note/comment text that names those angles), and every arm-angle drive cell must equal the pipeline value. |
| `work/tests_scratch/workbook_checks/derived_cf_check.py` | Evaluate the conditional formats of the summary sheets in LibreOffice and compare with Python. |
| `work/tests_scratch/workbook_checks/spot_checks_1.py` | Spot checks of the metrics workbook and all_trials.pkl, part 1: the reach back source of T2 Drive 6, flagged cells that are also Tukey outliers, T3's reach back against the manual times, side view vs forearm vs elbow flexion, ICC by phase, T9 and T12 counted separately vs merged, T2's valid-plant vs no-plant drives, and z-scores with the thrower left out. |
| `work/tests_scratch/workbook_checks/spot_checks_2.py` | Spot checks, part 2: marker geometry behind the marker-based vs IK elbow flexion difference, and the plant foot's perpendicular offset measured at the heel vs the toe. |
| `work/tests_scratch/workbook_checks/spot_checks_3.py` | Spot checks, part 3: spine tilt vs shoulder angle, power pocket timing vs wrist offset and Top-Down angle, post-release elbow spikes, the Tukey flag rate expected under normal data, T8's reach back Top-Down circular mean, and the workbook's comments and notes text. |
| `work/tests_scratch/workbook_checks/verify_derived_sheets.py` | Independent checks of the metrics workbook's derived sheets against the previous build: key frame statistics, timing and near-tie rows, z-scores and consistency ratios against the other throwers, ICC columns, the Two-Session Repeatability CI and power, the sensitivity noise table and the comments on derived sheets. |
| `work/tests_scratch/test_drive_report.py` | Tests for drive_report.py: angle wrapping, target text, value formatting, session numbers and the other drives shown, and the metric card bands (run: python -m pytest test_drive_report.py). |
| `work/tests_scratch/topdown_front_zero_test.py` | TEST ONLY: proposed signed Top-Down angle, 0 = elbow straight in front, - = toward the trail (non-throwing) shoulder, + = away from it; wraps at +-180 (elbow straight behind). Checks the key-frame values and raw-series jumps against the current 0-360 scale. |
| `work/tests_scratch/topdown_independent_check.py` | TEST ONLY: recompute the Top-Down angle independently of the pipeline's sign conventions. |
| `work/tests_scratch/topdown_signed_test.py` | TEST ONLY: a signed Top-Down angle. Where the arm points across all recorded frames, and how many jumps / key-frame values near the wrap each candidate signed scale would have. |
| `work/tests_scratch/topdown_signed_test2.py` | TEST ONLY: compare candidate signed Top-Down scales by where they wrap. |
| `work/tests_scratch/verify_workbook_stats.py` | Independent checks of the metrics workbook's statistics columns and summary tables against the previous build: SE and CI, sequence counts, elbow-floor notes, ICC without the dominant thrower, the Two-Session Welch and Holm tests, sequence sensitivity, the T2 subset table and T5's missing-value text. |

### 9. Key frame timing agreement and QA flag counts

In thesis scope.

| File | Purpose |
|---|---|
| `work/keyframe_agreement/agree.py` | Agreement statistics for pipeline vs manual key frame times (independent of the workbook formulas). |
| `work/keyframe_agreement/pooled.py` | Cluster-bootstrap CI for the pooled within-3-frames rate over all key frames (resampling whole thrower datasets). |
| `work/keyframe_agreement/groups.py` | Agreement by group: throwers used to tune detection vs throwers annotated after detection was frozen (2026-11-04). |
| `work/qa_flag_counts.py` | Count how often each pipeline quality check fired on the valid drives (the thesis's QA flag table). |
