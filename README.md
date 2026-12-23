# TIAND-CF: code to reproduce the dataset and the benchmark

TIAND-CF (TiHAN-IITH Autonomous Navigation Dataset - Car-Following) is a single-driver, multisensor car-following dataset recorded over
221 km in four Indian sessions. This repository contains the code that

1. extracts lead-vehicle range and speed from raw ROS 2 bags (camera + LiDAR + GNSS/INS + IMU + radar),
2. builds 10 Hz car-following scenes and the per-scene CSV files,
3. cross-checks range and speed against a front long-range radar,
4. runs the closed-loop car-following benchmark and the sensitivity / diagnostic analyses,
5. supports a blind manual audit of lead-vehicle identity.

> **Scope.** One driver; leads are cars, buses and trucks only (two-wheelers and auto-rickshaws are never leads); daytime
> recordings; mostly non-critical following. The radar is a *consistency check*, not ground truth: absolute range accuracy is not
> established. See the paper for limitations.

You can reproduce the work at two depths:

| Path | You need | You can run |
|---|---|---|
| **A. Full** (from raw bags) | ~1.9 TB of bags, ROS 2 Humble, GPU, YOLO weights | every stage |
| **B. From the released CSVs** | `CF_DATA_v2/` (8.6 MB) | the benchmark and its diagnostics (not the sensing analyses) |

### Downloading the data

The TIAND-CF data release (raw ROS 2 bags, the processed `TIAND_CF_v2/`
tree with `raw_extract/`, `stage1_lead.pkl`, `scenes_v2.pkl`, and the
released `CF_DATA_v2/` CSVs) is hosted on the IIT Hyderabad SharePoint:

<https://iith-my.sharepoint.com/:f:/r/personal/ai21resch11004_iith_ac_in/Documents/TIANDCF?d=wd0f8a60c6fab424ab3280eb1bb8c9fbe&csf=1&web=1&e=fyuS4F>

Download only what you need (see the tree in `DATA_ORGANIZATION.md`):

* **Path B users** (CSV-only): the `CF_DATA_v2/` folder
  (~8.6 MB, 371 scene CSVs + `manifest.csv`). *The Path B CSV release
  will be made publicly available upon acceptance of the paper.*
* **Path A users** (full reproduction): `CF_scenarios/` (raw ROS 2
  bags, ~1.9 TB) and, optionally, the pre-computed `raw_extract/`
  cache (~660 MB) and the stage-2/3 pickles.

Set the environment variables (see Section 3) to point at the
downloaded folders before running any script.

---------------------------------------------------------------------------------------------------------------------------------

## 1. Repository layout

```
README.md  requirements.txt  .gitignore
examples/            two example scene CSVs and the head of manifest.csv
weights/             put yolo26m.pt here (not versioned)
src/
  config.py            all paths (environment variables, see section 3)
  --- stage 1: raw bags -> per-bag .npz ---------------------------------------------
  extract.py           one bag -> detections, tracks, LiDAR depths, GNSS, IMU, radar (.npz)
  run_extract.sh       runs extract.py over every bag in parallel (resumable)
  --- stage 2: lead selection and scenes --------------------------------------------
  lead.py              lead-vehicle rule (ROI + widest box), radar association, per-bag lead series
  stage1_all.py        lead_series() over all bags -> stage1_lead.pkl
  build_scenes.py      segmentation, 10 Hz resampling, Savitzky-Golay speeds -> scenes_v2.pkl
  export_csv.py        scenes_v2.pkl -> CF_DATA_v2/scene<id>.csv + manifest.csv
  csv_to_scenes.py     inverse of export_csv.py (Path B): CSVs -> scenes_v2.pkl
  --- sensing analyses (need stage 1) ------------------------------------------------
  sensing_analysis.py  radar vs LiDAR agreement, estimator comparison, association sensitivity -> sensing_summary.json
  lag.py               radar-LiDAR timing offset search
  stats.py             dataset statistics -> dataset_stats.json
  --- benchmark ------------------------------------------------------------------------
  benchmark.py         closed-loop simulator, classical models, neural models, metrics (library)
  benchmark_cv.py      5-fold recording-level CV: classical + NN/LSTM (one-step and rollout) -> cv_results.pkl
  benchmark_ext.py     history ablation H=10 vs 40 (NN, LSTM, Transformer, PINN-IDM) -> ext_H*.pkl
  benchmark_ddpg.py    DDPG baseline -> ddpg_cv.pkl
  benchmark_cross.py   7x7 cross-dataset study (needs external datasets) -> cross_results_pw.pkl
  benchmark_gap.py     sensitivity to the gap offset (0.5-3.5 m) -> gap_sens.pkl
  benchmark_noise.py   range-noise propagation (needs stage 1) -> noise_results.pkl
  benchmark_classical2.py  IDM/OVM/GHR re-calibration with wider bounds -> classical2.pkl
  diag_idm.py          why IDM gives short headways (calibration objectives, fixed T) -> diag_idm.pkl
  diag_radar_speed.py  radar Doppler lead speed vs range-derived lead speed in the benchmark -> diag_radar_speed.pkl
  diag_classical.py    optimiser/bounds diagnostic for Gipps, GHR, OVM, IDM (fold 0)
  --- manual audit (needs raw bags + ROS 2) -------------------------------------------
  make_audit_blind.py  80 random frames, all detections lettered, pipeline choice hidden
  build_blind_html.py  builds audit_blind/audit_blind.html (labelling page)
  blind_stats.py       agreement of your labels with the pipeline, Wilson intervals
  --- figures ---------------------------------------------------------------------------
  make_figs.py  make_figs_sensor.py  make_pipeline_fig.py
```

---------------------------------------------------------------------------------------------------------------------------------

## 2. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.10
pip install -r requirements.txt
```

* **Path B (CSVs only)** needs only `numpy scipy pandas torch matplotlib`.
* **Stage 1 and the audit frames** also need **ROS 2 Humble** sourced in the shell (`rosbag2_py`, `rclpy`, `sensor_msgs`, and
  `novatel_oem7_msgs` for the INS messages). The radar messages (`/radar_obj`) are parsed directly from the CDR bytes in
  `extract.py`, so no radar message package is required.
* **YOLO weights:** place `yolo26m.pt` (Ultralytics YOLO26-medium, COCO-pretrained, *not* fine-tuned) in `weights/`, or set
  `TIAND_MODEL=/path/to/weights.pt`.

---------------------------------------------------------------------------------------------------------------------------------

## 3. Configuration

All scripts are run **from the repository root** as `python3 src/<script>.py`. Paths come from environment variables
(`src/config.py`); defaults are inside the repository.

| Variable | Meaning | Default |
|---|---|---|
| `TIAND_RAW` | folder with the raw bags, one sub-folder per session | `data/raw` |
| `TIAND_OUT` | all derived data and results | `data/processed` |
| `TIAND_EXT` | external datasets for the cross-dataset study (optional) | `data/external` |
| `TIAND_FIG` | figures | `figures` |
| `TIAND_MODEL` | YOLO weights used by `run_extract.sh` | `weights/yolo26m.pt` |

```bash
export TIAND_RAW=/path/to/CF_scenarios
export TIAND_OUT=/path/to/TIAND_CF_v2
```

---------------------------------------------------------------------------------------------------------------------------------

## 4. Data structure

### 4.1 Raw data (`TIAND_RAW`)

514 ROS 2 bags (sqlite3, CDR), about 1.9 TB, up to about 75 s each, in four sessions. The folder is the session name; the bag
name is the recording start time (`rosbag2_YYYY_MM_DD-HH_MM_SS`, local time assumed; all recordings start between 07:00 and 13:00).

```
CF_scenarios/
  Bangalore_Kurnool/   224 bags   (108 km)
  Kurnool_IITH/        145 bags   (61 km)
  salem/               103 bags   (42 km)
  Dindigul/             42 bags   (10 km)
      rosbag2_2026_01_22-07_48_04/
          metadata.yaml
          rosbag2_2026_01_22-07_48_04_0.db3
```

Topics used (others in the bags are not used by this code):

| Topic | Type | Measured rate | Use |
|---|---|---|---|
| `/camera1_images` | `sensor_msgs/Image` 1280x720 | 24 Hz (header stamps; bag arrival times have near-duplicates) | detection and tracking |
| `/rslidar_points` | `sensor_msgs/PointCloud2` (RoboSense, 128 x 1800 points) | 10 Hz (header is device time, so **bag arrival time is used**) | range |
| `/novatel/oem7/inspva` | `novatel_oem7_msgs/INSPVA` | 50 Hz | ego speed, position |
| `/novatel/oem7/imu/data` | `sensor_msgs/Imu` | 100 Hz | stored, not used by the benchmark |
| `/radar_obj` | `conti_radar/RadarObj` (custom) | - | radar object lists in vehicle coordinates; sensor 24 = front long-range, 3 = front-left short-range (late Kurnool_IITH only), 25 = rear (not extracted) |

Two time bases appear throughout: the **header stamp** (`t_hdr`/`t_cam`) and the **bag arrival time** (`t_bag`). Scenes use the bag clock.
LiDAR-to-camera extrinsics and camera intrinsics are the platform calibration constants in `Projector` (`extract.py`); they were not re-estimated.

### 4.2 Stage-1 extraction: `TIAND_OUT/raw_extract/<session>/<bag>.npz`

One compressed file per bag (about 1.3 MB). Arrays (float64 unless stated):

| Key | Columns |
|---|---|
| `frames` (n_frames, 2) | `t_cam` camera header time (s), `t_bag` bag arrival time (s). The row index is the **camera frame index**. |
| `dets` (n_det, 8) | `frame`, `track` (ByteTrack id, -1 if untracked), `cls` (COCO id: 1 bicycle, 2 car, 3 motorcycle, 5 bus, 7 truck), `conf`, `x1`, `y1`, `x2`, `y2` (pixels). Confidence threshold 0.1. |
| `det_lidar` (n, 7) | `det` (row in `dets`), `scan` (row in `scans`), `dt_bag` (scan time minus camera time, within +/-0.35 s), `n_full`, `d_med` (median depth of all LiDAR points in the box, m), `n_rob`, `d_rob` (robust depth, m, see below) |
| `scans` (n_scans, 3) | `t_bag`, `t_hdr`, `ground_z` (estimated ground height, m) |
| `gnss` (n, 10) | `t_hdr`, `t_bag`, `lat`, `lon` (deg), `vn`, `ve`, `vu` (m/s), `azimuth`, `pitch`, `roll` (deg) |
| `imu` (n, 8) | `t_hdr`, `t_bag`, `ax`, `ay`, `az` (m/s^2), `wx`, `wy`, `wz` (rad/s) |
| `radar` (n, 11) | `t_hdr`, `t_bag`, `sensor` (24 or 3), `obj` (index in message), `dist_x`, `dist_y` (m, vehicle frame), `dist_x_std`, `rcs`, `score`, `vabs_x`, `vabs_y` (m/s, absolute) |
| `class_names`, `image_wh` | COCO class names (80); image size |

**Robust depth `d_rob`**: LiDAR points are projected into the camera; for each box the inner region is kept (25 % side margins, top 10 % and
bottom 15 % removed), points within 0.3 m of the estimated ground are dropped, and the nearest depth cluster (0.5 m bins, at least 15 % of
the points) gives the depth. `d_med` is the plain median over the whole box.

### 4.3 Stage-2 lead series: `TIAND_OUT/stage1_lead.pkl`

A list (one dict per bag that has a lead) with arrays over camera frames that contain a lead: `t` (bag clock, s), `track`, `cls`, `bw`
(box width, px), `d_rob`, `d_med` (m), `dt_scan`, `v_ego` (m/s), `radar_d` (m), `radar_va` (m/s); and scalars `city` (session), `bag`,
`radar_sensor` (24, or 3 if the bag has no sensor 24), `n_frames`, `dur`.

**Lead rule** (`lead.py`): among cars, buses and trucks whose box bottom-centre lies in a static trapezoid (30-70 % of the width at the bottom edge,
48-52 % at half height), the widest box. **Radar association**: nearest object with `|y| < 1.8 m` and forward distance > 1 m (score >= 0.5 for
sensor 24), within 80 ms.

### 4.4 Scenes: `TIAND_OUT/scenes_v2.pkl`

A list of 371 dicts on a 10 Hz grid (`build_scenes.py`). A scene is a maximal interval with no detection gap > 0.5 s, ego speed >= 5 m/s,
no track change with a range jump > 2 m, and duration >= 15 s. Range and ego speed are interpolated to the grid and smoothed with a
Savitzky-Golay filter (11 samples = 1.1 s, order 2); `v_rel` is its derivative and `v_lead = v_ego + v_rel`.

| Key | Meaning |
|---|---|
| `t` | bag-clock time of each sample (s) |
| `spacing` | LiDAR range to the lead, smoothed (m). **Not** bumper-to-bumper: it is measured from the LiDAR origin. |
| `v_ego`, `v_rel`, `v_lead` | m/s |
| `a_ego` | ego acceleration (m/s^2), Savitzky-Golay derivative of ego speed |
| `radar_d`, `radar_va` | radar range (m) and absolute lead speed (m/s); NaN where there is no radar match |
| `city`, `bag`, `radar_sensor`, `id` | session, recording, radar sensor used (24 or 3), scene id |
| `track`, `n_tracks`, `cls` | majority tracker id, number of ids in the scene, majority COCO class (unreliable for Indian vehicles) |
| `frac_implausible` | fraction of samples removed as implausible (|v_rel| > 30 m/s or lead speed outside [-0.5, 45] m/s) |

### 4.5 Released CSV files: `TIAND_OUT/CF_DATA_v2/`

```
CF_DATA_v2/
  scene0.csv ... scene370.csv     one file per scene, 10 Hz, header row
  manifest.csv                    one row per scene: where it came from
```

`scene<id>.csv` columns (see `examples/scene0.csv`):

| Column | Unit | Meaning |
|---|---|---|
| `Time` | s | time since the scene start (0.0, 0.1, ...) |
| `Ego_Speed` | m/s | smoothed ego speed |
| `Lead_Speed` | m/s | `Ego_Speed + Relative_Speed` |
| `Fused_Distance` | m | **LiDAR range** to the lead (smoothed). The name is inherited from an earlier schema; it is not a fusion output and not a bumper gap. |
| `Relative_Speed` | m/s | derivative of `Fused_Distance` (positive = lead pulling away) |
| `Ego_Accel` | m/s^2 | derivative of `Ego_Speed` |
| `Lead_Accel` | m/s^2 | derivative of `Lead_Speed` (same filter); both accelerations have edge transients in the first and last 0.5 s |
| `Radar_Range` | m | front radar range to the associated object; **empty when there is no match** |
| `Radar_Lead_Speed` | m/s | radar absolute lead speed; empty when there is no match |
| `Radar_Sensor` | - | 24 = front long-range radar (332 scenes); 3 = short-range radar, agrees poorly (39 scenes) |

Values are rounded to 4 decimals. `manifest.csv` (see `examples/manifest_head.csv`): `scene_id, session, bag, bag_clock_start,
duration_s, n_samples, radar_sensor, majority_track_id, n_track_ids, majority_coco_class, fold`. `fold` (0-4) is the recording-level cross-validation fold used
by every benchmark. The CSVs do not say which bag they came from; the manifest does.

**Benchmark gap.** The benchmarks use `gap = Fused_Distance - 1.5 m` (an unmeasured sensor-to-bumper allowance; `benchmark_gap.py` shows
the conclusions are insensitive to it).

### 4.6 Benchmark windows (built in memory, `benchmark_cv.py`)

Arrays of shape `(N, 150, 4)` (15 s at 10 Hz) with channels `[gap, v_ego, v_rel, v_lead]`. Folds are by **recording**: within each session, recordings are
shuffled with seed 42 and assigned `i % 5`. Training windows start every 5 samples (0.5 s); test windows do not overlap, which gives
621 test windows from 367 recordings over the five folds. One ninth of the training recordings is held out for model selection.
Every model gets the same `H = 10` step (1 s) history, starts from the true state at step `H`, and is rolled out for 140 steps (14 s) against
the true lead speed.

### 4.7 External datasets for the cross-dataset study (`TIAND_EXT`, optional)

`<Name>_{train,val,test}.npy` for `HighD, Lyft, NGSIM, Waymo, SPMD1, SPMD2`: arrays `(N, 4, L)` with channels `[gap, v_ego, v_rel, v_lead]`, `L = 150`
at 10 Hz (HighD: `L = 375` at 25 Hz, resampled by the code). **These files are not produced by this repository and are not distributed here;**
obtain the public datasets and convert them to this format yourself.

### 4.8 Result files written to `TIAND_OUT`

**Benchmark and diagnostics**: `cv_results.pkl, ext_H10.pkl, ext_H40*.pkl, ddpg_cv.pkl, cross_results_pw.pkl, gap_sens.pkl, noise_results.pkl, classical2.pkl, diag_idm.pkl, diag_radar_speed.pkl`.

**Sensing and sensor-measurement experiments**:
`sensing_summary.json` (radar cross-check, estimator comparison, association sensitivity);
`calib_perturb_v2.pkl` (camera--LiDAR extrinsic sensitivity, $\pm 5$\,cm and $\pm 1^\circ$ sweep; summary figure `fig_calib_sensitivity.pkl`);
`radar_assoc_audit.pkl`, `radar_assoc_summary.pkl` (automated radar--camera lead-association proxy on 308,975 matched frames);
`timing_shift_sensitivity.pkl`, `timing_shift_summary.pkl` (injected timing-shift sensitivity, $\Delta t \in \{-200, -100, -50, 0, 50, 100, 200\}$ ms);
`common_ref_results.pkl` (trajectory-quality common-reference cross-evaluation, Q1--Q4 variants).

**Dataset statistics**: `dataset_stats.json, range_table.json`.

Most `.pkl` results store per-window errors (`eg`, `ev`), collision flags (`c`) and recording ids (`bag`), so confidence intervals can be recomputed with a recording-level bootstrap.

---------------------------------------------------------------------------------------------------------------------------------

## 5. Step by step

### Path A: from the raw bags

```bash
# 0. configure
export TIAND_RAW=/path/to/CF_scenarios
export TIAND_OUT=/path/to/TIAND_CF_v2

# 1. detection + tracking + LiDAR depth for every bag (long; resumable; run 2 bags in parallel)
bash src/run_extract.sh 2                 # -> $TIAND_OUT/raw_extract/<session>/<bag>.npz   (514 files)

# 2. lead series for every bag
python3 src/stage1_all.py                 # -> stage1_lead.pkl     (prints: bags 514 with lead N)

# 3. scenes
python3 src/build_scenes.py               # -> scenes_v2.pkl       (expected: 371 scenes, 197.4 min, 332 with radar 24)
python3 src/export_csv.py                 # -> CF_DATA_v2/scene*.csv + manifest.csv
python3 src/stats.py                      # -> dataset_stats.json

# 4. sensing analyses (radar cross-check)
python3 src/sensing_analysis.py           # -> sensing_summary.json  (86.6 % of frames within 1 m, robust estimator)
python3 src/lag.py                        # timing offset search
```

Stages 2-3 are deterministic, and we checked on the authors' machine that they reproduce the released data exactly: `build_scenes.py`
rebuilt all 371 scenes identical to the stored pickle, `export_csv.py` reproduced all 371 CSVs byte for byte, `lead.py` reproduced the stored lead series
on a test bag, and `stats.py` reproduced `dataset_stats.json`. (Stage 1 was not re-run for this check.)

### Path B: from the released CSVs only

```bash
export TIAND_OUT=/path/to/folder/containing/CF_DATA_v2      # must contain CF_DATA_v2/*.csv and CF_DATA_v2/manifest.csv
python3 src/csv_to_scenes.py              # -> scenes_v2.pkl   (matches the bag-derived pickle to 7e-5)
```

The benchmark scripts below then run unchanged. `benchmark_noise.py`, `sensing_analysis.py`, `lag.py` and `make_figs*.py` need the stage-1 outputs and
cannot run on CSVs alone.

### Benchmark and analyses (Paths A and B)

```bash
python3 src/benchmark_cv.py               # classical + NN/LSTM, 5 folds   -> cv_results.pkl      (GPU: CF_DEV=cuda, CPU: CF_DEV=cpu)
CF_H=10 CF_E0=40 python3 src/benchmark_ext.py   # history ablation H=10    -> ext_H10.pkl
CF_H=40 CF_E0=40 python3 src/benchmark_ext.py   # history ablation H=40    -> ext_H40.pkl
python3 src/benchmark_ddpg.py             # DDPG baseline                   -> ddpg_cv.pkl
python3 src/benchmark_gap.py              # gap offset 0.5/1.5/2.5/3.5 m    -> gap_sens.pkl
python3 src/benchmark_classical2.py       # wider-bound re-calibration      -> classical2.pkl
python3 src/diag_idm.py                   # IDM calibration diagnostic      -> diag_idm.pkl
python3 src/diag_radar_speed.py           # radar vs range-derived lead speed -> diag_radar_speed.pkl
python3 src/diag_classical.py             # Gipps/GHR/OVM optimiser check (prints)
NOISE_KINDS=clean,gauss,empirical,trim1,trim2 python3 src/benchmark_noise.py   # needs stage 1 -> noise_results.pkl
python3 src/benchmark_cross.py            # needs TIAND_EXT                 -> cross_results_pw.pkl
```

`benchmark_ext.py` also accepts `CF_FOLDS=0,1` and `CF_TAG=_f0` to split a run across processes. Seeds are fixed (folds, calibration subsets, model seeds).
On the authors' machine, re-running the cross-dataset study reproduced every number exactly; other hardware or CUDA versions may differ in the last digits.

### Blind audit of lead identity (needs bags and ROS 2)

```bash
python3 src/make_audit_blind.py           # 80 random frames in audit_blind/img/, key in audit_blind/blind_key.csv
python3 src/build_blind_html.py           # -> audit_blind/audit_blind.html
```

Open `audit_blind/audit_blind.html` in a browser. Each frame shows every detected vehicle with a letter; press the letter of the vehicle directly
ahead in the ego lane (X: the lead has no box, N: no lead, ?: cannot tell). Click *Export CSV* and save it as `audit_blind/blind_labels.csv`:

```bash
python3 src/blind_stats.py audit_blind/blind_labels.csv audit_blind/blind_key.csv
```

The key (the pipeline's choice) is not shown in the page, so the labelling is blind to the pipeline.

### Figures

```bash
python3 src/make_pipeline_fig.py    python3 src/make_figs_sensor.py    python3 src/make_figs.py   # -> $TIAND_FIG
```

---------------------------------------------------------------------------------------------------------------------------------

## 6. Which script produces which result

| Result | Script | Output |
|---|---|---|
| Dataset statistics (371 scenes, 197.4 min, 118,438 samples) | `stats.py` | `dataset_stats.json` |
| Radar cross-check, estimator comparison, association sensitivity | `sensing_analysis.py` | `sensing_summary.json` |
| Radar-LiDAR timing | `lag.py` | printed |
| Closed-loop benchmark table | `benchmark_cv.py`, `benchmark_ddpg.py` | `cv_results.pkl`, `ddpg_cv.pkl` |
| History ablation | `benchmark_ext.py` | `ext_H*.pkl` |
| Gap-offset sensitivity | `benchmark_gap.py` | `gap_sens.pkl` |
| Range-noise propagation | `benchmark_noise.py` | `noise_results.pkl` |
| Calibration bounds / identifiability | `benchmark_classical2.py`, `diag_classical.py`, `diag_idm.py` | `classical2.pkl`, `diag_idm.pkl` |
| Radar vs range-derived lead speed | `diag_radar_speed.py` | `diag_radar_speed.pkl` |
| Cross-dataset study | `benchmark_cross.py` | `cross_results_pw.pkl` |
| Blind lead audit | `make_audit_blind.py`, `blind_stats.py` | `audit_blind/` |

---------------------------------------------------------------------------------------------------------------------------------

## 7. Notes and known limitations

* The radar is a consistency check, not ground truth. The radar-LiDAR offset (about 3 m) is removed per recording, so agreement figures describe
  consistency; agreement falls to about 53 % within 1 m at 50-80 m.
* `Fused_Distance` is LiDAR range, not a bumper gap. COCO class labels are unreliable for Indian vehicles.
* The camera data contain faces and licence plates. **[To complete before publishing: the anonymization applied to released camera data, licence, and citation.]**
* The unblinded first audit (pipeline box shown) is not included; it was superseded by the blind audit.

## 8. License and citation

**[To complete: license for code and data, DOI of the data release, citation.]**
