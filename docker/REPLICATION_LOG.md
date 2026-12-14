---
venue: ICRA
year: 2019
repo: balakumar-s__biotac_force_net
url: https://github.com/balakumar-s/biotac_force_net
commit: 5d5f71c
paper: Robust Learning of Tactile Force Estimation through Robot Interaction
languages: Python
ros: ROS 1 (inference nodes only; not used)
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/check_models.py
base_image: python:2.7.18-slim-buster
gpu_required: "no"
data: "none (training/test dataset on Google Drive returns 404); synthetic inputs"
demo: restores the 3 bundled TF checkpoints, predicts forces on a synthetic batch through the repo's preprocessing, 30 training steps on synthetic data
run_command: docker build -t osrr/balakumar-s__biotac_force_net:demo . && docker run --rm osrr/balakumar-s__biotac_force_net:demo
result: not_replicable
result_detail: "dataset links (README and project site) are dead Google Drive folders (404), so the paper's 3.5 deg / 0.06 N test errors cannot be evaluated or retrained; plumbing check PASS: icra19, ll4ma_lab, ll4ma_lab_dropout checkpoints restore and predict, training step runs"
fixes: Python 2.7 + TF 1.15 CPU image; grpcio pinned to 1.26.0 (newer source-only release fails to build on py2.7); scripts and scripts/data_loader both on sys.path
image_size: 1.74 GB
build_minutes: 3
work_minutes: 30
date: "2026-12-14"
---

## Summary

The repository bundles three trained TensorFlow 1 models for BioTac force estimation (the ICRA 2019
network, a lab-retrained version, and the 2020 multi-sample-dropout variant) plus the training and
test scripts. The paper's claim (median force-direction error 3.5 deg and magnitude error 0.06 N on a
held-out test set from 140k robot-interaction samples) needs the released dataset, which is gone:
both the README's `data_url` and the project site's "Dataset" link are Google Drive folders that
return 404, while a known public Drive folder lists fine with the same tool. Without data neither
evaluation of the bundled models nor retraining is possible, so the result is `not_replicable`.
A CPU Docker image does verify the plumbing: all three checkpoints restore into the repo's model
classes and predict forces through the repo's own preprocessing, and the training graph optimises.

## Repository

- Python 2, TensorFlow 1 (`tf.contrib.layers`), `tfquaternion`; ROS 1 nodes for live inference need
  the `biotac_sensors` package (Bitbucket) and a real BioTac.
- Model: electrode values and an estimated contact point voxelised into 16x16x8 grids, 3-D convs +
  layer norm, MLP to a 3-D force; cost weighted by the angle to the surface normal, 2-D projected cost
  for planar-pushing samples. Training: Momentum (0.98), lr 1e-4, batch 512, 200 epochs.
- `tf_models/` holds `icra19`, `ll4ma_lab` and `ll4ma_lab_dropout` checkpoints (23 MB repo).
- Automatic triage tagged it nn_training (train scripts); it was queued for the training machine.

## Steps

1. Read README and scripts. `train_force_network.py` loads `tf_dataset/{icra19/planar_pushing,
   icra19/rigid_ft, icra19/ball_ft, ll4malab}/{train,eval,test}` pickles and reports
   "Median Magnitude Error(N)" and "Median Cosine distance (deg)" on the test split.
2. Dataset: `gdown` on the README folder `1jt4qU8XNqv8sWO23RZv2nOndkjUVpLgz`: "Failed to retrieve
   folder contents ... (status code 404)", also with `--no-cookies` and via plain `curl` (HTTP 404).
   The project site (sites.google.com/view/tactile-force) "[ Dataset ]" link points to another folder,
   `1-BkqiFN9q6cz9Dk74oDlfmDs2m7ZvbWC`: also 404. Control: gdown's public sample folder lists and
   downloads normally, so the folders are deleted or private. No other mirror found by web search.
3. Docker: `python:2.7.18-slim-buster`, pip `tensorflow==1.15.0`, numpy 1.16.6, scipy 1.2.3,
   tfquaternion 0.1.6. First build failed: pip picked `grpcio-1.41.1.tar.gz` and its `setup.py
   egg_info` failed (`OSError: [Errno 2]`); pinned `grpcio==1.26.0` (cp27 wheel) and `h5py==2.10.0`.
4. Wrote `docker/check_models.py`: builds each model with the repo classes, strict `Saver.restore`
   of each checkpoint, inference on synthetic samples (Gaussian electrode depression around a random
   electrode) fed through `ForceDataReader.get_batch_data` (voxelisation, contact point, surface
   normal); for the dropout model `get_conf_predict` (mean and variance over 10 passes); then 30
   `train_batch` steps of a fresh ICRA19 network on synthetic targets. One bug in my script
   (`.A1` on an ndarray) fixed. Runs as non-root user `bt`.
5. GPU not used: TF 1.15 pip wheels predate Ampere, and the model is tiny; the demo hides the GPU
   (`CUDA_VISIBLE_DEVICES=`), so TF logs a harmless `failed call to cuInit`.

## Result

```
[demo] restore+predict icra19       OK    shape=(8, 3) |F|=[0.483 0.567 0.635 0.259 0.552 0.752 1.943 0.519] N
[demo] restore+predict ll4ma_lab    OK    shape=(8, 3) |F|=[0.408 0.794 0.557 0.326 2.611 0.425 1.294 0.316] N
[demo] restore+predict dropout      OK    mean |F|=[1.752 0.588 1.017 2.605] N, mean var=0.00491
[demo] train_batch x30 (synthetic)  OK    loss 39.5789 -> 13.8304
[demo] RESULT: PASS
```

Paper: median direction error 3.5 deg, magnitude error 0.06 N on the test set. Not comparable: no
test data. The force values above come from synthetic electrode patterns and carry no accuracy meaning.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/balakumar-s__biotac_force_net.git
cd balakumar-s__biotac_force_net
docker build -t osrr/balakumar-s__biotac_force_net:demo .
docker run --rm osrr/balakumar-s__biotac_force_net:demo
```

With the original dataset (if obtained from the authors) placed at `<data>` in the `tf_dataset/`
layout, `docker run --rm -v <data>:/opt/biotac_force_net/tf_dataset -w /opt/biotac_force_net/scripts
osrr/balakumar-s__biotac_force_net:demo python train_force_network.py` evaluates the bundled
checkpoint on the test split (set `TRAINING=True` in the script to retrain; it also writes to
`../tf_session_logs`, `../tf_models` and `../tf_dataset/errors`, so mount a writable copy).

## Limitations / notes

- `not_replicable`: the paper's dataset is no longer downloadable; neither the reported accuracy nor
  the training could be reproduced. Retraining on synthetic data would not test the claim.
- The ROS inference nodes were not run (need `biotac_sensors` and BioTac hardware).
- New from the nn_training queue (no earlier log).
