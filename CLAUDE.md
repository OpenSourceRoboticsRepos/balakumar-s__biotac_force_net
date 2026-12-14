# CLAUDE.md

## What this is

`biotac_force_net` (ICRA 2019, Sundaralingam et al., "Robust Learning of Tactile Force Estimation
through Robot Interaction"): a TensorFlow 1 network that estimates the 3-D contact force on a
SynTouch BioTac fingertip from its 19 electrode signals. Electrodes and the estimated contact point
are voxelised into 16x16x8 grids, passed through 3-D convolutions and a small MLP to a force vector.
Training data came from three robot-interaction sources (F/T sensor, ball pushing, planar pushing),
140k samples. A 2020 multi-sample-dropout variant adds a per-axis variance (confidence) output.

## Layout

- `scripts/models/base_biotac_class.py`: placeholders, optimiser (Momentum 0.98), `train_batch`, `predict`.
- `scripts/models/ICRA19.py`: the ICRA 2019 network (`ScaledForceNet`) and its weighted 2-D/3-D cost.
- `scripts/models/multiDropoutModel.py`: dropout variant, `get_conf_predict` (batch of 4 fingers).
- `scripts/data_loader/force_dataset_loader.py`: `ForceDataReader` (pickled dataset, voxelisation,
  `get_batch_data`, which estimates contact point and surface normal from the electrodes).
- `scripts/train_force_network.py`, `train_dropout_force_network.py`: training/test on `tf_dataset/`.
- `scripts/force_inference.py`, `conf_force_inference.py`: ROS 1 nodes (need `biotac_sensors`).
- `tf_models/{icra19,ll4ma_lab,ll4ma_lab_dropout}/momentum/checkpoints`: bundled trained weights.

Python 2 code (print statements, implicit relative imports: `scripts/` and `scripts/data_loader/`
must both be on `sys.path`), `tf.contrib.layers`, `tfquaternion`.

## Data

The README's dataset link and the project site's "Dataset" link are Google Drive folders that
return 404 (checked 2026-12-14), so `tf_dataset/` cannot be populated and the paper's accuracy
numbers cannot be evaluated or the network retrained on real data.

## Docker

```
docker build -t osrr/balakumar-s__biotac_force_net:demo .
docker run --rm osrr/balakumar-s__biotac_force_net:demo
```

`python:2.7.18-slim-buster` + TensorFlow 1.15.0 on CPU. `docker/check_models.py` restores all three
checkpoints (strict restore), predicts on a synthetic batch built with the repo's own
`get_batch_data` preprocessing, runs 30 training steps on synthetic data and prints
`[demo] RESULT: PASS`. Synthetic inputs are not real BioTac signals, so the force values printed are
only a plumbing check. If you have the dataset, mount it at `/opt/biotac_force_net/tf_dataset` and run
`cd scripts && python train_force_network.py` (edit `TRAINING`/`TEST` flags in the script).
