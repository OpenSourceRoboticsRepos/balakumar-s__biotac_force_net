"""Plumbing check for the bundled BioTac force-estimation checkpoints.

The training/test dataset (Google Drive) is no longer public, so this script
cannot reproduce the paper's accuracy numbers. It instead:
  1. rebuilds each network with the repo's own model classes and restores the
     bundled checkpoint in tf_models/ (a strict Saver restore: every graph
     variable must be present in the checkpoint);
  2. runs inference on a synthetic batch prepared with the repo's own
     ForceDataReader.get_batch_data() preprocessing (voxelisation, contact
     point and surface normal estimation from the electrodes);
  3. runs a few optimisation steps of the training graph on synthetic data.
Prints "[demo] RESULT: PASS" when all checks succeed.
"""
from __future__ import print_function
import os
import sys

import numpy as np
import tensorflow as tf

REPO = os.environ.get('BT_REPO', '/opt/biotac_force_net')
sys.path.insert(0, os.path.join(REPO, 'scripts'))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'data_loader'))

from data_loader.force_dataset_loader import ForceDataReader  # noqa: E402
from data_loader.biotac_pos import get_elect_pos  # noqa: E402
import models.ICRA19 as icra19  # noqa: E402
import models.multiDropoutModel as mdrop  # noqa: E402


def synthetic_samples(n, seed=0):
    """Gaussian electrode depression around a random electrode, scaled by amplitude."""
    rng = np.random.RandomState(seed)
    ep = get_elect_pos()
    samples = []
    for i in range(n):
        centre = ep[rng.randint(len(ep))]
        amp = 50.0 + 400.0 * (i % 4) / 3.0
        d = np.linalg.norm(ep - centre, axis=1)
        elect = amp * np.exp(-(d / 0.004) ** 2) + rng.randn(len(ep))
        samples.append({
            'tare_bt_electrode': elect,
            'tare_bt_pac': rng.randn(22),
            'tare_bt_pdc': np.array([amp / 4.0]),
            'tare_bt_tdc': np.array([0.0]),
            'tare_bt_tac': np.array([0.0]),
            'sim_force': np.array([0.0, 0.0, -amp / 200.0]),
        })
    return samples


def make_batch(n, seed=0):
    reader = ForceDataReader('', VOXEL=True, LOAD_DATASET=False)
    reader.dataset = synthetic_samples(n, seed)
    b = list(reader.get_batch_data(0, n))
    b[0] = np.expand_dims(b[0], -1)
    b[1] = np.expand_dims(b[1], -1)
    return b


def config():
    cfg = tf.ConfigProto()
    cfg.gpu_options.allow_growth = True
    return cfg


def check(name, ok, msg):
    print('[demo] %-28s %s  %s' % (name, 'OK  ' if ok else 'FAIL', msg))
    return ok


def main():
    ok = True
    batch = make_batch(8)
    for model in ('icra19', 'll4ma_lab'):
        tf.reset_default_graph()
        with tf.Session(config=config()) as sess:
            net = icra19.ScaledForceNet(sess, 8, 1)
            tf.train.Saver().restore(sess, os.path.join(REPO, 'tf_models', model, 'momentum', 'checkpoints', 'model.ckpt'))
            pred, _ = net.predict(*batch)
            mag = np.linalg.norm(pred, axis=1)
            good = pred.shape == (8, 3) and np.all(np.isfinite(pred))
            ok &= check('restore+predict ' + model, good,
                        'shape=%s |F|=%s N' % (str(pred.shape), np.round(mag, 3)))
    tf.reset_default_graph()
    with tf.Session(config=config()) as sess:
        net = mdrop.ScaledForceNet(sess, 4, 1, keep_prob=0.7, n_dropout=10)
        tf.train.Saver().restore(sess, os.path.join(REPO, 'tf_models', 'll4ma_lab_dropout', 'momentum', 'checkpoints', 'model.ckpt'))
        b4 = make_batch(4, seed=1)
        mean, var = net.get_conf_predict(*b4)
        good = mean.shape == (4, 3) and np.all(np.isfinite(mean)) and np.all(np.isfinite(var))
        ok &= check('restore+predict dropout', good,
                    'mean |F|=%s N, mean var=%s' % (np.round(np.asarray(np.linalg.norm(mean, axis=1)).ravel(), 3), np.round(var.mean(), 5)))
    tf.reset_default_graph()
    with tf.Session(config=config()) as sess:
        net = icra19.ScaledForceNet(sess, 64, 1)
        sess.run(tf.global_variables_initializer())
        tb = make_batch(64, seed=2)
        losses = []
        for _ in range(30):
            _, cost, _, _, _ = net.train_batch(*(tb + [1e-4]))
            losses.append(float(cost))
        ok &= check('train_batch x30 (synthetic)', np.all(np.isfinite(losses)),
                    'loss %.4f -> %.4f' % (losses[0], losses[-1]))
    print('[demo] RESULT: %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
