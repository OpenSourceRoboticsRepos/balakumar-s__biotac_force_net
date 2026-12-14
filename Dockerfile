# biotac_force_net (ICRA 2019, "Robust Learning of Tactile Force Estimation through Robot Interaction")
# Python 2.7 + TensorFlow 1.15 (CPU), as the code uses Python 2 print statements and tf.contrib.
#
# Build:  docker build -t osrr/balakumar-s__biotac_force_net:demo .
# Run:    docker run --rm osrr/balakumar-s__biotac_force_net:demo
#
# The demo restores the three bundled checkpoints (tf_models/), runs inference on a
# synthetic batch through the repo's own preprocessing, and runs 30 training steps on
# synthetic data. It prints "[demo] RESULT: PASS". The paper's dataset is no longer public,
# so accuracy cannot be evaluated. To retrain with the original data, put it in
# tf_dataset/ and run scripts/train_force_network.py (see README.md).
FROM python:2.7.18-slim-buster

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 \
    TF_CPP_MIN_LOG_LEVEL=2 CUDA_VISIBLE_DEVICES= BT_REPO=/opt/biotac_force_net
RUN pip install numpy==1.16.6 scipy==1.2.3 tensorflow==1.15.0 tfquaternion==0.1.6 \
    matplotlib==2.2.5 protobuf==3.17.3 grpcio==1.26.0 h5py==2.10.0

COPY . /opt/biotac_force_net
RUN useradd -m bt
USER bt
WORKDIR /opt/biotac_force_net
CMD ["python", "docker/check_models.py"]
