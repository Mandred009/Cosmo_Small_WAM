import math

import numpy as np
import torch.nn as nn

from utils import axisangle2quat, count_params, quat2axisangle, split_episodes


def test_quat_axisangle_round_trip():
    rng = np.random.default_rng(0)
    vec = rng.normal(size=(128, 3)).astype(np.float32)
    quat = axisangle2quat(vec)
    assert quat.shape == (128, 4)
    # Quaternions q and -q represent the same rotation.
    recovered = axisangle2quat(quat2axisangle(quat))
    dot = np.abs(np.sum(quat * recovered, axis=-1))
    assert np.allclose(dot, 1.0, atol=1e-5)


def test_quat_reference_cases():
    identity = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    assert np.allclose(quat2axisangle(identity), 0.0, atol=1e-6)

    half_pi_z = np.array([0.0, 0.0, math.pi / 2], dtype=np.float32)
    quat = axisangle2quat(half_pi_z)
    assert math.isclose(float(quat[3]), math.cos(math.pi / 4), rel_tol=0, abs_tol=1e-6)
    assert np.allclose(quat[:3], [0.0, 0.0, math.sin(math.pi / 4)], atol=1e-6)


def test_split_episodes_deterministic_and_disjoint():
    files = [f"episode_{i}.npz" for i in range(10)]
    train_a, val_a = split_episodes(files, fraction=0.2, seed=7)
    train_b, val_b = split_episodes(files, fraction=0.2, seed=7)

    assert train_a == train_b
    assert val_a == val_b
    assert set(train_a).isdisjoint(val_a)
    assert sorted(train_a + val_a) == sorted(files)
    assert len(train_a) >= 1
    assert len(val_a) >= 1


def test_split_episodes_fraction_zero_returns_all_train():
    files = [f"episode_{i}.npz" for i in range(5)]
    train, val = split_episodes(files, fraction=0.0, seed=3)
    assert train == sorted(files)
    assert val == []


def test_count_params_tiny_module():
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    counts = count_params(model)

    assert set(counts) == {"0", "1", "2", "total", "trainable"}
    assert counts["0"] == 16  # 3*4 weights + 4 biases
    assert counts["1"] == 0
    assert counts["2"] == 10  # 4*2 weights + 2 biases
    assert counts["total"] == 26
    assert counts["trainable"] == 26
