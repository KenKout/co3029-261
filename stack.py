"""Combine the nested ridge anchor and the other model families with Minimax."""

from collections import Counter
import hashlib

import numpy as np
from scipy.optimize import nnls
from sklearn.preprocessing import StandardScaler

from settings import STACK

CPU_FAMILY = "clean_cpu"
EPS = 1e-12


def fit_constrained_ridge(features, targets, scales, is_cpu, cap, penalty):
    """Fit nonnegative ridge weights subject to a cap on the CPU weight share."""
    means = features.mean(axis=0)
    target_mean = float(np.mean(targets))
    x = features - means
    y = targets - target_mean
    strength = np.sqrt(penalty)
    weights = np.zeros(features.shape[1], dtype=np.float64)

    # A branch needs a positive signal. Otherwise it could get weight just
    # to make room for CPU branches under the share cap.
    cpu = np.flatnonzero(is_cpu)
    other = np.flatnonzero(~is_cpu)
    active = np.ones(features.shape[1], dtype=bool)
    if len(other):
        system = np.vstack([x[:, other], strength * np.eye(len(other))])
        supported, _ = nnls(system, np.concatenate([y, np.zeros(len(other))]), maxiter=20000)
        active[other] = (supported > EPS) & ((x[:, other].T @ y) > EPS)
    if len(cpu):
        active[cpu] = (x[:, cpu].T @ y) > EPS
    if cap <= EPS:
        active &= ~is_cpu

    columns = np.flatnonzero(active)
    if not len(columns):
        return weights, target_mean
    selected_cpu = is_cpu[columns]
    system = np.vstack([x[:, columns], strength * np.eye(len(columns))])
    rhs = np.concatenate([y, np.zeros(len(columns))])
    fitted, _ = nnls(system, rhs, maxiter=20000)

    if selected_cpu.any() and not selected_cpu.all() and cap < 1.0 - EPS:
        # Find the smallest penalty on the CPU share that satisfies the cap.
        constraint = np.where(selected_cpu, (1.0 - cap) * scales[columns], -cap * scales[columns])

        def solve(multiplier):
            adjusted = np.concatenate([y, -(multiplier / strength) * constraint])
            return nnls(system, adjusted, maxiter=20000)[0]

        if float(constraint @ fitted) > EPS:
            lower, upper = 0.0, 1.0
            while float(constraint @ solve(upper)) > 0.0 and upper < 1e9:
                upper *= 2.0
            for _ in range(60):
                middle = (lower + upper) * 0.5
                if float(constraint @ solve(middle)) > 0.0:
                    lower = middle
                else:
                    upper = middle
            fitted = solve(upper)

    weights[columns] = fitted
    return weights, target_mean - float(means @ weights)


def minimax_scores(oof_gain, labels, test_gain, oof_anchor, test_anchor, groups, families):
    """Fit the non-anchor block, calibrate its score scale, then blend it with the anchor."""
    anchor = StandardScaler().fit(oof_anchor[:, None]).transform(test_anchor[:, None])[:, 0]
    if STACK.anchor_weight >= 1.0 - EPS:
        return anchor
    sizes = Counter(families)
    scales = np.array([(1.0 / sizes[family]) ** STACK.family_size_power for family in families])
    is_cpu = np.array([family == CPU_FAMILY for family in families])
    min_anchor_weight = 1.0 - STACK.max_cpu_weight
    anchor_weight = max(STACK.anchor_weight, min_anchor_weight) if is_cpu.all() else STACK.anchor_weight
    cap = min(1.0, STACK.max_cpu_weight / max(1.0 - anchor_weight, EPS))
    targets = (np.asarray(labels, dtype=np.float64) - 1.0) / 4.0

    scaler = StandardScaler().fit(oof_gain)
    train = scaler.transform(oof_gain) * scales
    test = scaler.transform(test_gain) * scales
    weights, bias = fit_constrained_ridge(train, targets, scales, is_cpu, cap, STACK.ridge_penalty)
    shares = np.maximum(weights * scales, 0.0)
    total = float(shares.sum())
    if total <= EPS:
        return anchor
    if float(shares[~is_cpu].sum()) <= EPS:
        anchor_weight = max(STACK.anchor_weight, min_anchor_weight)
    if anchor_weight >= 1.0 - EPS:
        return anchor
    cpu_weight = (1.0 - anchor_weight) * float(shares[is_cpu].sum()) / total
    if cpu_weight > STACK.max_cpu_weight + 1e-9:
        raise ValueError("The model weights exceed the CPU share cap.")

    # Related papers share a fold. Held-out scores set the scale of this block.
    n_folds = STACK.calibration_folds
    fold_ids = np.array([int(hashlib.md5(group.encode()).hexdigest()[:8], 16) % n_folds for group in groups])
    held_out = np.zeros(len(labels), dtype=np.float64)
    covered = np.zeros(len(labels), dtype=bool)
    for fold in range(n_folds):
        validation = fold_ids == fold
        training = ~validation
        if not validation.any() or not training.any():
            continue
        fold_scaler = StandardScaler().fit(oof_gain[training])
        penalty = STACK.ridge_penalty * (float(training.sum()) / len(labels))
        fold_weights, fold_bias = fit_constrained_ridge(
            fold_scaler.transform(oof_gain[training]) * scales, targets[training], scales, is_cpu, cap, penalty,
        )
        held_out[validation] = (fold_scaler.transform(oof_gain[validation]) * scales) @ fold_weights + fold_bias
        covered[validation] = True

    reference = held_out if covered.all() and float(np.std(held_out)) > EPS else train @ weights + bias
    predictions = test @ weights + bias
    calibrated = StandardScaler().fit(reference[:, None]).transform(predictions[:, None])[:, 0]
    return anchor_weight * anchor + (1.0 - anchor_weight) * calibrated


def priorities(oof_gain, labels, test_gain, oof_anchor, test_anchor, groups, families, is_front_matter):
    """Give positive priorities to the highest-ranked papers."""
    keep = round(STACK.keep_fraction * len(test_gain))
    output = np.zeros(len(test_gain))
    if keep == 0:
        return output
    scores = minimax_scores(oof_gain, labels, test_gain, oof_anchor, test_anchor, groups, families)
    scale = float(np.std(scores))
    rank = (scores - float(np.mean(scores))) / scale if scale > EPS else np.zeros_like(scores)
    if is_front_matter.any() and not is_front_matter.all():
        rank[is_front_matter] = float(np.min(rank[~is_front_matter])) - 2.0
    selected = np.argsort(-rank, kind="stable")[:keep]
    output[selected] = rank[selected] - float(np.min(rank[selected])) + 1.0
    return output
