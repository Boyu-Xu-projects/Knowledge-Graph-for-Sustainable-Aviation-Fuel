"""Joint regression with frozen MiniLM features and grouped model selection."""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

TARGETS = ("conversion", "selectivity")
BASE_FIELDS = ("Reaction mode", "Feedstock category", "Feedstock", "Catalyst")
FIELDS = {
    "with_product": BASE_FIELDS + ("Product category", "Product"),
    "without_product": BASE_FIELDS,
}
# Ordering also defines the deterministic tie break for validation MAE.
CONFIGS = {
    "full_standard": (None, (80, 50)),
    "full_short": (None, (40, 25)),
    "pca8_standard": (8, (80, 50)),
    "pca8_short": (8, (40, 25)),
}
DEFAULT_VECTORS = Path(__file__).with_name("minilm_embeddings.npz")


def _descriptions(frame, fields):
    return frame[list(fields)].astype(str).agg(" | ".join, axis=1).tolist()


def _labels(frame, fields):
    # Reaction mode is part of the query only. Preserve first occurrence order.
    values = pd.concat([frame[f].astype(str) for f in fields if f != "Reaction mode"])
    return [s.strip() for s in pd.unique(values) if s.strip().lower() not in {"", "none", "nan"}]


def load_embeddings(frame, cache=DEFAULT_VECTORS, encoder=None):
    """Obtain unit vectors for distinct strings, with no outcome values as inputs."""
    texts = set()
    for fields in FIELDS.values():
        texts.update(_descriptions(frame, fields))
        texts.update(_labels(frame, fields))
    texts = sorted(texts)
    if encoder is not None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(encoder, device="cpu")
        matrix = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    else:
        with np.load(cache, allow_pickle=False) as source:
            stored = dict(zip(source["texts"], source["embeddings"], strict=True))
            if missing := set(texts).difference(stored):
                raise ValueError(f"{len(missing)} missing text vectors. Use --encoder to rebuild.")
            matrix = np.stack([stored[text] for text in texts])
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape != (len(texts), 384) or not np.allclose(
        np.linalg.norm(matrix, axis=1), 1.0, atol=1e-3
    ):
        raise ValueError("Expected finite, normalized 384-dimensional text embeddings.")
    return dict(zip(texts, matrix, strict=True))


def features(frame, train, test, fields, vectors):
    """Fit imputation, scaling and the retrieval pool on the active training rows."""
    raw = frame[["temp", "pres", "time"]].to_numpy(dtype=np.float32)
    medians = np.nanmedian(raw[train], axis=0)
    if not np.isfinite(medians).all():
        raise ValueError("A condition is missing throughout a training fold.")
    raw = np.where(np.isnan(raw), medians, raw)
    numeric = StandardScaler().fit(raw[train]).transform(raw)
    queries = np.stack([vectors[s] for s in _descriptions(frame, fields)])
    pool = np.stack([vectors[s] for s in _labels(frame.iloc[train], fields)])
    # Dot products of normalized vectors are cosine similarities.
    k = min(len(pool), 5)
    nearest = np.argpartition(queries @ pool.T, -k, axis=1)[:, -k:]
    context = pool[nearest].mean(axis=1)
    x = np.column_stack((numeric, context)).astype(np.float32)
    return x[train], x[test]


def _uniform(rng, shape, bound):
    """Use the reference CPU float32 initialization stream."""
    draws = rng.randint(0, 2**32, size=shape, dtype=np.uint32)
    unit = (draws & 0xffffff).astype(np.float32) / np.float32(2**24)
    bound = np.float32(bound)
    return unit * np.float32(2 * bound) - bound


def _batch_order(rng, n):
    # Match CPU DataLoader seed consumption and both sampler permutations.
    rng.randint(0, 2**32, size=2, dtype=np.uint32)
    draws = rng.randint(0, 2**32, size=n - 1, dtype=np.uint32)
    indices = np.arange(n)
    for i, draw in enumerate(draws):
        j = i + int(draw) % (n - i)
        indices[i], indices[j] = indices[j], indices[i]
    rng.randint(0, 2**32, size=n - 1, dtype=np.uint32)
    return indices


def _fit_predict(x_train, x_test, outcomes, config, seed):
    components, epochs = CONFIGS[config]
    if components is not None:
        pca = PCA(n_components=components, svd_solver="full")
        reduced_train = pca.fit_transform(x_train[:, 3:])
        reduced_test = pca.transform(x_test[:, 3:])
        x_train = np.column_stack((x_train[:, :3], reduced_train)).astype(np.float32)
        x_test = np.column_stack((x_test[:, :3], reduced_test)).astype(np.float32)

    observed = np.isfinite(outcomes).astype(np.float32)
    targets = np.nan_to_num(outcomes / 100)
    init = np.random.RandomState(seed)
    params = []
    for inputs, outputs in [(x_train.shape[1], 128), (128, 64), (64, 2)]:
        limit = 1 / np.sqrt(inputs)
        params.append(_uniform(init, (outputs, inputs), limit).T.copy())
        params.append(_uniform(init, (outputs,), limit))

    def forward(x):
        h1 = np.maximum(x @ params[0] + params[1], 0)
        h2 = np.maximum(h1 @ params[2] + params[3], 0)
        return h1, h2, expit(h2 @ params[4] + params[5])

    # The phases share network parameters. Adam moments and step counts restart.
    for phase, (count, rate) in enumerate(zip(epochs, (0.001, 0.0005), strict=True)):
        rng = np.random.RandomState(seed + phase * 10000)
        first = [np.zeros_like(p) for p in params]
        second = [np.zeros_like(p) for p in params]
        step = 0
        for _ in range(count):
            order = _batch_order(rng, len(x_train))
            for start in range(0, len(order), 32):
                ids = order[start:start + 32]
                x, y, mask = x_train[ids], targets[ids], observed[ids]
                h1, h2, pred = forward(x)
                # Differentiate masked MSE over the available targets in this batch.
                g3 = (2 / max(mask.sum(), 1)) * (pred - y) * mask * pred * (1 - pred)
                g2 = (g3 @ params[4].T) * (h2 > 0)
                g1 = (g2 @ params[2].T) * (h1 > 0)
                grads = (x.T @ g1, g1.sum(axis=0), h1.T @ g2, g2.sum(axis=0),
                         h2.T @ g3, g3.sum(axis=0))
                step += 1
                for param, grad, m, v in zip(params, grads, first, second, strict=True):
                    m *= 0.9
                    m += 0.1 * grad
                    v *= 0.999
                    v += 0.001 * (grad * grad)
                    corrected_m = m / (1 - 0.9**step)
                    corrected_v = v / (1 - 0.999**step)
                    param -= rate * corrected_m / (np.sqrt(corrected_v) + 1e-8)
    result = forward(x_test)[2] * 100
    if not np.isfinite(result).all() or result.min() < 0 or result.max() > 100:
        raise FloatingPointError("Invalid predictions.")
    return result


def _partition(frame, vectors, assignment, repeat, fold, fixed):
    group = assignment.publication_group.to_numpy()
    train = np.flatnonzero(assignment.fold != fold)
    test = np.flatnonzero(assignment.fold == fold)
    if set(group[train]).intersection(group[test]):
        raise ValueError("Outer split contains a shared publication.")
    y = frame[list(TARGETS)].to_numpy(dtype=np.float32)
    seed = 42 + 1000 * repeat + fold
    splits, inner_rows, scores, records = [], [], [], []
    if not fixed:
        splitter = GroupKFold(n_splits=3, shuffle=True, random_state=seed)
        for i, (a, b) in enumerate(splitter.split(train, groups=group[train]), 1):
            fit, valid = train[a], train[b]
            if set(group[fit]).intersection(group[valid]):
                raise ValueError("Inner split contains a shared publication.")
            splits.append((i, fit, valid))
            inner_rows.extend((repeat, fold, i, frame.index[j], group[j]) for j in valid)

    for name, fields in FIELDS.items():
        selected = "full_standard"
        if not fixed:
            errors = {cfg: [] for cfg in CONFIGS}
            for i, fit, valid in splits:
                use = np.isfinite(y[valid, 1])
                x, z = features(frame, fit, valid, fields, vectors)
                for cfg in CONFIGS:
                    pred = _fit_predict(x, z, y[fit], cfg, seed + 100000 * i)
                    errors[cfg].extend(abs(pred[use, 1] - y[valid[use], 1]).tolist())
            expected = np.isfinite(y[train, 1]).sum()
            if not expected or any(len(v) != expected for v in errors.values()):
                raise ValueError("Incomplete selectivity coverage during inner validation.")
            loss = {cfg: np.mean(v) for cfg, v in errors.items()}
            selected = min(loss, key=loss.get)
            scores.extend((name, repeat, fold, cfg, v, cfg == selected) for cfg, v in loss.items())
        x, z = features(frame, train, test, fields, vectors)
        preds = _fit_predict(x, z, y[train], selected, seed)
        for k, idx in enumerate(test):
            for j, target in enumerate(TARGETS):
                if np.isfinite(y[idx, j]):
                    records.append((name, repeat, fold, frame.index[idx], target,
                                    float(frame.at[frame.index[idx], target]), float(preds[k, j])))
    return records, scores, inner_rows


def run_dnn(frame, folds, vectors, jobs=1, fixed=False):
    """Refit both product variants on each held-out publication fold."""
    partitions = []
    for repeat, split in folds.groupby("repeat"):
        assignment = split.set_index("row_id").loc[frame.index]
        for fold in sorted(assignment.fold.unique()):
            partitions.append((assignment, int(repeat), int(fold)))
    results = Parallel(n_jobs=jobs, backend="loky")(
        delayed(_partition)(frame, vectors, a, r, f, fixed) for a, r, f in partitions
    )
    columns = [
        ["model", "repeat", "fold", "row_id", "target", "actual", "predicted"],
        ["model", "repeat", "fold", "setting", "inner_selectivity_mae", "selected"],
        ["repeat", "outer_fold", "inner_fold", "row_id", "publication_group"],
    ]
    return tuple(pd.DataFrame([row for result in results for row in result[i]], columns=cols)
                 for i, cols in enumerate(columns))
