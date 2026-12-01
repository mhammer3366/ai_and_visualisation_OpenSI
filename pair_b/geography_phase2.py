"""Helpers for pair B, Phase II, Q1 and Q4 (Florian): image side vs. text side of StreetCLIP.

StreetCLIP predicts the country whose prompt embedding is closest to the image embedding.
To separate what the image encoder knows from what the prompts find, the same cached image
embeddings are also classified without any text:

    photo-average classifier   closest country average photo (own country without the image's own
                               1 x 1 degree cell, so an image is not matched with photos of the same place)
    linear probe               logistic regression on the image embeddings, trained on the other half
                               of the 1 x 1 degree cells (cross-fitted: every image is a test image once)

The notebook only calls these functions; plots are made in the notebook.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.spatial import cKDTree

MIN_IMAGES = 30          # a country needs this many images to get an average photo / probe class
MIN_OWN = 10             # own-country images left after removing the image's own cell
CELL_DEG = 1             # cell size in degrees (about 110 km north-south)
EARTH_KM = 6371.0


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (works on arrays)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def cell_ids(df, size=CELL_DEG):
    """Grid cell of every image, e.g. '48|16' for 48-49 N, 16-17 E."""
    lat = np.floor(df["latitude"] / size).astype(int).astype(str)
    lon = np.floor(df["longitude"] / size).astype(int).astype(str)
    return lat + "|" + lon


def cell_folds(df):
    """0 / 1 per image, fixed by the image's cell (same cell -> same fold, deterministic hash)."""
    return pd.Series(pd.util.hash_array(cell_ids(df).to_numpy(dtype=object)) % 2, index=df.index).astype(int)


def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _group_sums(X, codes, n_groups):
    """Sum and count of the rows of X per group code."""
    g = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(n_groups, len(codes)))
    return np.asarray(g @ X), np.asarray(g.sum(axis=1)).ravel()


# ---------------------------------------------------------------------------
# Q1.1 country average photos
# ---------------------------------------------------------------------------

def country_centroids(X, d, countries):
    """Normalized mean image embedding per country. X = embeddings of the rows of d (same order)."""
    codes = d["country_id"].map({c: i for i, c in enumerate(countries)}).values
    sums, counts = _group_sums(X, codes, len(countries))
    return normalize(sums / counts[:, None])


def centered_similarity(centroids):
    """Cosine similarity of country averages after removing the part all countries share
    (the 'average street photo'). Otherwise every pair looks similar."""
    c = normalize(centroids - centroids.mean(axis=0))
    return c @ c.T


def distance_matrix(countries, attrs):
    """Distance in km between the centre points of the countries."""
    lat = attrs.loc[countries, "center_lat"].astype(float).values
    lng = attrs.loc[countries, "center_lng"].astype(float).values
    return haversine_km(lat[:, None], lng[:, None], lat[None, :], lng[None, :])


def nearest_countries(sim, k=5):
    """Index of the k most similar other countries for every country."""
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    return np.argsort(-s, axis=1)[:, :k]


# ---------------------------------------------------------------------------
# Q1.2 / Q4.1 classifiers without text
# ---------------------------------------------------------------------------

def photo_average_classifier(X, d, countries):
    """Predict the country with the closest average photo.

    The own country's average leaves out the image's own cell, so the image is not compared
    with photos of the same place. Images with fewer than MIN_OWN own-country images outside
    their cell get no prediction (NaN). Returns a DataFrame with pred and the two similarities."""
    ci = {c: i for i, c in enumerate(countries)}
    codes = d["country_id"].map(ci).values
    sums, counts = _group_sums(X, codes, len(countries))
    centroids = normalize(sums / counts[:, None])

    key = pd.Categorical((d["country_id"] + "#" + cell_ids(d)).to_numpy(dtype=object))
    cell_sums, cell_counts = _group_sums(X, key.codes, len(key.categories))
    own = sums[codes] - cell_sums[key.codes]
    own_n = counts[codes] - cell_counts[key.codes]
    own = own / np.maximum(np.linalg.norm(own, axis=1, keepdims=True), 1e-12)

    scores = X @ centroids.T
    rows = np.arange(len(d))
    scores[rows, codes] = (X * own).sum(axis=1)
    pred = np.array(countries, dtype=object)[scores.argmax(axis=1)]
    pred[own_n < MIN_OWN] = None
    return pd.DataFrame({"pred": pred, "own_n": own_n}, index=d.index)


def cross_fitted_probe(X, d, countries, folds, steps=300, seed=0):
    """Linear probe (multinomial logistic regression) on the image embeddings.

    Trained on one fold of cells, applied to the other, and the other way round, so every image
    gets scores from a probe that never saw its cell. Classes are weighted 1 / size (big countries
    do not win by size, like the macro accuracy). Returns logits (n_images x n_countries);
    countries without training images in a fold get -inf there."""
    ci = {c: i for i, c in enumerate(countries)}
    y_all = torch.tensor(d["country_id"].map(ci).values)
    x_all = torch.tensor(X) * 20          # scale only changes how strong the small L2 penalty is
    out = np.zeros((len(d), len(countries)), dtype=np.float32)
    torch.manual_seed(seed)
    for f in (0, 1):
        train = torch.tensor((folds.values != f))
        test = ~train
        y = y_all[train]
        counts = torch.bincount(y, minlength=len(countries)).float()
        weight = torch.where(counts > 0, 1 / counts.clamp(min=1), torch.zeros_like(counts))
        weight = weight / weight[counts > 0].mean()
        probe = torch.nn.Linear(X.shape[1], len(countries))
        opt = torch.optim.LBFGS(probe.parameters(), lr=1, max_iter=steps, history_size=20,
                                line_search_fn="strong_wolfe")
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)

        def closure():
            opt.zero_grad()
            loss = loss_fn(probe(x_all[train]), y) + 1e-4 * (probe.weight ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            logits = probe(x_all[test]).numpy()
        logits[:, (counts == 0).numpy()] = -np.inf
        out[test.numpy()] = logits
    return out


def within_country_difference(df, value_cols, group_col, a, b, min_n=20):
    """Per country: mean of value_cols in group a minus group b (countries with >= min_n images in
    both). Returns (per-country table, summary with mean, 95 % CI and number of countries)."""
    n = df.groupby(["country_id", group_col]).size().unstack(fill_value=0)
    keep = n.index[(n.get(a, 0) >= min_n) & (n.get(b, 0) >= min_n)]
    part = df[df["country_id"].isin(keep)]
    means = part.groupby(["country_id", group_col])[value_cols].mean()
    diff = means.xs(a, level=group_col) - means.xs(b, level=group_col)
    summary = pd.DataFrame({"mean": diff.mean(), "ci": 1.96 * diff.std() / np.sqrt(len(diff)),
                            "countries": len(diff)})
    return diff, summary


# ---------------------------------------------------------------------------
# Q4.2 borders
# ---------------------------------------------------------------------------

def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def border_distance(d, attrs, countries):
    """For every image: the land neighbour with the closest photo and the distance to that photo (km).

    OSV-5M has no border lines, so the distance to the closest photo from the other country is used
    as the distance to the border (an upper bound: where there are few photos it is larger)."""
    points = _xyz(d["latitude"].values, d["longitude"].values)
    country = d["country_id"].to_numpy(dtype=object)
    rows = {c: np.where(country == c)[0] for c in countries}
    trees = {c: cKDTree(points[r]) for c, r in rows.items() if len(r)}
    dist = np.full(len(d), np.inf)
    other = np.full(len(d), None, dtype=object)
    for a in countries:
        for b in str(attrs.loc[a, "neighbors"]).split(";"):
            if b not in trees or b == a:
                continue
            chord, _ = trees[b].query(points[rows[a]])
            km = 2 * np.arcsin(np.clip(chord / 2, 0, 1)) * EARTH_KM
            closer = km < dist[rows[a]]
            dist[rows[a][closer]] = km[closer]
            other[rows[a][closer]] = b
    return pd.DataFrame({"border_km": dist, "other": other}, index=d.index)


def environment_side(b, folds, seed=0):
    """Environment-only baseline: guess the side of the border from climate + land cover alone.

    For each border (pair of countries), P(climate and land cover | side) is counted on the other
    fold of cells; the image goes to the side where its combination is more common (ties: coin flip).
    Near the border this should be close to 50 % if the landscape is the same on both sides."""
    rng = np.random.default_rng(seed)
    env = b["climate_name"].astype(str) + " / " + b["land_cover_name"].astype(str)
    out = np.zeros(len(b), dtype=bool)
    for f in (0, 1):
        tr = b[folds.loc[b.index].values != f].assign(env=env)
        te_mask = folds.loc[b.index].values == f
        te = b[te_mask].assign(env=env[te_mask])
        counts = tr.groupby(["pair", "env", "country_id"]).size()
        totals = tr.groupby(["pair", "country_id"]).size()
        rate = counts / totals.reindex(counts.index.droplevel("env")).values
        own = rate.reindex(list(zip(te["pair"], te["env"], te["country_id"]))).fillna(0).values
        oth = rate.reindex(list(zip(te["pair"], te["env"], te["other"]))).fillna(0).values
        out[te_mask] = np.where(own == oth, rng.random(len(te)) < 0.5, own > oth)
    return out


def share_by_sequence(df, col, by):
    """Mean of a 0/1 column per group, each camera sequence counted once, with a 95 % interval."""
    per_seq = df.groupby([by, "sequence"], observed=True)[col].mean()
    g = per_seq.groupby(level=0, observed=True)
    return pd.DataFrame({"share": g.mean(), "ci": 1.96 * g.std() / np.sqrt(g.count()),
                         "sequences": g.count()})
