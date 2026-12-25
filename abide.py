"""Do connectivity models of autism rely on the same connections across ABIDE sites?"""
import argparse
import time
import urllib.request
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

URL = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative"
PHENO = "Phenotypic_V1_0b_preprocessed1.csv"
TOP = 100


def download(url, path):
    if path.exists():
        return
    part = path.with_suffix(".part")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                part.write_bytes(r.read())
            part.replace(path)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5)


def select(data, per_class):
    """Quality-checked, low-motion subjects, equal numbers per class at each site."""
    download(f"{URL}/{PHENO}", data / PHENO)
    df = pd.read_csv(data / PHENO)
    df = df[(df.FILE_ID != "no_filename") & (df.qc_rater_1 == "OK")
            & (df.func_mean_fd >= 0) & (df.func_mean_fd < 0.2)]
    picked = []
    for _, site in df.groupby("SITE_ID"):
        n = min(site.DX_GROUP.value_counts().reindex([1, 2], fill_value=0).min(), per_class)
        if n >= 12:
            picked += [site[site.DX_GROUP == k].sample(n, random_state=0) for k in (1, 2)]
    return pd.concat(picked)


def connectivity(path):
    ts = np.loadtxt(path)                      # time x regions
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.nan_to_num(np.corrcoef(ts.T))
    iu = np.triu_indices(r.shape[0], 1)
    return np.arctanh(np.clip(r[iu], -0.999, 0.999))


def load(data, df, max_mb):
    X, keep, size = [], [], 0
    for n, fid in enumerate(df.FILE_ID):
        path = data / f"{fid}_rois_aal.1D"
        if size / 1e6 > max_mb:
            raise SystemExit("Data limit reached. Lower --per-class.")
        download(f"{URL}/Outputs/cpac/filt_noglobal/rois_aal/{path.name}", path)
        size += path.stat().st_size
        X.append(connectivity(path))
        if (n + 1) % 20 == 0 or n + 1 == len(df):
            print(f"{n + 1}/{len(df)} subjects, {size / 1e6:.0f} MB", flush=True)
    return np.array(X)


def logreg():
    return LogisticRegression(C=0.001, max_iter=2000)


def svm():
    return LinearSVC(C=0.0001, max_iter=20000)


def fit(model, X, y):
    return make_pipeline(StandardScaler(), model()).fit(X, y)


def top_edges(m):
    return set(np.argsort(np.abs(m[-1].coef_[0]))[-TOP:])


def overlap(sets):
    return np.mean([len(a & b) / len(a | b) for a, b in combinations(sets, 2)])


def leave_site_out(model, X, y, sites):
    scores, tops = {}, []
    for s in np.unique(sites):
        test = sites == s
        m = fit(model, X[~test], y[~test])
        scores[s] = balanced_accuracy_score(y[test], m.predict(X[test]))
        tops.append(top_edges(m))
    return scores, tops


def per_site_overlap(X, y, sites):
    """Separate model per site: no shared training data between the compared sets."""
    return overlap([top_edges(fit(logreg, X[sites == s], y[sites == s]))
                    for s in np.unique(sites)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--per-class", type=int, default=30)
    p.add_argument("--max-mb", type=float, default=140)
    p.add_argument("--permutations", type=int, default=100)
    a = p.parse_args()
    data, out = Path(a.data_dir), Path("results")
    data.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)

    df = select(data, a.per_class)
    sites = df.SITE_ID.to_numpy()
    y = (df.DX_GROUP == 1).astype(int).to_numpy()
    print(f"{len(df)} subjects from {len(set(sites))} sites")
    X = load(data, df, a.max_mb)

    rows = {}
    rows["logreg"], tops = leave_site_out(logreg, X, y, sites)
    rows["linear_svm"], _ = leave_site_out(svm, X, y, sites)
    confounds = df[["AGE_AT_SCAN", "SEX", "func_mean_fd"]].to_numpy(float)
    rows["age_sex_motion_only"], _ = leave_site_out(lambda: LogisticRegression(), confounds, y, sites)
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "per_site.csv")
    print("\nBalanced accuracy on held-out sites (chance = 0.50)")
    print(scores.round(3).to_string())
    print("\nMean:\n" + scores.mean().round(3).to_string())

    real = np.array([scores.logreg.mean(), overlap(tops), per_site_overlap(X, y, sites)])
    rng = np.random.default_rng(0)
    null = []
    for i in range(a.permutations):
        yp = y.copy()
        for s in np.unique(sites):             # shuffle labels within each site
            yp[sites == s] = rng.permutation(y[sites == s])
        sc, t = leave_site_out(logreg, X, yp, sites)
        null.append([np.mean(list(sc.values())), overlap(t), per_site_overlap(X, yp, sites)])
        if (i + 1) % 10 == 0:
            print(f"permutation {i + 1}/{a.permutations}", flush=True)
    null = np.array(null)
    pvals = (1 + (null >= real).sum(axis=0)) / (1 + len(null))
    summary = pd.DataFrame({"real": real, "shuffled_mean": null.mean(axis=0), "p": pvals},
                           index=["accuracy", "overlap_leave_site_out", "overlap_single_site"])
    summary.to_csv(out / "summary.csv")
    print("\nLogistic regression vs shuffled labels")
    print(summary.round(3).to_string())

    with open(data / f"{df.FILE_ID.iloc[0]}_rois_aal.1D") as f:
        rois = f.readline().replace("#", "").split()
    iu = np.triu_indices(len(rois), 1)
    counts = pd.Series([e for t in tops for e in t]).value_counts().head(30)
    pd.DataFrame({"aal_a": [rois[iu[0][e]] for e in counts.index],
                  "aal_b": [rois[iu[1][e]] for e in counts.index],
                  "folds": counts.values}).to_csv(out / "stable_edges.csv", index=False)


if __name__ == "__main__":
    main()
