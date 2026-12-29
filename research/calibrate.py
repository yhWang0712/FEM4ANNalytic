"""Fit twelve shared elastic joint coefficients to the frozen full-FEM spectra and fields."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy import linalg, optimize

from hybrid import match
from research.contact_basis import CACHE, OUT, dataset, digest, reconstruct, save, store


NAMES = [f"{part}_{axis}" for part in ("screw", "capacitor", "inductor", "chip")
         for axis in ("xy", "z", "rotation")]
# Four six-axis ports per type. Keep the known torsion-to-bending ratio.
GROUP = np.repeat(np.arange(4)*3, 24) + np.tile([0, 0, 1, 2, 2, 2], 16)
INITIAL = np.array([.7, 1.4, .65, 1.4, .7, 1.5, .65, 1.35, .7, 1.5, .65, 1.35])
PENALTIES = (0., 1e-4, 1e-3)
FTOL, STOL = .01, .05


def load(row):
    with np.load(CACHE/(row["layout_id"]+"_system.npz")) as d:
        return dict(d)


def predict(d, log_scale, jac=False):
    """Exact full-field mass overlaps via the precomputed U_FEM.T M T."""
    springs = d["springs"] * np.exp(log_scale[GROUP])
    left, right = np.arange(96), d["right"]
    K = d["K0"].copy()
    K[left, left] += springs
    K[right, right] += springs
    K[left, right] -= springs
    K[right, left] -= springs
    w, V = linalg.eigh(K, d["M"], driver="gvd")
    if w[0] <= 0:
        raise ArithmeticError("Nonpositive reduced eigenvalue")
    f = np.sqrt(w)/(2*np.pi)
    cross = d["cross"] @ V
    idx, rot, score = match(d["hz"], f[:28], cross[:, :28])
    diag = cross[np.arange(20), idx]
    relative = f[idx]/d["hz"]-1
    mac = diag**2
    if mac.max() > 1+1e-6:
        raise ArithmeticError("Mass-weighted MAC above unity")
    if not jac:
        return idx, relative, mac, score, V[:, idx] @ rot

    # The frozen training set has no repeated roots. Never differentiate a tied pair.
    gaps = w[idx, None]-w[None, :]
    gaps[np.arange(20), idx] = np.inf
    if np.any(abs(gaps) < 1e-8*w[idx, None]) or np.any(np.diff(d["hz"]) <= 1e-5*d["hz"][:-1]):
        raise ArithmeticError("Repeated training root requires a subspace derivative")
    # dK/dlog(k) is a sum of rank-one spring contributions. Sum over the
    # complete reduced spectrum for eigenvector derivatives, not just 28 candidates.
    B = V[left]-V[right]
    factor = B[:, idx].T*springs
    dw = factor*B[:, idx].T
    dc = factor*((cross/gaps) @ B.T)
    incidence = np.eye(12)[GROUP]
    df = (dw @ incidence)*((1+relative)/(2*w[idx]))[:, None]
    shape = np.sqrt(np.maximum(1-mac, 1e-14))
    ds = (-diag/shape)[:, None]*(dc @ incidence)
    return np.r_[relative/FTOL, shape/np.sqrt(STOL)], np.vstack([df/FTOL, ds/np.sqrt(STOL)])


def training_problem(train, penalty, history, warmup=False):
    last = None
    def evaluate(x):
        nonlocal last
        if last is not None and np.array_equal(last[0], x):
            return last[1:]
        pairs = [predict(d, x, True) for d in train]
        scale = np.sqrt(len(train)*20)
        data = np.concatenate([p[0] for p in pairs])/scale
        J = np.vstack([p[1] for p in pairs])/scale
        # Warm start on frequencies. Then robustify shape errors near mode crossings:
        # rho(t) = c² log(1 + t²/c²), with c at 1-MAC = 0.001.
        mask = np.arange(len(data)) % 40 >= 20
        if warmup:
            data[mask] = 0
            J[mask] = 0
        else:
            c = np.sqrt(.001/STOL)/scale
            t = data[mask]/c
            r = np.sqrt(np.log1p(t*t))
            data[mask] = c*r
            J[mask] *= (t/((1+t*t)*r))[:, None]
        weight = np.sqrt(penalty/12)
        res = np.r_[data, weight*(x-np.log(INITIAL))]
        history.append([penalty, len(history), data@data, res@res, *np.exp(x)])
        last = (x.copy(), res, np.vstack([J, weight*np.eye(12)]))
        return last[1:]
    return evaluate


def fit(train, penalty, start, history, warmup=False):
    evaluate = training_problem(train, penalty, history, warmup)
    result = optimize.least_squares(lambda x: evaluate(x)[0], start,
                                    jac=lambda x: evaluate(x)[1],
                                    bounds=(np.log(INITIAL/2), np.log(INITIAL*2)),
                                    max_nfev=80, ftol=1e-6, xtol=1e-5, gtol=1e-11)
    if not result.success:
        raise ArithmeticError(result.message)
    print("penalty", penalty, "evaluations", result.nfev, "cost", result.cost,
          "multipliers", np.exp(result.x).round(4), flush=True)
    return result


def metrics(data, x):
    out = []
    for d in data:
        idx, rel, mac, score, _ = predict(d, x)
        out.append(np.column_stack([np.arange(1, 21), idx+1, d["hz"], d["hz"]*(1+rel),
                                    100*rel, mac, score]))
    return np.array(out)


def loss(m):
    return np.mean((m[:, :, 4]/(100*FTOL))**2+(1-m[:, :, 6])/STOL)


def write_csv(name, header, records):
    with (OUT/name).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(records)


def calibrate(groups):
    train = [load(r) for r in groups["train"]]
    validation = [load(r) for r in groups["validation"]]
    candidates, history = [], []
    starts = [fit(train, 1e-4, np.log(x), [], True).x for x in (INITIAL, np.sqrt(INITIAL))]
    for penalty in PENALTIES:
        first = fit(train, penalty, starts[0], history)
        second = fit(train, penalty, starts[1], [])
        result, alternative = sorted((first, second), key=lambda r: r.cost)
        val = loss(metrics(validation, result.x))
        candidates.append((val, penalty, result, alternative))
    val, penalty, best, alternative = min(candidates, key=lambda c: c[0])
    singular = linalg.svdvals(best.jac[:-12])
    ref = train[0]["springs"].reshape(4, 4, 6)[:, 0, [0, 2, 3]].ravel()
    write_csv("parameters.csv", ["group", "reference", "initial", "fitted", "ratio",
                                 "alternate_fit_ratio", "sensitivity_norm"],
              zip(NAMES, ref, ref*INITIAL, ref*np.exp(best.x), np.exp(best.x), np.exp(alternative.x),
                  np.linalg.norm(best.jac[:-12], axis=0)))
    write_csv("history.csv", ["penalty", "evaluation", "data_loss", "objective", *NAMES], history)
    freeze = dict(selected_penalty=penalty, val_loss=val, validation_scores=[
        dict(penalty=p, loss=v) for v, p, _, _ in candidates], scales=np.exp(best.x).tolist(),
        initial=INITIAL.tolist(), singular_values=singular.tolist(),
        builder=digest(CACHE/"config.json"), code=digest(Path(__file__)),
        train_ids=[r["layout_id"] for r in groups["train"]])
    save(OUT/"frozen.json", freeze)
    print("Frozen before test:", penalty, val, singular, flush=True)
    return freeze


def report(groups, freeze):
    methods = {"initial": INITIAL, "nominal": np.ones(12), "fitted": np.array(freeze["scales"])}
    details, aggregate, summary = [], [], []
    for split, rows in groups.items():
        data = [load(r) for r in rows]
        for method, scales in methods.items():
            m = metrics(data, np.log(scales))
            err, score = abs(m[:, :, 4]), m[:, :, 6]
            mean, peak, worst = err.mean(1), err.max(1), score.min(1)
            ok = (mean <= 1) & (peak <= 3) & (worst >= .95)
            summary.append([split, method, len(rows), err.mean(), np.percentile(mean, 95),
                            err.max(), score.min(), score.mean(), int(ok.sum()), loss(m)])
            for i, r in enumerate(rows):
                key = [split, r["family_id"], r["layout_id"], method]
                aggregate.append([*key, mean[i], peak[i], worst[i], int(ok[i])])
                details.extend([*key, *mode] for mode in m[i])
            if split == "test" and method == "fitted":
                i, j = np.unravel_index(score.argmin(), score.shape)
                _, _, _, _, v = predict(data[i], np.log(scales))
                store(OUT/"worst.npz", layout_id=rows[i]["layout_id"], mode=j+1,
                      cb=reconstruct(rows[i], v), metrics=m[i])
    keys = ["split", "family", "layout", "method"]
    write_csv("modes.csv", keys+["mode", "cb_mode", "fem_hz", "cb_hz", "error_pct", "MAC", "min_cos2"], details)
    write_csv("layouts.csv", keys+["mean_pct", "max_pct", "min_cos2", "passed"], aggregate)
    write_csv("summary.csv", ["split", "method", "layouts", "mean_pct", "p95_layout_mean_pct",
                              "max_pct", "min_cos2", "mean_cos2", "passed", "loss"], summary)
    for r in summary:
        print(*r)


if __name__ == "__main__":
    rows = dataset()
    if (OUT/"frozen.json").exists():
        raise FileExistsError("Frozen calibration exists; do not refit against the same blind split")
    groups = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
    report(groups, calibrate(groups))
