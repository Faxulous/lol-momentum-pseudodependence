"""Stage 9 of 12 (boosting) - how much a gradient-boosted model (LightGBM) relies on the previous result, on the sample, split and
test games of forecast.py (train: seasons <= 2024; test: 2025-26, games 2 and later).  The model is tuned on the
last training season and fitted on two feature sets:
   rating   rating difference, side, game number, format
   +prev    rating + the previous result
Reports the change in mean log-loss from adding the previous result (team-clustered interval of lib.team_ci) and the
share of the TreeSHAP attribution that the previous result receives.  -> results.json["boosting"]
The same again with the 28 pre-game win-ratio inputs of Hitar-Garcia et al. (2023) added to both feature sets
(ratios.py, frozen at the start of the series).  -> results.json["boosting_ratios"]
stacking.py takes its boosted model from here: the tuned 'rating' settings of boosting_ratios, and GBM, STOP, VAL, BASE and ll.
Run: python boosting.py [--smoke]     (after forecast.py and ratios.py; --smoke: a 5% training subset, nothing written)
"""
import argparse, itertools, time
import numpy as np, pandas as pd
import lightgbm as lgb
from joblib import Parallel, delayed
from rich.console import Console
import lib as L
from ratios import COLS as HG, OUT as INPUTS

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SEED = 8
GRID = dict(num_leaves=[2, 4, 8, 16], learning_rate=[0.02, 0.05, 0.1], min_child_samples=[50, 100, 200])
TUNE = 2024                                # fit on seasons before TUNE, choose by log-loss on TUNE, refit on 2019-24
GBM = dict(n_estimators=1000, reg_lambda=1.0, verbose=-1, n_jobs=1)
JOBS = 12                                  # the fits of the tuning grid run side by side, one thread each
STOP = 20                                  # early-stopping rounds, on held-out training series
VAL = 0.10                                 # share of training series held out for early stopping (never test data)
BASE = ["elo", "side", "game", "bo5"]
BASES = {"boosting": BASE, "boosting_ratios": BASE + HG}   # results.json section -> the inputs both feature sets of that section start from
ADD = {"rating": [], "+prev": ["prev"]}


def ll(y, p): return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    np.random.seed(SEED); con = Console()
    D = L.load(); Y, S, M, N = D["Y"], D["S"], D["M"], D["N"]; season = D["season"]
    tr, te = season <= 2024, season >= 2025; ref = L.results()["forecast"]["test 2025-26, maps 2+"]
    g2 = np.zeros_like(M, bool); g2[:, 1:] = M[:, 1:] == 1; mk, tm = g2 & te[:, None], g2 & (season == TUNE)[:, None]   # games 2+: test, tuning season
    if (int(te.sum()), int(mk.sum())) != (ref["n_series"], ref["n_maps"]): raise ValueError("test games differ from forecast.py: rerun it")

    F = dict(elo=np.repeat(D["elo"][:, None], L.T, 1), side=S, game=np.tile(np.arange(1, L.T + 1.0), (N, 1)),
             bo5=np.repeat(D["bo5"][:, None].astype(float), L.T, 1), prev=L.lagw(Y, M))
    gi = np.argwhere(M == 1); H = pd.DataFrame({"game_id": D["gid"][M == 1]}).merge(pd.read_parquet(INPUTS), on="game_id", how="left", validate="1:1")
    if H[HG].isna().any().any(): raise ValueError("sample games without win-ratio inputs: rerun ratios.py")
    for c in HG: F[c] = np.zeros(M.shape); F[c][gi[:, 0], gi[:, 1]] = H[c].to_numpy()   # unplayed games stay 0 and are never read
    X = lambda fs, m: np.column_stack([F[c][m] for c in fs]); R = lambda sel: (M == 1) & sel[:, None]   # played games of the series sel
    sub = np.random.default_rng([SEED, 1]).random(N) < (0.05 if a.smoke else 1.0)   # own stream: gbm() draws its hold-out from seed

    def gbm(fs, fit, hp, seed=SEED):                                          # LightGBM on the series fit, early-stopped on a hold-out of them
        hold = np.random.default_rng(seed).random(N) < VAL
        return lgb.LGBMClassifier(random_state=seed, **GBM, **hp).fit(
            X(fs, R(fit & ~hold & sub)), Y[R(fit & ~hold & sub)], eval_X=X(fs, R(fit & hold)), eval_y=Y[R(fit & hold)],
            callbacks=[lgb.early_stopping(STOP, verbose=False)])

    grid = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())][: 4 if a.smoke else None]
    for sect, base in BASES.items():
        con.rule(f"{sect}: {len(base)} base inputs"); P, tuned, prev = {}, {}, {}
        for k, add in ADD.items():
            fs = base + add; t0 = time.time(); par = Parallel(n_jobs=JOBS, backend="threading")                  # LightGBM releases the GIL while fitting
            sc = par(delayed(lambda hp: ll(Y[tm], gbm(fs, season < TUNE, hp).predict_proba(X(fs, tm))[:, 1]).mean())(hp) for hp in grid)   # tuned per feature set
            tuned[k] = grid[int(np.argmin(sc))]; g = gbm(fs, tr, tuned[k]); P[k] = np.full(M.shape, 0.5); P[k][mk] = g.predict_proba(X(fs, mk))[:, 1]
            if "prev" in fs:
                j = fs.index("prev"); sv = np.abs(g.predict(X(fs, mk), pred_contrib=True)[:, :-1]).mean(0)       # TreeSHAP, log-odds; last column = base value
                prev[k] = dict(shap_share=float(sv[j] / sv.sum()), shap=dict(zip(fs, (sv / sv.sum()).tolist())), shap_rank=int((sv > sv[j]).sum() + 1), n_features=len(fs))
            con.print(f"  {k}: {len(fs)} inputs, tuned {tuned[k]}, {time.time() - t0:.0f} s")
        d = L.team_ci((ll(Y, P["+prev"]) * mk).sum(1), (ll(Y, P["rating"]) * mk).sum(1), mk.sum(1).astype(float), D, np.nonzero(mk.any(1))[0])   # team-clustered interval
        out = dict(test=dict(n_series=int(te.sum()), n_games=int(mk.sum())), tuned=tuned, config=dict(gbm=GBM, tune=TUNE),
                   gbm=dict(logloss={k: float(ll(Y, p)[mk].mean()) for k, p in P.items()}, diff={"+prev minus rating": d}, prev=prev))
        con.print("log-loss:", {k: round(v, 4) for k, v in out["gbm"]["logloss"].items()}, f"previous result added: {d['est']:.4f} [{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}]",
                  {n: round(x, 4) for n, x in prev["+prev"].items() if n != "shap"})
        if not a.smoke: L.merge_results(sect, out)


if __name__ == "__main__":
    main()
