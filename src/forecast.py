"""Stage 6 of 12 (forecast) - out-of-sample predictive check.  Train: seasons <= 2024.  Test: 2025-26, maps 2 and later.
   (i)   static Elo, i.i.d. maps:         logit P = d*elo + beta*side                       (no information from the series)
   (ii)  naive momentum logit:            logit P = d*elo + beta*side + b*w
   (iii) i.i.d. maps + Bayesian updating: logit P = d*elo + beta*side + u, u ~ N(0, sigma^2), posterior of u given the maps so far
   (iv)  (iii) + momentum:              logit P = d*elo + beta*side + b*w + u
   All parameters are estimated on the training seasons only and frozen.  Differences in mean log-loss with series-
   team-clustered intervals (lib.team_ci; parameter uncertainty not propagated).
   -> results.json["forecast"]
Run: python forecast.py
"""
import lib as L
import numpy as np, pandas as pd

D = L.load(); Y, S, M, N = D["Y"], D["S"], D["M"], D["N"]; season = D["season"]
XS = L.design(D, side="common"); NMC = L.names(D, "common"); ELO, SIDE, ONE, W = XS; N0 = NMC[:3]   # one common side effect: a test season's own is not known when forecasting; every model has the intercept of the game-1 blue team
tr = season <= 2024; te = season >= 2025
R = dict(train=dict(n_series=int(tr.sum()), n_maps=int(M[tr].sum())), test=dict(n_series=int(te.sum()), n_maps_2plus=int(M[te][:, 1:].sum())))
sub = lambda Xs, k: [x[k] for x in Xs]
f0 = L.logit_fit(Y[tr], M[tr], sub(XS[:3], tr), N0)
f1 = L.logit_fit(Y[tr], M[tr], sub(XS, tr), NMC)
ft = L.logit_fit(Y[season == 2024], M[season == 2024], sub(XS, season == 2024), NMC)   # (ii) on the 2024 season alone: like-for-like reference for the model's estimate in stacking.py (Section 6)
f2 = L.re_fit(Y[tr], M[tr], sub(XS[:3], tr), N0, starts=(0.5, 1.0))
f3 = L.re_fit(Y[tr], M[tr], sub(XS, tr), NMC, starts=(0.5, 1.0))
R["fits"] = {"(i) static Elo": {k: v[:2] for k, v in f0["coef"].items()}, "(ii) naive momentum": {k: v[:2] for k, v in f1["coef"].items()}, "(ii) naive momentum, 2024 season": {k: v[:2] for k, v in ft["coef"].items()},
             "(iii) i.i.d. + updating": dict(f2["coef"], sigma=f2["sigma"]), "(iv) updating + momentum": dict(f3["coef"], sigma=f3["sigma"])}
c0 = np.array(f0["x"]); c1 = np.array(f1["x"]); c2 = np.array(f2["x"]); c3 = np.array(f3["x"])
P = {}
B = lambda c: c[0] * ELO + c[1] * SIDE + c[2] * ONE                # rating, side and intercept
P["(i) static Elo"] = L.expit(B(c0))
P["(ii) naive momentum"] = L.expit(B(c1) + c1[3] * W)
P["(iii) i.i.d. + updating"], _ = L.re_predict(Y, M, B(c2), sigma=float(np.exp(c2[3])))
P["(iv) updating + momentum"], _ = L.re_predict(Y, M, B(c3) + c3[3] * W, sigma=float(np.exp(c3[4])))
# reference: the same updating model with the momentum fixed at +0.10, about half the pooled-logit value (not used in the paper)
P["(v) updating + momentum fixed at +0.10"], _ = L.re_predict(Y, M, B(c2) + 0.10 * W, sigma=float(np.exp(c2[3])))
names = list(P)


def evaluate(sel, label):
    mk = (M[:, 1:] == 1) & sel[:, None]
    y = Y[:, 1:]
    ll = {k: -(y * np.log(P[k][:, 1:]) + (1 - y) * np.log(1 - P[k][:, 1:])) * mk for k in names}
    br = {k: ((P[k][:, 1:] - y) ** 2) * mk for k in names}
    nm = mk.sum(1).astype(float); idx = np.nonzero(sel)[0]
    tot = {k: ll[k].sum(1) for k in names}
    out = dict(n_series=int(sel.sum()), n_maps=int(mk.sum()), logloss={k: float(tot[k].sum() / nm.sum()) for k in names}, brier={k: float(br[k].sum() / nm.sum()) for k in names})
    # calibration with respect to the previous result: predicted vs realised P(previous winner wins)
    pw = Y[:, :-1] == 1
    out["prev_winner"] = dict(realised=float(np.where(pw, y, 1 - y)[mk].mean()), predicted={k: float(np.where(pw, P[k][:, 1:], 1 - P[k][:, 1:])[mk].mean()) for k in names})
    pairs = [("(ii) naive momentum", "(i) static Elo"), ("(iii) i.i.d. + updating", "(i) static Elo"), ("(iii) i.i.d. + updating", "(ii) naive momentum"),
             ("(iv) updating + momentum", "(iii) i.i.d. + updating"), ("(iv) updating + momentum", "(ii) naive momentum"), ("(v) updating + momentum fixed at +0.10", "(iii) i.i.d. + updating")]
    out["differences"] = {}
    for a, b in pairs:
        v = L.team_ci(tot[a], tot[b], nm, D, idx)                             # team-clustered interval, as for the estimates
        out["differences"][f"{a} minus {b}"] = dict(diff=v["est"], ci95=v["ci95"], se=v["se"], diff_x1000=1000 * v["est"])
    print(f"{label}: n={out['n_maps']} maps | " + " | ".join(f"{k[:5]} {out['logloss'][k]:.5f}" for k in names))
    for k, v in out["differences"].items(): print(f"    {k:72s} {1000 * v['diff']:+.3f} e-3  [{1000 * v['ci95'][0]:+.3f}, {1000 * v['ci95'][1]:+.3f}]")
    print("    P(previous winner wins): realised", round(out["prev_winner"]["realised"], 4), {k[:5]: round(v, 4) for k, v in out["prev_winner"]["predicted"].items()})
    return out


R["test 2025-26, maps 2+"] = evaluate(te, "test 2025-26")
R["test 2025"] = evaluate(season == 2025, "test 2025")
R["test 2026"] = evaluate(season == 2026, "test 2026")
R["test 2025-26, major leagues"] = evaluate(te & D["major"], "test majors")
R["test 2025-26, Bo5"] = evaluate(te & (D["fmt"] == 5), "test Bo5")
R["in-sample (train <= 2024), maps 2+"] = evaluate(tr, "train")
L.merge_results("forecast", R)
