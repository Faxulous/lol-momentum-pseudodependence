"""Stage 7 of 12 (formula) - a closed-form series probability that treats strength as uncertain (beta-binomial), against the
plug-in best-of-n formula.  Train: seasons <= 2024.  Test: 2025-26.  Strength: the Elo difference.
   plug-in   p = expit(c + d*elo) taken as known; maps i.i.d.; P(series) = sum_j C(k-1+j,j) p^k (1-p)^j
   tempered  the same formula with (c, d) fitted to SERIES outcomes (a plug-in that is allowed to shrink)
   beta      p ~ Beta(n q, n (1-q)), q = expit(c + d*elo); P(series) = sum_j C(k-1+j,j) B(a+k,b+j)/B(a,b);
             after w wins and v losses a -> a+w, b -> b+v (lib.bb_series).  (c, d, n) by maximum likelihood of the
             training map sequences, which is closed form: B(a+w, b+v)/B(a, b).
   integral  logit p ~ N(c + d*elo, sigma^2), integrated by 32-point Gauss-Hermite quadrature: the random-effects
             model of the paper without sides; what the closed form approximates
   beta + side   next map only: expit(logit(posterior mean) + beta_s * side), for a user who knows the side
Sides are ignored by the first four (c absorbs the map-1 blue team's edge), so the formula needs only a rating.
Scored on the test seasons: (E1) the series winner from 0-0, (E2) maps 2 onwards, (E3) the series winner from every
undecided score after map 1.  Differences in log-loss with team-clustered intervals (lib.team_ci).
-> results.json["formula"].   Run: python formula.py
"""
import lib as L
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from rich.console import Console
from rich.table import Table

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TRAIN = 2024                                   # last training season
BINS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]       # favourite's predicted series probability, calibration table
NM = dict(xatol=1e-7, fatol=1e-7, maxiter=20000)   # Nelder-Mead tolerances
con = Console(width=140)


def main():
    np.random.seed(L.SEED)
    D = L.load(); Y, M, elo, need = D["Y"], D["M"], D["elo"], D["need"]
    wa, wb = D["wa"], D["wb"]; tr, te = D["season"] <= TRAIN, D["season"] > TRAIN
    if not (tr.any() and te.any()): raise ValueError("empty train or test split")
    ysr = (wa > wb).astype(float)                                                 # A won the series
    WB = np.cumsum(Y * M, 1) - Y * M; LB = np.cumsum((1 - Y) * M, 1) - (1 - Y) * M  # A's wins/losses before map m

    # ── fits on the training seasons ──
    q_of = lambda th, s: expit(th[0] + th[1] * elo[s])
    f_plug = minimize(lambda th: -L.bb_loglik(q_of(th, tr), np.inf, wa[tr], wb[tr]).sum(), [0.0, 1.0], method="Nelder-Mead", options=NM)
    f_beta = minimize(lambda th: -L.bb_loglik(q_of(th, tr), np.exp(th[2]), wa[tr], wb[tr]).sum(), [0.0, 1.0, 2.0], method="Nelder-Mead", options=NM)

    def ser_nll(th):                                                              # tempered: plug-in fitted to series winners
        p = np.clip(L.bb_series(q_of(th, tr), np.inf, need[tr], need[tr]), 1e-12, 1 - 1e-12)
        return -(ysr[tr] * np.log(p) + (1 - ysr[tr]) * np.log1p(-p)).sum()
    f_temp = minimize(ser_nll, f_plug.x, method="Nelder-Mead", options=NM)
    gx, gw = np.polynomial.hermite_e.hermegauss(32); lgw = np.log(gw / gw.sum())

    def mix(th, W, V):                                                            # posterior node weights and node probabilities
        pj = expit(th[0] + th[1] * elo[:, None, None] + np.exp(th[2]) * gx)       # (N, 1, J)
        a = lgw + W[..., None] * np.log(pj) + V[..., None] * np.log1p(-pj); m = a.max(-1, keepdims=True)
        return np.exp(a - m), m[..., 0], pj
    def int_nll(th): a, m, _ = mix(th, wa[:, None], wb[:, None]); return -(m[:, 0] + np.log(a.sum(-1)[:, 0]))[tr].sum()
    f_int = minimize(int_nll, [0.0, 2.0, 0.0], method="Nelder-Mead", options=NM)
    S = D["S"]
    def side_p(th): post = (q_of(th, slice(None))[:, None] * np.exp(th[2]) + WB) / (np.exp(th[2]) + WB + LB); return expit(np.log(post / (1 - post)) + th[3] * S)
    def side_nll(th): p = side_p(th); return -((Y * np.log(p) + (1 - Y) * np.log1p(-p)) * M)[tr].sum()
    f_side = minimize(side_nll, [*f_beta.x, 0.0], method="Nelder-Mead", options=NM)
    for nm, f in [("plug-in", f_plug), ("beta", f_beta), ("tempered", f_temp), ("integral", f_int), ("beta + side", f_side)]:
        if not f.success: raise RuntimeError(f"{nm} fit failed: {f.message}")
    n_hat = float(np.exp(f_beta.x[2]))
    R = dict(train=dict(n_series=int(tr.sum())), test=dict(n_series=int(te.sum())),
             fits={"plug-in": dict(c=f_plug.x[0], d=f_plug.x[1], ll=-f_plug.fun), "beta": dict(c=f_beta.x[0], d=f_beta.x[1], n=n_hat, ll=-f_beta.fun),
                   "tempered": dict(c=f_temp.x[0], d=f_temp.x[1]), "integral": dict(c=f_int.x[0], d=f_int.x[1], sigma=float(np.exp(f_int.x[2])), ll=-f_int.fun),
                   "beta + side": dict(c=f_side.x[0], d=f_side.x[1], n=float(np.exp(f_side.x[2])), side=f_side.x[3], ll=-f_side.fun)})

    # ── predictions on every series (scored on test) ──
    allx = np.ones(D["N"], bool)
    q = {"plug-in": q_of(f_plug.x, allx), "tempered": q_of(f_temp.x, allx), "beta": q_of(f_beta.x, allx)}
    nn = {"plug-in": np.inf, "tempered": np.inf, "beta": n_hat}
    names = list(q)
    P1 = {k: L.bb_series(q[k], nn[k], need, need) for k in names}                       # E1: series from 0-0
    # E2: next map; beta posterior mean (a + w)/(n + w + v), plug-ins static
    P2 = {k: (np.broadcast_to(q[k][:, None], Y.shape) if np.isinf(nn[k]) else (q[k][:, None] * nn[k] + WB) / (nn[k] + WB + LB)) for k in names}
    # E3: series from each undecided state before map m >= 2
    st = (M[:, 1:] == 1)                                                                # map m exists -> series undecided before it
    kk, ll_ = need[:, None] - WB[:, 1:], need[:, None] - LB[:, 1:]
    kk, ll_ = np.where(st, kk, 1), np.where(st, ll_, 1)
    P3 = {k: L.bb_series(P2[k][:, 1:] if not np.isinf(nn[k]) else q[k][:, None] + 0 * kk,
                         (nn[k] + WB[:, 1:] + LB[:, 1:]) if not np.isinf(nn[k]) else np.inf, kk, ll_) for k in names}

    pw_, _, pj = mix(f_int.x, WB, LB); pw_ = pw_ / pw_.sum(-1, keepdims=True)                 # integral: average the plug-in over the nodes
    P2["integral"] = (pw_ * pj).sum(-1); P1["integral"] = (pw_[:, 0] * L.bb_series(pj[:, 0], np.inf, need[:, None], need[:, None])).sum(-1)
    P3["integral"] = (pw_[:, 1:] * L.bb_series(np.broadcast_to(pj, pw_.shape)[:, 1:], np.inf, kk[..., None], ll_[..., None])).sum(-1)
    P2["beta + side"] = side_p(f_side.x)
    lossf = lambda p, y: -(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))
    per = {"E1 series from 0-0": ({k: lossf(P1[k], ysr) for k in P1}, np.ones(D["N"])),
           "E2 maps 2+": ({k: (lossf(P2[k][:, 1:], Y[:, 1:]) * (M[:, 1:] == 1)).sum(1) for k in P2}, (M[:, 1:] == 1).sum(1)),
           "E3 series from in-series states": ({k: (lossf(P3[k], ysr[:, None]) * st).sum(1) for k in P3}, st.sum(1))}
    PAIRS = [("beta", "plug-in"), ("beta", "tempered"), ("tempered", "plug-in"), ("beta", "integral"), ("beta + side", "beta")]

    def score(sel, label):
        idx = np.nonzero(sel)[0]; out = {}
        for e, (lo, cnt) in per.items():
            c = cnt[idx]; r = dict(n=int(c.sum()), logloss={k: float(lo[k][idx].sum() / c.sum()) for k in lo}, diff={})
            for a, b in [x for x in PAIRS if x[0] in lo and x[1] in lo]:
                v = L.team_ci(lo[a], lo[b], cnt, D, idx); r["diff"][f"{a} - {b}"] = dict(est=v["est"], ci95=v["ci95"])  # team-clustered interval
            out[e] = r
        return out

    groups = {"test": te, "test Bo3": te & (D["fmt"] == 3), "test Bo5": te & (D["fmt"] == 5), "test major": te & D["major"], "test other": te & ~D["major"]}
    R["scores"] = {g: score(s, g) for g, s in groups.items()}

    # calibration of E1 on test, from the favourite's side under the beta model
    fav = np.where(P1["beta"] >= 0.5, 1, -1); pf = {k: np.where(fav == 1, P1[k], 1 - P1[k]) for k in names}; yf = np.where(fav == 1, ysr, 1 - ysr)
    cal = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        s = te & (pf["beta"] >= lo) & (pf["beta"] < hi)
        if s.sum(): cal.append(dict(lo=lo, hi=min(hi, 1.0), n=int(s.sum()), realised=float(yf[s].mean()), se=float(np.sqrt(yf[s].mean() * (1 - yf[s].mean()) / s.sum())),
                                    **{k: float(pf[k][s].mean()) for k in names}))
    R["calibration_E1_test"] = cal
    # previous-winner check (E2): predicted vs realised P(previous-map winner wins the next map), test
    mk = (M[:, 1:] == 1) & te[:, None]; pw = Y[:, :-1] == 1; y2 = Y[:, 1:]
    R["prev_winner_test"] = dict(realised=float(np.where(pw, y2, 1 - y2)[mk].mean()), **{k: float(np.where(pw, P2[k][:, 1:], 1 - P2[k][:, 1:])[mk].mean()) for k in P2})
    # series-length check: predicted vs realised share of sweeps (2-0, 3-0), test; a sweep by A is "need wins before one loss"
    R["sweep_test"] = dict(realised=float((np.minimum(wa, wb) == 0)[te].mean()),
                           **{k: float((L.bb_series(q[k], nn[k], need, 1) + L.bb_series(1 - q[k], nn[k], need, 1))[te].mean()) for k in names})
    # final scoreline (test): realised share of the series of each format against the mean predicted probability
    def p_score(k, j):                                                            # P(the series ends need-j), either team winning
        f = lambda x: L.bb_series(x, nn[k], need, j + 1) - (L.bb_series(x, nn[k], need, j) if j else 0.0)
        return f(q[k]) + f(1 - q[k])
    R["scoreline_test"] = {f"{nd}-{j}": dict(n=int(s.sum()), realised=float((np.minimum(wa, wb) == j)[s].mean()), **{k: float(p_score(k, j)[s].mean()) for k in names})
                           for nd in (2, 3) for j in range(nd) for s in [te & (need == nd)]}
    L.merge_results("formula", R)
    report(R, list(P2))


def report(R, names):
    f = R["fits"]
    con.print(f"[bold]fits (train)[/]: plug-in d={f['plug-in']['d']:.3f} | beta d={f['beta']['d']:.3f} n={f['beta']['n']:.2f} (LL gain {f['beta']['ll'] - f['plug-in']['ll']:.1f}) | tempered d={f['tempered']['d']:.3f}"
              f" | integral sigma={f['integral']['sigma']:.3f} (LL {f['integral']['ll'] - f['beta']['ll']:+.1f} vs beta) | side {f['beta + side']['side']:.3f}")
    for g, sc in R["scores"].items():
        t = Table(title=g, title_justify="left")
        for c in ["eval", "n", *names, "beta - plug-in [95%]", "beta - integral [95%]", "side - beta [95%]"]: t.add_column(c)
        for e, r in sc.items():
            ci = lambda k: f"{1000 * r['diff'][k]['est']:+.2f} [{1000 * r['diff'][k]['ci95'][0]:+.2f}, {1000 * r['diff'][k]['ci95'][1]:+.2f}]" if k in r["diff"] else "-"
            t.add_row(e, str(r["n"]), *[f"{r['logloss'][k]:.4f}" if k in r["logloss"] else "-" for k in names], ci("beta - plug-in"), ci("beta - integral"), ci("beta + side - beta"))
        con.print(t)
    t = Table(title="calibration, series from 0-0 (test, favourite's side)", title_justify="left")
    for c in ["bin", "n", "realised (se)", *names]: t.add_column(c)
    for r in R["calibration_E1_test"]: t.add_row(f"{r['lo']:.1f}-{r['hi']:.1f}", str(r["n"]), f"{r['realised']:.3f} ({r['se']:.3f})", *[f"{r[k]:.3f}" if k in r else "-" for k in names])
    con.print(t); con.print("previous-map winner wins next (test):", {k: round(v, 4) for k, v in R["prev_winner_test"].items()})
    con.print("share of sweeps (test):", {k: round(v, 4) for k, v in R["sweep_test"].items()})
    con.print("final scoreline (test):", {s: {k: round(v, 4) for k, v in r.items()} for s, r in R["scoreline_test"].items()})


if __name__ == "__main__":
    main()
