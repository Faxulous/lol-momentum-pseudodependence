"""Stage 3 of 12 (independence) - Hypothesis 1 (independence): is there momentum from one map to the next, given team strength?
   pooled logit; conditional ordering tests J (primary), J2, C, S; random-effects dynamic logit (normal mixing; discrete
   mixing as a check); every estimate with model-based AND cluster-robust (series, competition, team-dyadic) standard
   errors; specification ladder for the side effect; subsets (era, format, tier, |Elo|) for the quality-interaction
   table; model-free deciders; one-sided bounds on positive momentum; the headline under the alternative inclusion
   rules; momentum under the fearless draft and without it, with the same five players throughout, and without 2026.
   -> results.json["independence"]
Run: python independence.py
"""
import lib as L
import os, sys, json, numpy as np, pandas as pd
from scipy.stats import norm, chi2

NOC = lambda Xs, names: ([x for x, a in zip(Xs, names) if a != "const"], [a for a in names if a != "const"])   # the same design without the intercept
LEV = (0.90, 0.95, 0.98, 0.99)
Z95 = 1.959964; Z90 = 1.644854


def build_all(D, modes=("J", "J2", "C", "S")):
    Y, S, M = D["Y"], D["S"], D["M"]; out = {}
    if "J" in modes: out["J"] = L.build(Y, S, M, D["sg"], "J", L.SideLaw(Y, S, M, D["sf"], D["Zc"]))
    if "J2" in modes: out["J2"] = L.build(Y, S, M, D["sg"], "J2", L.SideLaw(Y, S, M, D["sf"], D["Zc"], order=2))
    if "C" in modes: out["C"] = L.build(Y, S, M, D["sg"], "C")
    if "S" in modes: out["S"] = L.build(Y, S, M, D["sg"], "S")
    return out


def jrow(o):
    """flatten a one-test cl_fit_cl result"""
    q = L.one(o); d = dict(n=q["n"], est=q["est"], se=q["se"], z=q["z_LR"], p=q["p_LR"], ci95=q["ci95"], betas=q["betas"], betas_se=q["betas_se"], obs=q["obs"], exp=q["exp"])
    if "se_cl" in q: d.update(se_cl=q["se_cl"], se_team=q["se_team"], z_team=q["z_team"], p_team=q["p_team"], ci95_team=q["ci95_team"])
    if "profile" in q: d["profile"] = q["profile"]
    return d


def orders(cs):  # Time: O(n K)
    """Each admissible order of wins (series winner's view): series observed with it against the number expected under
    the null of the ordering test (side effects and side law at their estimates), summed over the side sequences."""
    g = cs.sg[cs.i]; X = np.stack([cs.F * cs.MK * (g == v)[:, None] for v in np.unique(g)], 2)   # one side effect per side group, as in cl_fit
    _, _, _, pi = L._cl_solve(X, cs.MK, cs.OB, cs.LP)                             # null fit: side effects only
    ti, ri = L.STATS.index("time"), L.STATS.index("repcount"); ar = np.arange(cs.n); out = []
    for t, adm in L.ADM.items():
        k = cs.t == t; st = [L.ord_stats(o) for o in adm]
        if len({(s[ti], s[ri]) for s in st}) != len(adm): raise ValueError("(time, repeats) does not identify the order")
        for o, s in zip(adm, st):
            c = (cs.ST[:, :, ti] == s[ti]) & (cs.ST[:, :, ri] == s[ri]) & cs.MK    # candidates with this order, any side sequence
            p = (pi * c)[k].sum(1)                                               # null probability of the order, per series
            out.append(dict(maps=t, order="".join("LW"[v] for v in o), repeats=int(s[ri]), n=int(k.sum()), obs=int(c[ar, cs.OB][k].sum()),
                            exp=float(p.sum()), sd=float(np.sqrt((p * (1 - p)).sum())), equal=1 / len(adm)))
    return out


def rerow(q, nm="b"):
    b, se = q["coef"][nm]; d = dict(n=q["n_series"], est=b, se=se, z=b / se, p=float(2 * norm.sf(abs(b / se))), ci95=[b - Z95 * se, b + Z95 * se], ll=q["ll"])
    if "sigma" in q: d.update(sigma=q["sigma"][0], sigma_se=q["sigma"][1])
    if "se_cl" in q:
        st = q["se_cl"][nm]["team"]; d.update(se_cl=q["se_cl"][nm], se_team=st, z_team=b / st, p_team=float(2 * norm.sf(abs(b / st))), ci95_team=[b - Z95 * st, b + Z95 * st])
    if "profile" in q: d["profile"] = q["profile"]
    d["coef"] = q["coef"]
    if "const" in q["coef"] and "se_cl" in q: c, cs = q["coef"]["const"]; ct = q["se_cl"]["const"]["team"]; d["const"] = dict(est=c, se=cs, se_team=ct, z_team=c / ct)
    return d


def disc_fit(Y, M, Xs, names, K, seed=0, nstart=4):
    rng = np.random.default_rng(L.SEED + seed + 17 * K); best = None
    for j in range(nstart):
        sc = (0.5, 1.0, 1.5, 0.8)[j % 4]
        loc = sc * np.linspace(-2, 2, K) + (rng.normal(0, 0.3, K) if j >= 2 else 0)
        q = L.re_fit(Y, M, Xs, names, mix="disc", K=K, x0=np.r_[np.zeros(len(Xs)), loc, rng.normal(0, 0.5, K - 1) if j >= 1 else np.zeros(K - 1)], se=False)
        if best is None or q["ll"] > best["ll"]: best = q
    return L.re_fit(Y, M, Xs, names, mix="disc", K=K, x0=np.array(best["x"]))


def headline(DD, CSd=None, profile=False):
    """naive, J (+C, S), RE on one dataset, all with cluster-robust standard errors"""
    Y, S, M = DD["Y"], DD["S"], DD["M"]; Xs = L.design(DD); NM = L.names(DD); CSd = CSd or build_all(DD, ("J", "C", "S"))
    r = dict(n_series=int(DD["N"]), n_transitions=int(M[:, 1:].sum()), raw_repeat=float(((Y[:, 1:] == Y[:, :-1]) * M[:, 1:]).sum() / M[:, 1:].sum()))
    nv = L.logit_fit_cl(Y, M, Xs, NM, DD); b, se, _ = nv["coef"]["b"]; st = nv["se_cl"]["b"]["team"]
    r["naive"] = dict(est=b, se=se, se_cl=nv["se_cl"]["b"], se_team=st, z=b / se, z_team=b / st, ci95=[b - Z95 * se, b + Z95 * se], ci95_team=[b - Z95 * st, b + Z95 * st],
                      coef=nv["coef"], ll=nv["ll"], p_prev_winner=float(L.expit(b)))
    for md in CSd: r[md] = jrow(L.cl_fit_cl(CSd[md], DD, profile=(profile and md == "J"), levels=LEV))
    q = L.re_fit_cl(Y, M, Xs, NM, DD, starts=(0.4, 1.0, 1.5), profile="b" if profile else None, levels=LEV, polish=True)
    r["re"] = rerow(q); r["re"]["x"] = q["x"]
    r["re"]["sides"] = {a: dict(est=q["coef"][a][0], se=q["coef"][a][1], se_team=q["se_cl"][a]["team"]) for a in L.sides(DD)}   # blue-side advantage per side group
    return r


def cut_worker(job):
    name, sel = job
    Ds = L.subset(D, sel)
    r = headline(Ds, None)
    return name, r


def show(tag, r):
    s = f"{tag:42s} N={r['n_series']:6d} | naive {r['naive']['est']:+.4f} ({r['naive']['se']:.4f}; team {r['naive']['se_team']:.4f})"
    for md in ("J", "C", "S"):
        if md in r: s += f" | {md} n={r[md]['n']} {r[md]['est']:+.4f} ({r[md]['se']:.4f}; team {r[md]['se_team']:.4f})"
    s += f" | RE {r['re']['est']:+.4f} ({r['re']['se']:.4f}; team {r['re']['se_team']:.4f}) sigma {r['re']['sigma']:.3f}"
    print(s, flush=True)


if __name__ == "__main__":
    R = {}
    R["theta_cancellation_check"] = {"Bo5": L.check_theta_cancellation(need=3), "Bo3": L.check_theta_cancellation(need=2)}
    D = L.load(); Y, S, M, N = D["Y"], D["S"], D["M"], D["N"]; XS0 = L.design(D); NM = L.names(D); ELO, ONE, W = XS0[0], XS0[-2], XS0[-1]; SIDE = S * M; era = D["era"]
    CS = build_all(D)

    # ───────── headline on the paper's sample
    H = headline(D, {k: CS[k] for k in ("J", "C", "S")}, profile=True); show("paper sample", H)
    H["J2"] = jrow(L.cl_fit_cl(CS["J2"], D))
    R["headline"] = H
    nv0 = L.logit_fit(Y, M, XS0[1:], NM[1:]); R["naive_no_elo"] = dict(est=nv0["coef"]["b"][0], se=nv0["coef"]["b"][1])
    rc = L.one(L.cl_fit(CS["J"], tests=(("repcount", None),))); R["J_repeats_observed_vs_expected"] = dict(obs=rc["obs"], exp=rc["exp"], n=rc["n"])
    R["raw"] = dict(repeat_rate=H["raw_repeat"], n_transitions=H["n_transitions"])
    R["orders"] = orders(CS["J"])

    # ───────── sensitivity of the ordering test
    SJ = {}
    o = L.one(L.cl_fit(CS["J"], fix_beta=0.0)); SJ["side effect forced to 0"] = dict(est=o["est"], se=o["se"])
    # what the side law may depend on besides the cell: nothing, the rating gap only, and, added to the
    # ratings, the loser's own habit (leave-one-series-out mean of its past departures from the cell law, shrunk) and its lead in the series
    law0 = L.SideLaw(Y, S, M, D["sf"], None); p0 = law0.probs()[..., 0]; ls_, c_, v_ = L.transitions(Y, S, M); ii, mm = np.nonzero(v_)
    LA = Y[ii, mm] == 0; who = (~LA).astype(int); res = c_[ii, mm] - p0[ii, L._TR[mm], ls_[ii, mm]]; tm = np.where(LA, D["tA"][ii], D["tB"][ii])
    Rt = np.bincount(tm, res, D["tA"].max() + D["tB"].max() + 2); Nt = np.bincount(tm, minlength=len(Rt)); own = np.zeros((N, 2)); nown = np.zeros((N, 2))
    np.add.at(own, (ii, who), res); np.add.at(nown, (ii, who), 1); tt = np.stack([D["tA"], D["tB"]], 1)
    habit = (Rt[tt] - own) / (Nt[tt] - nown + 5.0)                                              # (N, 2): team A / team B as the loser
    edge = np.stack([D["elo"], -D["elo"]], 1)[:, :, None]; new = (D["season"] == 2026)[:, None, None]
    Zs = {"cells only (no ratings)": None, "rating gap only": np.concatenate([edge * ~new, edge * new], 2), "ratings + team habit": np.concatenate([D["Zc"], habit[:, :, None]], 2)}
    law = L.SideLaw(Y, S, M, D["sf"], D["Zc"]); SJ["side_law_tilt"] = dict(eta=dict(zip(["own to 2025", "opponent to 2025", "own 2026", "opponent 2026", "constant"], law.eta.tolist(), strict=True)))
    for nm, Z_ in Zs.items():
        lw = L.SideLaw(Y, S, M, D["sf"], Z_); oo = jrow(L.cl_fit_cl(L.build(Y, S, M, D["sg"], "J", lw), D))
        SJ[nm] = dict(est=oo["est"], se=oo["se"], se_team=oo["se_team"], z_team=oo["z_team"], eta=None if Z_ is None else lw.eta.tolist())
        print(f"  side law: {nm:26s} J {oo['est']:+.4f} ({oo['se']:.4f}; team {oo['se_team']:.4f})", flush=True)
    lw = L.SideLaw(Y, S, M, D["sf"], Zs["ratings + team habit"], order=2); oo = jrow(L.cl_fit_cl(L.build(Y, S, M, D["sg"], "J2", lw), D))
    SJ["second order + ratings + team habit"] = dict(est=oo["est"], se=oo["se"], se_team=oo["se_team"], z_team=oo["z_team"])
    inC = np.isin(np.arange(N), CS["C"].i)
    for nm, sel in (("series test C keeps", inC), ("series test C drops", ~inC)):
        o = L.one(L.cl_fit(CS["J"], sel=sel)); SJ[nm] = dict(n=o["n"], est=o["est"], se=o["se"])
    R["J_sensitivity"] = SJ

    # ───────── how finely may the side effect vary?  (ordering test and RE with intercept), with team-clustered errors
    inf = np.isin(np.arange(N), CS["J"].i)
    def dummies(key, minn=40):
        key = np.asarray(key, object); vc = pd.Series(key[inf]).value_counts()
        key = np.where(np.isin(key, vc.index[vc >= minn]), key, "other")
        return [(key == k_).astype(float) for k_ in sorted(set(key[inf]))]
    zn = [(era == e).astype(float) for e in range(4)]
    ninf = pd.Series(D["tournament"][inf]).value_counts(); big = ninf.index[ninf >= 150]
    grp = np.where(np.isin(D["tournament"], big), D["tournament"], np.where(D["major"], "other major", "other"))
    lad = {"common": "common", "era": zn, "season": [(D["season"] == g).astype(float) for g in np.unique(D["season"])], "season x tier": dummies([f"{a}|{b}" for a, b in zip(D["season"], D["major"])]),
           "league group": dummies(grp), "season x league group": dummies([f"{a}|{b}" for a, b in zip(D["season"], grp)])}
    LADR = {}
    for nm, z_ in lad.items():
        com = isinstance(z_, str); r = dict(n_side_effects=1 if com else len(z_))
        oo = L.cl_fit_cl(CS["J"], D, zn=z_, profile=com, levels=LEV); r["J"] = jrow(oo); r["J"]["ll0"] = oo["ll0"]
        for md_ in ("C", "S"):
            q = L.one(L.cl_fit(CS[md_], zn=z_)); r[md_] = dict(est=q["est"], se=q["se"])
        Xs = [ELO] + ([SIDE] if com else [SIDE * zz[:, None] for zz in z_]) + [ONE, W]
        names = ["elo"] + (["side"] if com else [f"s{j}" for j in range(len(z_))]) + ["const", "b"]
        if len(names) <= 12: q = L.re_fit_cl(Y, M, Xs, names, D, starts=(0.9,))
        else: q = L.re_fit(Y, M, Xs, names, starts=(0.9,))
        r["RE"] = rerow(q); r["RE"].pop("coef")
        LADR[nm] = r
        print(f"  side effect by {nm:22s} k={r['n_side_effects']:3d} | J {r['J']['est']:+.4f} ({r['J']['se']:.4f}; team {r['J']['se_team']:.4f}) | C {r['C']['est']:+.4f} | S {r['S']['est']:+.4f} | RE(+const) {r['RE']['est']:+.4f} ({r['RE']['se']:.4f})", flush=True)
    for nm in list(lad)[1:]:
        LADR[nm]["LR_vs_common_J"] = 2 * (LADR[nm]["J"]["ll0"] - LADR["common"]["J"]["ll0"]); LADR[nm]["p_vs_common_J"] = float(chi2.sf(LADR[nm]["LR_vs_common_J"], LADR[nm]["n_side_effects"] - 1))
        LADR[nm]["LR_vs_common_RE"] = 2 * (LADR[nm]["RE"]["ll"] - LADR["common"]["RE"]["ll"]); LADR[nm]["p_vs_common_RE"] = float(chi2.sf(LADR[nm]["LR_vs_common_RE"], LADR[nm]["n_side_effects"] - 1))
    R["side_effect_ladder"] = LADR
    oj = L.cl_fit(CS["J"]); gJ = np.unique(D["sg"][inf])                                         # ordering test: the fitted side effects (model-based errors)
    if len(gJ) != len(L.sides(D)): raise ValueError("a side group has no series in the ordering test")
    R["side_effect_by_group"] = {str(g): dict(J=dict(est=oj["nuis"][f"beta{j}"], se=oj["nuis_se"][f"beta{j}"]), RE=H["re"]["sides"][a], n_series=int((D["sg"] == g).sum()),
                                              p_blue_equal_strength=float(L.expit(H["re"]["sides"][a]["est"]))) for j, (g, a) in enumerate(zip(gJ, L.sides(D)))}
    R["side_effect_by_era"] = {L.ERAS[e]: dict(beta=LADR["era"]["J"]["betas"][f"beta{e}"], se=LADR["era"]["J"]["betas_se"][f"beta{e}"],
                                               p_blue_equal_strength=float(L.expit(LADR["era"]["J"]["betas"][f"beta{e}"]))) for e in range(4)}

    # ───────── random effects: specifications and the mixing distribution
    RE = {}
    specs = {"base": (XS0, NM), "no intercept": NOC(XS0, NM), "common side": ([ELO, SIDE, ONE, W], ["elo", "side", "const", "b"])}
    for nm, (Xs, names) in specs.items():
        q = L.re_fit_cl(Y, M, Xs, names, D, starts=(0.4, 1.0, 1.5), profile="b", levels=LEV, polish=True)
        q0 = L.re_fit(Y, M, [x for x, a in zip(Xs, names) if a != "b"], [a for a in names if a != "b"], se=False, n_gh=32)
        nvv = L.logit_fit(Y, M, Xs, names)
        if nm == "base": Q0 = q0
        r = rerow(q); r["LR_b0"] = 2 * (q["ll"] - q0["ll"]); r["p_LR_b0"] = float(chi2.sf(r["LR_b0"], 1)); r["LR_sigma0"] = 2 * (q["ll"] - nvv["ll"]); r["x"] = q["x"]
        RE[nm] = r
        print(f"RE {nm:28s} b={r['est']:+.4f} ({r['se']:.4f}; team {r['se_team']:.4f}) sigma={r['sigma']:.3f} ll={r['ll']:.2f} profile95={r['profile']['0.95']}", flush=True)
    # independence with unmeasured strength (base model, b = 0): true win probability at equal rating, sides apart, of any team and of
    # the previous winner (posterior before each game given the games played, oriented to that winner).  The grid g is team A's
    # advantage at equal rating, alpha + u ~ N(alpha, sigma^2); team B's is its negative.
    g = np.linspace(-4, 4, 321); dg = g[1] - g[0]; s0 = float(Q0["sigma"][0]); a0 = float(Q0["coef"]["const"][0]); ke = len(NM) - 2; eta0 = np.tensordot(np.array(Q0["x"][:ke]), np.stack(XS0[:ke]), 1)   # rating and side terms
    lp = -np.logaddexp(0, -(2 * Y - 1)[:, :, None] * (eta0[:, :, None] + g)) * M[:, :, None]; cum = np.cumsum(lp, 1)
    pw = np.concatenate([np.zeros_like(cum[:, :1]), cum[:, :-1]], 1) - 0.5 * ((g - a0) / s0) ** 2; pw = np.exp(pw - pw.max(2, keepdims=True)); pw /= pw.sum(2, keepdims=True)
    tr = M.astype(bool); tr[:, 0] = False; wa = np.zeros_like(tr); wa[:, 1:] = Y[:, :-1] == 1                     # transitions; A won the previous game
    dw = (pw[tr & wa].sum(0) + pw[tr & ~wa][:, ::-1].sum(0)) / tr.sum() / dg; da = np.exp(-0.5 * ((g - a0) / s0) ** 2) + np.exp(-0.5 * ((g + a0) / s0) ** 2); da /= da.sum() * dg; P = L.expit(g)   # all teams: A and B
    R["winner_strength"] = dict(sigma=s0, p=P.tolist(), all=(da / (P * (1 - P))).tolist(), winner=(dw / (P * (1 - P))).tolist(), mean_winner=float((dw * P).sum() * dg), mean_u_winner=float((dw * g).sum() * dg))
    print(f"winner strength: sigma {s0:.3f}, previous winner beats an equal rating {100 * R['winner_strength']['mean_winner']:.1f}% of the time", flush=True)
    q64 = L.re_fit(Y, M, XS0, NM, n_gh=64, x0=np.array(RE["base"]["x"]), se=False); RE["base"]["check_64_nodes"] = dict(b=q64["coef"]["b"][0], ll=q64["ll"])
    qn = L.re_fit(Y, M, XS0[1:], NM[1:], starts=(0.6, 1.2)); RE["no Elo"] = dict(est=qn["coef"]["b"][0], se=qn["coef"]["b"][1], sigma=qn["sigma"][0])
    DISC = {}
    for K in (2, 3, 4, 5):
        qd = disc_fit(Y, M, *NOC(XS0, NM), K, nstart=6); npar = len(NM) - 1 + 2 * K - 1   # free mass points: their mean is the intercept
        DISC[K] = dict(est=qd["coef"]["b"][0], se=qd["coef"]["b"][1], ll=qd["ll"], mixture=qd["mixture"], n_par=npar, bic=-2 * qd["ll"] + npar * np.log(N), elo=qd["coef"]["elo"][0], sides={a: qd["coef"][a][0] for a in L.sides(D)})
        print(f"RE discrete K={K}: b={DISC[K]['est']:+.4f} ({DISC[K]['se']:.4f}) ll={qd['ll']:.2f} bic={DISC[K]['bic']:.1f} sd={qd['mixture']['sd']:.3f} pts={np.round(qd['mixture']['points'], 2)} pr={np.round(qd['mixture']['probs'], 3)}", flush=True)
    kb = min(DISC, key=lambda k: DISC[k]["bic"]); RE["discrete"] = dict(by_K=DISC, K_bic=kb, est=DISC[kb]["est"], se=DISC[kb]["se"], sd=DISC[kb]["mixture"]["sd"], ll=DISC[kb]["ll"],
                                                                      z=DISC[kb]["est"] / DISC[kb]["se"], ci95=[DISC[kb]["est"] - Z95 * DISC[kb]["se"], DISC[kb]["est"] + Z95 * DISC[kb]["se"]])
    RE["base"]["bic"] = -2 * RE["base"]["ll"] + (len(NM) + 1) * np.log(N)
    R["re"] = RE

    # ───────── subsets (each with its own nuisance parameters), for the quality-interaction table and robustness
    ae = D["absElo"]; fmt = D["fmt"]
    cuts = {"era 2019-21": era == 0, "era 2022-24": era == 1, "era 2025": era == 2, "era 2026": era == 3,
            "Bo3": fmt == 3, "Bo5": fmt == 5, "major": D["major"], "other": ~D["major"],
            "|Elo| < 50": ae < 50, "|Elo| 50-150": (ae >= 50) & (ae < 150), "|Elo| >= 150": ae >= 150,
            "competition-seasons without Bo2": ~D["cs_has_bo2"],
            "Bo3, competition-seasons without Bo2": (fmt == 3) & ~D["cs_has_bo2"]}
    # is strength constant within a series?  the fearless draft removes champions game by game, and a substitution changes the five
    chg, unk = L.lineups(D); R["lineups"] = dict(changed=int(chg.sum()), changed_major=int(chg[D["major"]].sum()), unknown=int(unk.sum()), same_five=int((~chg & ~unk).sum()))
    cuts.update({"fearless draft, 2025-26": D["fearless"] & (era >= 2), "no fearless draft, 2019-24": (D["regime"] == "none") & (era < 2),
                 "same five players throughout": ~chg & ~unk, "without 2026": era < 3})   # 2026: the choice is side or draft position
    with L.pool() as pool: res = pool.map(cut_worker, list(cuts.items()), chunksize=1)
    C = dict(res); R["cuts"] = C
    for k_, v in C.items(): show("cut " + k_, v)
    for sc_, t_ in (("3-1", 4), ("3-2", 5)):
        o = jrow(L.cl_fit_cl(CS["J"], D, sel=D["n"] == t_)); R["cuts"][f"J only: Bo5 {sc_}"] = o

    def het(keys, m, team=True):
        est = np.array([C[k][m]["est"] for k in keys]); s_ = np.array([C[k][m]["se_team" if team else "se"] for k in keys]); w = 1 / s_ ** 2; mu = (w * est).sum() / w.sum(); Q = float((w * (est - mu) ** 2).sum())
        d = dict(Q=Q, df=len(keys) - 1, p=float(chi2.sf(Q, len(keys) - 1)))
        if len(keys) == 2:
            df_ = est[0] - est[1]; sd = float(np.hypot(*s_)); d.update(diff=float(df_), se=sd, z=float(df_ / sd))
        return d
    groups = {"era": ["era 2019-21", "era 2022-24", "era 2025", "era 2026"], "format": ["Bo3", "Bo5"], "tier": ["major", "other"], "|Elo|": ["|Elo| < 50", "|Elo| 50-150", "|Elo| >= 150"]}
    R["heterogeneity"] = {g: dict(J=het(k, "J"), RE=het(k, "re"), J_model_se=het(k, "J", False), RE_model_se=het(k, "re", False)) for g, k in groups.items()}
    print("heterogeneity p (team-clustered):", {g: (round(v["J"]["p"], 3), round(v["RE"]["p"], 3)) for g, v in R["heterogeneity"].items()})
    zs = [(k, m, C[k][m]["est"] / C[k][m]["se_team"]) for k in sum(groups.values(), []) for m in ("J", "re")]
    R["subset_summary"] = dict(n_estimates=len(zs), n_positive=int(sum(z[2] > 0 for z in zs)), max_z=dict(subset=max(zs, key=lambda t: t[2])[0], method=max(zs, key=lambda t: t[2])[1], z=float(max(z[2] for z in zs))),
                               min_z=dict(subset=min(zs, key=lambda t: t[2])[0], method=min(zs, key=lambda t: t[2])[1], z=float(min(z[2] for z in zs))),
                               min_z_bonferroni_p=float(min(1.0, len(zs) * 2 * norm.sf(abs(min(z[2] for z in zs))))))

    # ───────── model-free deciders
    def deciders(dec, sel):
        k = sel & (D["n"] == dec + 1) & (Y[:, :dec].sum(1) == dec / 2)
        y, s = Y[k], S[k]; prevA = y[:, dec - 1] == 1
        win = np.where(prevA, y[:, dec], 1 - y[:, dec]); side = np.where(prevA, s[:, dec], -s[:, dec])
        df = pd.DataFrame(dict(win=win, blue=side == 1, tA=D["tA"][k], tB=D["tB"][k]))
        def row(d):
            m = len(d); kk = int(d.win.sum())
            return dict(n=m, wins=kk, rate=kk / m if m else float("nan"), ci95=L.wilson(kk, m))
        b_, r_ = df[df.blue].win, df[~df.blue].win
        est = (b_.mean() + r_.mean()) / 2; se_ = 0.5 * np.sqrt(b_.var() / len(b_) + r_.var() / len(r_))
        # team-dyadic standard error of the side-balanced rate (influence function of the mean of two cell means)
        infl = np.where(df.blue, (df.win - b_.mean()) / len(b_), (df.win - r_.mean()) / len(r_)) * 0.5
        tA, tB = df.tA.to_numpy(), df.tB.to_numpy(); sA = pd.Series(np.r_[infl, infl]).groupby(np.r_[tA, tB]).sum()
        pr = pd.Series(infl).groupby([np.minimum(tA, tB), np.maximum(tA, tB)]).sum()
        v_t = float((sA ** 2).sum() - (pr ** 2).sum())
        if v_t <= 0: raise ValueError("team-clustered variance of the side-balanced decider rate is not positive")
        se_t = float(np.sqrt(v_t))
        bal = dict(rate=float(est), se=float(se_), se_team=se_t, ci95=[float(est - Z95 * se_), float(est + Z95 * se_)], ci95_team=[float(est - Z95 * se_t), float(est + Z95 * se_t)],
                   z=float((est - 0.5) / se_), z_team=float((est - 0.5) / se_t), p=float(2 * norm.sf(abs((est - 0.5) / se_))), p_team=float(2 * norm.sf(abs((est - 0.5) / se_t))))
        return dict(all=row(df), blue=row(df[df.blue]), red=row(df[~df.blue]), side_balanced=bal)
    R["deciders"] = {"Bo3 at 1-1": deciders(2, fmt == 3), "Bo5 at 2-2": deciders(4, fmt == 5)}
    for k_ in ("Bo3 at 1-1", "Bo5 at 2-2"):
        v = R["deciders"][k_]; print(f"deciders {k_}: raw {v['all']['rate']:.4f} (n={v['all']['n']}) blue {v['blue']['rate']:.4f} red {v['red']['rate']:.4f} balanced {v['side_balanced']['rate']:.4f} (se {v['side_balanced']['se']:.4f}; team {v['side_balanced']['se_team']:.4f})")

    # ───────── bounds: the largest positive momentum compatible with the data (team-clustered Wald limits; profile limits alongside)
    margin = float(np.log(0.51 / 0.49))
    def lim(est, se_model, se_team, prof=None):
        d = dict(est=est, est_pp=float(L.pp(est)), se=se_model, se_team=se_team)
        for nm, zq in (("upper95_one_sided", Z90), ("upper975", Z95), ("upper995", 2.575829)):
            u = est + zq * se_team; d[nm] = float(u); d[nm + "_pp"] = float(L.pp(u)); d[nm + "_p"] = float(L.expit(u))
            um = est + zq * se_model; d[nm + "_model"] = float(um); d[nm + "_model_pp"] = float(L.pp(um))
        d["lower975"] = float(est - Z95 * se_team); d["lower975_pp"] = float(L.pp(est - Z95 * se_team)); d["lower975_p"] = float(L.expit(est - Z95 * se_team))
        d["p_one_sided_vs_1pp"] = float(norm.cdf((est - margin) / se_team)); d["z_vs_1pp"] = float((est - margin) / se_team)
        if prof is not None: d["profile95"] = prof["0.95"]; d["profile90"] = prof["0.90"]
        return d
    EQ = {}
    EQ["J"] = lim(H["J"]["est"], H["J"]["se"], H["J"]["se_team"], H["J"]["profile"])
    lj = LADR["common"]["J"]; EQ["J, common side effect"] = lim(lj["est"], lj["se"], lj["se_team"], lj["profile"])
    lj = LADR["season x league group"]["J"]; EQ["J, side effect by season x league group"] = lim(lj["est"], lj["se"], lj["se_team"])
    EQ["J2"] = lim(H["J2"]["est"], H["J2"]["se"], H["J2"]["se_team"])
    for nm in specs: EQ[f"RE, {nm}"] = lim(RE[nm]["est"], RE[nm]["se"], RE[nm]["se_team"], RE[nm]["profile"])
    EQ_rows = dict(EQ)
    R["bounds"] = dict(rows=EQ_rows, margin_logit=margin,
                       range_est=[float(min(v["est"] for v in EQ_rows.values())), float(max(v["est"] for v in EQ_rows.values()))],
                       range_est_p=[float(L.expit(min(v["est"] for v in EQ_rows.values()))), float(L.expit(max(v["est"] for v in EQ_rows.values())))],
                       largest={k: float(max(v[k] for v in EQ_rows.values())) for k in ("upper95_one_sided", "upper975", "upper995", "upper95_one_sided_pp", "upper975_pp", "upper995_pp")},
                       smallest_lower975=float(min(v["lower975"] for v in EQ_rows.values())), smallest_lower975_pp=float(min(v["lower975_pp"] for v in EQ_rows.values())),
                       largest_p_vs_1pp=float(max(v["p_one_sided_vs_1pp"] for v in EQ_rows.values())), n_rows=len(EQ_rows),
                       naive_minus_J_in_J_team_se=float((H["naive"]["est"] - H["J"]["est"]) / H["J"]["se_team"]),
                       mde80=dict(J=2.80 * H["J"]["se_team"], RE=2.80 * H["re"]["se_team"], J_pp=float(L.pp(2.80 * H["J"]["se_team"])), RE_pp=float(L.pp(2.80 * H["re"]["se_team"]))))
    for k_, v in EQ_rows.items(): print(f"  {k_:44s} est {v['est']:+.4f} ({v['est_pp']:+.2f} pp) one-sided 95% upper {v['upper95_one_sided']:+.4f} ({v['upper95_one_sided_pp']:+.2f} pp) 97.5% {v['upper975']:+.4f} ({v['upper975_pp']:+.2f} pp)")

    # ───────── alternative samples: every valid multi-map series (adds the 1-1 series and the best-of-two splits)
    Dm = L.load(sample="multi"); Hm = headline(Dm); show("all multi-map series", Hm)
    ALT = {"sample (all competitions)": {k: H[k] for k in ("n_series", "n_transitions", "naive", "J", "C", "S", "re")},
           "major tier only": C["major"],
           "competition-seasons without Bo2": C["competition-seasons without Bo2"], "all multi-map series (incl. 1-1 and best-of-two splits)": Hm}
    R["alternative_samples"] = ALT
    L.merge_results("independence", R)
