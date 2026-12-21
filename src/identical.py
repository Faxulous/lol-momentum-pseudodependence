"""Stage 4 of 12 (identical) - Hypothesis 2 (identical distribution) and the quality interaction.
   Does the win probability, given strength and side, depend on the POSITION of the map in the series?
     (1) map index:    does the favourite's edge change on later maps (Elo x (map - 1)); Elo slope by map
     (2) score state:  Bo5, on series point vs facing elimination
     (3) deciders:     the favourite's edge in the deciding map; momentum into the decider
   each with the two tools of independence.py (random-effects dynamic logit; conditional ordering test J) and with model-based
   and team-clustered standard errors.  Then one main model in the spirit of Klaassen and Magnus (2001) -
        logit P = d*Elo + beta*side + b*w + g*Elo*(map-1) + h*state + u
   with Wald tests of independence (b = 0), identical distribution (g = h = 0) and i.i.d. (all three), and the quality
   interaction: b, g, h allowed to vary with the rating gap |Elo|, the tier (major / other) and the format (Bo3 / Bo5),
   with a Wald test of homogeneity.
   -> results.json["identical"]
Run: python identical.py
"""
import lib as L
import numpy as np, pandas as pd
from scipy.stats import norm, chi2

D = L.load(); Y, S, M, N = D["Y"], D["S"], D["M"], D["N"]; era = D["era"]
XS0 = L.design(D); ELO, *SIDES, ONE, W = XS0; NM = L.names(D); SN = L.sides(D); SIDE = S * M   # elo, one side effect per side group, const (team A = blue in game 1), b
B0 = XS0[:-1]; N0 = NM[:-1]                                       # the same without the previous result
CS = L.build(Y, S, M, D["sg"], "J", L.SideLaw(Y, S, M, D["sf"], D["Zc"]))
mi = np.arange(L.T)[None, :] * M                    # map index 0..4
aE = D["absElo"] / 400.0
bo5 = D["fmt"] == 5; bo3 = D["fmt"] == 3; major = D["major"]
cw = np.cumsum(Y * M, 1) - Y * M; cl_ = np.cumsum((1 - Y) * M, 1) - (1 - Y) * M           # A's wins / losses before map m
need = D["need"][:, None]
ST = (((cw == 2) & (cl_ < 2)).astype(float) - ((cl_ == 2) & (cw < 2)).astype(float)) * M * bo5[:, None]      # Bo5: +1 A on series point, -1 A facing elimination
DEC = ((cw == need - 1) & (cl_ == need - 1)) * M                                                             # deciding map
R = {}
Z95 = 1.959964


def co(q, nm):
    b, se = q["coef"][nm]; d = dict(est=b, se=se, z=b / se, p=float(2 * norm.sf(abs(b / se))))
    if "se_cl" in q:
        st = q["se_cl"][nm]["team"]; d.update(se_team=st, z_team=b / st, p_team=float(2 * norm.sf(abs(b / st))), ci95_team=[b - Z95 * st, b + Z95 * st], se_cl=q["se_cl"][nm])
    return d


def refit(Xs, names, sel=None, keep=None, **kw):
    idx = np.arange(N) if sel is None else np.nonzero(sel)[0]
    Xs_, names = L.live([x[idx] for x in Xs], names)                 # a subsample has no side effect for a season it lacks
    q = L.re_fit_cl(Y[idx], M[idx], Xs_, names, D, idx=idx, starts=(0.5, 1.0), **kw); nv = L.logit_fit_cl(Y[idx], M[idx], Xs_, names, D, idx=idx)
    out = dict(n=q["n_series"], ll=q["ll"], **({"sigma": q["sigma"][0], "sigma_ci95_team": q["sigma_ci95_team"]} if "sigma" in q else {}), coef={k: co(q, k) for k in (keep or names)},
               naive={k: dict(est=nv["coef"][k][0], se=nv["coef"][k][1], se_team=nv["se_cl"][k]["team"]) for k in (keep or names)}, naive_ll=nv["ll"])
    out["_q"] = q
    return out


def jfit(tests, names, sel=None, zn=None):
    o = L.cl_fit_cl(CS, D, tests=tests, names=names, sel=sel, zn=zn)
    return dict(n=o["n"], LR=o["LR"], df=o["df"], p_LR=o["p_LR"], est={k: dict(est=v["est"], se=v["se"], z=v["z"], p=v["p"], se_team=v["se_team"], z_team=v["z_team"], p_team=v["p_team"], ci95_team=v["ci95_team"]) for k, v in o["est"].items()})


def show(tag, r, keys):
    print(f"  {tag:60s} " + " ".join(f"{k}={r['coef'][k]['est']:+.4f} ({r['coef'][k]['se']:.4f}; team {r['coef'][k]['se_team']:.4f})" for k in keys) + (f" sigma={r['sigma']:.3f}" if "sigma" in r else " sigma by covariates") + " | naive " + " ".join(f"{k}={r['naive'][k]['est']:+.4f}" for k in keys), flush=True)


def clean(d):
    if isinstance(d, dict): return {k: clean(v) for k, v in d.items() if k != "_q"}
    return d


tE = ("time", D["elo"], True)

# ── (1) the favourite's edge by map index
print("(1) Elo x map index")
A = {}
A["RE + elo x map"] = refit(XS0 + [ELO * mi], NM + ["elo_x_m"]); show("RE + elo x (map-1)", A["RE + elo x map"], ["b", "elo_x_m"])
A["RE elo x map, no momentum"] = refit(B0 + [ELO * mi], N0 + ["elo_x_m"]); show("RE elo x (map-1), no momentum", A["RE elo x map, no momentum"], ["elo_x_m"])
A["RE elo by map (1, 2, 3+)"] = refit([ELO * (mi == 0) * M, ELO * (mi == 1), ELO * (mi >= 2), *SIDES, ONE, W], ["elo_m1", "elo_m2", "elo_m3p", *SN, "const", "b"]); show("RE, Elo slope by map (1 / 2 / 3+)", A["RE elo by map (1, 2, 3+)"], ["elo_m1", "elo_m2", "elo_m3p", "b"])
q = A["RE elo by map (1, 2, 3+)"]["_q"]; A["RE elo by map (1, 2, 3+)"]["wald_equal_slopes"] = None
nm_ = ["elo_m1", "elo_m2", "elo_m3p"]; j = [0, 1, 2]; b_ = np.array([q["coef"][k][0] for k in nm_[:3]]); Cm = np.array([[1, -1, 0], [0, 1, -1.0]])
for kind in ("model", "team"):
    V = q["_V"][kind][np.ix_(j, j)]; st = float((Cm @ b_) @ np.linalg.solve(Cm @ V @ Cm.T, Cm @ b_))
    A["RE elo by map (1, 2, 3+)"][f"wald_equal_slopes_{kind}"] = dict(stat=st, df=2, p=float(chi2.sf(st, 2)))
for nm_, sel in (("Bo3", bo3), ("Bo5", bo5), ("major", major), ("other", ~major)):
    A[f"RE + elo x map, {nm_}"] = refit(XS0 + [ELO * mi], NM + ["elo_x_m"], sel); show(f"  {nm_}", A[f"RE + elo x map, {nm_}"], ["b", "elo_x_m"])
for nm_, sel in (("all", None), ("Bo3", D["n"] == 3), ("Bo5", D["n"] >= 4)):
    A[f"J elo x map alone, {nm_}"] = jfit((tE,), ["elo_x_m"], sel); A[f"J rep + elo x map, {nm_}"] = jfit((("rep", None), tE), ["rep", "elo_x_m"], sel)
    a, b = A[f"J elo x map alone, {nm_}"]["est"]["elo_x_m"], A[f"J rep + elo x map, {nm_}"]["est"]
    print(f"  J {nm_:4s} elo x map alone {a['est']:+.4f} ({a['se']:.4f}; team {a['se_team']:.4f}) | joint: rep {b['rep']['est']:+.4f} ({b['rep']['se']:.4f}), elo x map {b['elo_x_m']['est']:+.4f} ({b['elo_x_m']['se']:.4f}; team {b['elo_x_m']['se_team']:.4f})")
R["map_index"] = A

# ── (2) Bo5 score state
print("(2) Bo5 score state (on series point minus facing elimination)")
C = {}
sp = ST[bo5] == 1; el = ST[bo5] == -1                                           # A on series point; A facing elimination
ysp = np.r_[Y[bo5][sp], 1 - Y[bo5][el]]                                         # result of the team on series point, whichever label it has
C["raw"] = dict(win_rate_on_series_point=float(ysp.mean()), n_series_point=int(len(ysp)), win_rate_facing_elimination=float(1 - ysp.mean()), n_elimination=int(len(ysp)))
C["RE Bo5: + state"] = refit(XS0 + [ST], NM + ["state"], bo5); show("RE Bo5 + state", C["RE Bo5: + state"], ["b", "state"])
C["RE Bo5: state, no momentum"] = refit(B0 + [ST], N0 + ["state"], bo5); show("RE Bo5 state only", C["RE Bo5: state, no momentum"], ["state"])
s5 = D["n"] >= 4
C["J Bo5: state alone"] = jfit((("state", None),), ["state"], s5); C["J Bo5: rep + state"] = jfit((("rep", None), ("state", None)), ["rep", "state"], s5)
a, b = C["J Bo5: state alone"]["est"]["state"], C["J Bo5: rep + state"]["est"]
print(f"  J Bo5: state alone {a['est']:+.4f} ({a['se']:.4f}) z={a['z']:+.2f} | joint: rep {b['rep']['est']:+.4f}, state {b['state']['est']:+.4f} ({b['state']['se']:.4f}; team {b['state']['se_team']:.4f}) z={b['state']['z']:+.2f}")
print(f"  raw Bo5 win rate on series point {C['raw']['win_rate_on_series_point']:.3f} (n={C['raw']['n_series_point']}), facing elimination {C['raw']['win_rate_facing_elimination']:.3f}")
R["bo5_state"] = C

# ── (3) deciders
print("(3) deciders")
Dc = {}
Dc["n_deciders"] = dict(bo3=int(DEC[bo3].sum()), bo5=int(DEC[bo5].sum()))
Dc["RE: elo x decider"] = refit(XS0 + [ELO * DEC], NM + ["elo_x_dec"]); show("RE + elo x decider", Dc["RE: elo x decider"], ["b", "elo_x_dec"])
Dc["RE: elo x decider + elo x map"] = refit(XS0 + [ELO * mi, ELO * DEC], NM + ["elo_x_m", "elo_x_dec"]); show("RE + elo x map + elo x decider", Dc["RE: elo x decider + elo x map"], ["elo_x_m", "elo_x_dec"])
Dc["RE: momentum at deciders / elsewhere"] = refit(B0 + [W * DEC, W * (1 - DEC)], N0 + ["b_dec", "b_nondec"]); show("RE momentum decider / other", Dc["RE: momentum at deciders / elsewhere"], ["b_dec", "b_nondec"])
q = Dc["RE: momentum at deciders / elsewhere"]["_q"]; jd = [len(N0), len(N0) + 1]; V = q["_V"]["team"][np.ix_(jd, jd)]; df_ = q["coef"]["b_dec"][0] - q["coef"]["b_nondec"][0]; sd = float(np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]))
Dc["RE: momentum at deciders minus elsewhere"] = dict(diff=float(df_), se_team=sd, z_team=float(df_ / sd), p_team=float(2 * norm.sf(abs(df_ / sd))))
Dc["RE: side x decider"] = refit(XS0 + [SIDE * DEC], NM + ["side_x_dec"]); show("RE + side x decider", Dc["RE: side x decider"], ["side_x_dec"])
Dc["J: rep decider / non-decider"] = jfit((("rep_dec", None), ("rep_nondec", None)), ["rep_dec", "rep_nondec"])
R["deciders"] = Dc

# ── (4) the main model and the joint tests
print("(4) main model: momentum + elo x map + Bo5 state")
MX = XS0 + [ELO * mi, ST]; MN = NM + ["elo_x_m", "state"]
Mq = refit(MX, MN); show("RE main", Mq, ["b", "elo_x_m", "state"])
q = Mq["_q"]
T = {}
for kind in ("model", "team"):
    T[kind] = dict(independence=L.wald(q, MN, ["b"], kind), identical=L.wald(q, MN, ["elo_x_m", "state"], kind), iid=L.wald(q, MN, ["b", "elo_x_m", "state"], kind),
                   history=L.wald(q, MN, ["b", "state"], kind))   # both terms that are functions of the earlier results
q0 = L.re_fit(Y, M, B0, N0, starts=(0.5, 1.0), se=False); q1 = L.re_fit(Y, M, XS0, NM, starts=(0.5, 1.0), se=False); q2 = L.re_fit(Y, M, B0 + [ELO * mi, ST], N0 + ["elo_x_m", "state"], starts=(0.5, 1.0), se=False)
T["LR"] = dict(iid=dict(stat=2 * (q["ll"] - q0["ll"]), df=3, p=float(chi2.sf(2 * (q["ll"] - q0["ll"]), 3))),
               independence_given_position=dict(stat=2 * (q["ll"] - q2["ll"]), df=1, p=float(chi2.sf(2 * (q["ll"] - q2["ll"]), 1))),
               identical_given_momentum=dict(stat=2 * (q["ll"] - q1["ll"]), df=2, p=float(chi2.sf(2 * (q["ll"] - q1["ll"]), 2))))
Mq["tests"] = T; Mq["iid_model"] = dict(ll=q0["ll"], sigma=q0["sigma"][0], elo=q0["coef"]["elo"][0])
# what the estimates mean in probability: win probability at linear predictor eta, averaged over the rating error u ~ N(0, sigma^2)
cf = {k: q["coef"][k][0] for k in ("elo", "const", "b", "elo_x_m", "state")}; sg = q["sigma"][0]; gx, gw = L._gh(64)
def pav(eta): return float((gw * L.expit(eta + sg * gx)).sum())
def pfav(gap, m): return pav((cf["elo"] + cf["elo_x_m"] * m) * gap / 400.0)      # favourite by `gap` points in game m + 1, sides and previous result neutral
Mq["implied_favourite_win_probability"] = {f"gap {g}": {f"map {m + 1}": pfav(g, m) for m in (0, 1, 2, 4)} for g in (50, 100, 200)}
# impact of each term, the marginal effect on the win probability in percentage points (the "Impact" column of Forrest and Simmons 2000):
# a 100-point rating lead in game 1; being team A; having won the previous game; one more game played, for a 100-point favourite; being on series point
Mq["impact_pp"] = dict(elo=100 * (pfav(100, 0) - 0.5), const=100 * (pav(cf["const"]) - 0.5), b=100 * (pav(cf["b"]) - 0.5),
                       elo_x_m=100 * (pfav(100, 1) - pfav(100, 0)), state=100 * (pav(cf["state"]) - 0.5))
# the same three terms in the ordering test (Elo x map is a logit coefficient; state is a test of zero only)
Mq["J"] = jfit((("rep", None), tE, ("state", bo5.astype(float))), ["rep", "elo_x_m", "state"])
print("  Wald (team-clustered): independence p=%.4f, identical p=%.4f, iid p=%.4f | J omnibus LR=%.2f p=%.4f" % (T["team"]["independence"]["p"], T["team"]["identical"]["p"], T["team"]["iid"]["p"], Mq["J"]["LR"], Mq["J"]["p_LR"]))
# main model with a three-point mixing distribution (distribution-free check)
qd = L.re_fit(Y, M, [x for x, a in zip(MX, MN) if a != "const"], [a for a in MN if a != "const"], mix="disc", K=3, starts=(0.5, 1.0))   # the mass points carry the intercept
Mq["discrete3"] = {k: dict(est=qd["coef"][k][0], se=qd["coef"][k][1]) for k in ("b", "elo_x_m", "state")}
# one common side effect
Mf = refit([ELO, SIDE, ONE, W, ELO * mi, ST], ["elo", "side", "const", "b", "elo_x_m", "state"], keep=["b", "elo_x_m", "state"]); show("RE main, common side effect", Mf, ["b", "elo_x_m", "state"])
Mq["common_side"] = {k: Mf["coef"][k] for k in ("b", "elo_x_m", "state")}
R["main_model"] = Mq

# ── (5) quality interaction: do the departures differ by rating gap, tier and format?
print("(5) quality interaction")
aEc = aE - aE.mean(); mjc = major - major.mean(); b5c = bo5 - bo5.mean()
Q = dict(centres=dict(absElo400=float(aE.mean()), major=float(major.mean()), bo5=float(bo5.mean())))
EM = ELO * mi
# nuisance parameters differ by the same three characteristics: the Elo slope and the spread of hidden strength
# (log sigma) are linear in rating gap, tier and format; without this a difference in how well the rating measures
# strength between tiers, or a slope that flattens at large gaps, is read as a difference in momentum
INT = ["b_x_gap", "b_x_major", "b_x_bo5", "elom_x_major", "elom_x_bo5", "state_x_gap", "state_x_major"]
QX = MX + [W * aEc[:, None], W * mjc[:, None], W * b5c[:, None], EM * mjc[:, None], EM * b5c[:, None], ST * aEc[:, None], ST * mjc[:, None], ELO * aEc[:, None], ELO * mjc[:, None], ELO * b5c[:, None]]
QN = MN + INT + ["elo_x_gap", "elo_x_major", "elo_x_bo5"]
ZQ = np.c_[np.ones(N), aEc, mjc, b5c]
def tests_of(q):
    return {kind: dict(homogeneity=L.wald(q, QN, INT, kind), momentum_homogeneity=L.wald(q, QN, ["b_x_gap", "b_x_major", "b_x_bo5"], kind),
                       position_homogeneity=L.wald(q, QN, ["elom_x_major", "elom_x_bo5", "state_x_gap", "state_x_major"], kind)) for kind in ("model", "team")}
Qq = refit(QX, QN, Zs=ZQ, zs_names=["log_sigma", "ls_x_gap", "ls_x_major", "ls_x_bo5"]); show("RE main + interactions (sigma by gap, tier, format)", Qq, ["b", "b_x_gap", "b_x_major", "b_x_bo5"]); show("", Qq, ["elo_x_m", "elom_x_major", "elom_x_bo5", "state", "state_x_gap", "state_x_major"])
q = Qq["_q"]; Qq["tests"] = tests_of(q); Qq["log_sigma"] = {k: dict(est=v[0], se=v[1]) for k, v in q["log_sigma"].items()}
print("  Wald homogeneity (team): all p=%.4f, momentum p=%.4f, position p=%.4f" % tuple(Qq["tests"]["team"][k]["p"] for k in ("homogeneity", "momentum_homogeneity", "position_homogeneity")))
print("  log sigma:", {k: (round(v["est"], 3), round(v["se"], 3)) for k, v in Qq["log_sigma"].items()})
Q["RE"] = Qq
Qc = refit(QX, QN); show("RE main + interactions (one common sigma)", Qc, ["b", "b_x_gap", "b_x_major", "b_x_bo5"]); show("", Qc, ["elo_x_m", "elom_x_major", "elom_x_bo5", "state", "state_x_gap", "state_x_major"])
Qc["tests"] = tests_of(Qc["_q"]); Q["RE common sigma"] = Qc
print("  [common sigma] Wald homogeneity (team): all p=%.4f, momentum p=%.4f, position p=%.4f" % tuple(Qc["tests"]["team"][k]["p"] for k in ("homogeneity", "momentum_homogeneity", "position_homogeneity")))
# hidden-strength spread may itself depend on the rating gap: let log sigma be linear in |Elo|
qh = L.re_fit(Y, M, XS0 + [W * aEc[:, None]], NM + ["b_x_gap"], Zs=np.c_[np.ones(N), aEc], zs_names=["log_sigma", "log_sigma_x_gap"], starts=(0.9,))
qh0 = L.re_fit_cl(Y, M, XS0 + [W * aEc[:, None]], NM + ["b_x_gap"], D, starts=(0.9,))
Q["RE b x gap only"] = dict(b=co(qh0, "b"), b_x_gap=co(qh0, "b_x_gap"))
Q["RE b x gap, sigma depends on gap"] = dict(b=dict(est=qh["coef"]["b"][0], se=qh["coef"]["b"][1]), b_x_gap=dict(est=qh["coef"]["b_x_gap"][0], se=qh["coef"]["b_x_gap"][1], z=qh["coef"]["b_x_gap"][0] / qh["coef"]["b_x_gap"][1]),
                                             log_sigma_x_gap=dict(est=qh["log_sigma"]["log_sigma_x_gap"][0], se=qh["log_sigma"]["log_sigma_x_gap"][1]), ll=qh["ll"])
# ordering test versions (momentum interactions; Elo x map by tier / format)
Q["J momentum"] = jfit((("rep", None), ("rep", aEc), ("rep", mjc), ("rep", b5c)), ["rep", "rep_x_gap", "rep_x_major", "rep_x_bo5"])
Q["J momentum x gap only"] = jfit((("rep", None), ("rep", aEc)), ["rep", "rep_x_gap"])
Q["J momentum x gap + elo x map"] = jfit((("rep", None), ("rep", aEc), tE), ["rep", "rep_x_gap", "elo_x_m"])
Q["J elo x map"] = jfit((("rep", None), tE, ("time", D["elo"] * mjc, True), ("time", D["elo"] * b5c, True)), ["rep", "elo_x_m", "elom_x_major", "elom_x_bo5"])
b = Q["J momentum"]["est"]; print("  J: " + " ".join(f"{k}={v['est']:+.4f} ({v['se']:.4f}; team {v['se_team']:.4f})" for k, v in b.items()))
b = Q["J elo x map"]["est"]; print("  J: " + " ".join(f"{k}={v['est']:+.4f} ({v['se']:.4f}; team {v['se_team']:.4f})" for k, v in b.items()))
# subgroup estimates of the main model (own nuisance parameters), for the table
SG = {}
ae = D["absElo"]
for nm_, sel in (("gap < 50", ae < 50), ("gap 50-150", (ae >= 50) & (ae < 150)), ("gap >= 150", ae >= 150), ("major", major), ("other", ~major), ("Bo3", bo3), ("Bo5", bo5), *((L.ERAS[e], era == e) for e in range(4))):   # the eras too: the same model as the table
    if nm_ == "Bo3": r = refit(XS0 + [ELO * mi], NM + ["elo_x_m"], sel)
    else: r = refit(MX, MN, sel)
    jj = jfit((("rep", None),), ["rep"], sel)
    SG[nm_] = dict(n=r["n"], sigma=r["sigma"], coef=r["coef"], J_rep=jj["est"]["rep"], J_n=jj["n"])
    print(f"  subgroup {nm_:12s} n={r['n']:6d} " + " ".join(f"{k}={v['est']:+.3f} ({v['se_team']:.3f})" for k, v in r["coef"].items() if k in ("b", "elo_x_m", "state")) + f" | J rep {jj['est']['rep']['est']:+.3f} ({jj['est']['rep']['se_team']:.3f})", flush=True)
def het(keys, term):
    est = np.array([SG[k]["coef"][term]["est"] for k in keys]); s_ = np.array([SG[k]["coef"][term]["se_team"] for k in keys]); w = 1 / s_ ** 2; mu = (w * est).sum() / w.sum(); Qs = float((w * (est - mu) ** 2).sum())
    return dict(Q=Qs, df=len(keys) - 1, p=float(chi2.sf(Qs, len(keys) - 1)))
def hetJ(keys):
    est = np.array([SG[k]["J_rep"]["est"] for k in keys]); s_ = np.array([SG[k]["J_rep"]["se_team"] for k in keys]); w = 1 / s_ ** 2; mu = (w * est).sum() / w.sum(); Qs = float((w * (est - mu) ** 2).sum())
    return dict(Q=Qs, df=len(keys) - 1, p=float(chi2.sf(Qs, len(keys) - 1)))
G3 = {"gap": ["gap < 50", "gap 50-150", "gap >= 150"], "tier": ["major", "other"], "format": ["Bo3", "Bo5"]}
Q["subgroups"] = SG
Q["subgroup_heterogeneity"] = {g: dict(b=het(k, "b"), J_rep=hetJ(k), elo_x_m=het(k, "elo_x_m"), **({"state": het(k, "state")} if g != "format" else {})) for g, k in G3.items()}
print("  subgroup heterogeneity p:", {g: {t: round(v["p"], 3) for t, v in d.items()} for g, d in Q["subgroup_heterogeneity"].items()})
R["quality"] = Q

# ── (6) other dependence shapes
print("(6) other shapes")
O = {}
W2 = np.zeros_like(Y); W2[:, 2:] = (2 * Y[:, :-2] - 1) * M[:, 2:]
O["RE + second lag"] = refit(XS0 + [W2], NM + ["lag2"]); show("RE + second lag", O["RE + second lag"], ["b", "lag2"])
O["RE: momentum by map (2 / 3+)"] = refit(B0 + [W * (mi == 1), W * (mi >= 2)], N0 + ["b_m2", "b_m3p"]); show("RE momentum by map", O["RE: momentum by map (2 / 3+)"], ["b_m2", "b_m3p"])
O["J Bo5: rep + lag2"] = jfit((("rep", None), ("lag2", None)), ["rep", "lag2"], s5)
O["J Bo5: lead alone"] = jfit((("lead", None),), ["lead"], s5)
FP = D["F"] * M * (D["season"] == 2026)[:, None]     # 2026: side selection is a choice of side or of draft position, so first pick is no longer the blue side's
O["RE + first pick 2026"] = refit(XS0 + [FP], NM + ["first_pick"]); O["RE + first pick 2026"]["known"] = float((FP != 0).sum() / M[D["season"] == 2026].sum()); show("RE + first pick (2026)", O["RE + first pick 2026"], ["b", "first_pick"])
for nm_, sel in (("fearless draft, 2025-26", D["fearless"] & (era >= 2)), ("no fearless draft, 2019-24", (D["regime"] == "none") & (era < 2))):
    O[f"RE main, {nm_}"] = refit(MX, MN, sel); show(f"RE main, {nm_}", O[f"RE main, {nm_}"], ["b", "elo_x_m", "state"])
R["other"] = O
pj = {"elo_x_m": A["J rep + elo x map, all"]["est"]["elo_x_m"]["p_team"], "state": C["J Bo5: rep + state"]["est"]["state"]["p_team"], "rep_x_gap": Q["J momentum x gap only"]["est"]["rep_x_gap"]["p_team"]}
pr = {"elo_x_m": A["RE + elo x map"]["coef"]["elo_x_m"]["p_team"], "state": C["RE Bo5: + state"]["coef"]["state"]["p_team"], "rep_x_gap": Q["RE b x gap only"]["b_x_gap"]["p_team"]}
def holm(p):
    ks = sorted(p, key=p.get); out = {}; run = 0.0
    for j, k in enumerate(ks): run = max(run, min(1.0, (len(ks) - j) * p[k])); out[k] = run
    return out
R["summary"] = dict(p_J=pj, p_RE=pr, holm_J=holm(pj), holm_RE=holm(pr))
print("  p-values team-clustered (J / RE):", {k: (round(pj[k], 4), round(pr[k], 4)) for k in pj})
L.merge_results("identical", clean(R))
