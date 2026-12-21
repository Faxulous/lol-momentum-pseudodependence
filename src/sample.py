"""Stage 2 of 12 (sample) - descriptive: the sample table (series, maps, transitions by season and tier), scorelines, the
side-assignment law by season, draft regime by season.   -> results.json["sample"],
out/side_law_cells.csv, out/regime_cells.csv
Run: python sample.py
"""
import lib as L
import os, numpy as np, pandas as pd
from scipy.stats import t as student_t

D = L.load(); Y, S, M, n, N = D["Y"], D["S"], D["M"], D["n"], D["N"]
season = D["season"]; reg = D["regime"]; fmt = D["fmt"]; major = D["major"]
R = {}
rep = lambda k: float(((Y[k][:, 1:] == Y[k][:, :-1]) * M[k][:, 1:]).sum() / M[k][:, 1:].sum())
info = pd.DataFrame(dict(score=D["score"], fmt=fmt.astype(int), season=season, n=n, tour=D["tournament"], major=major, regime=reg))
R["n_series"] = int(N); R["n_maps"] = int(M.sum()); R["n_transitions"] = int(M[:, 1:].sum()); R["n_competitions"] = int(info.tour.nunique())
R["n_teams"] = int(len(set(D["teamA"]) | set(D["teamB"])))
spt = pd.concat([pd.Series(D["teamA"]), pd.Series(D["teamB"])]).value_counts()  # series per team = cluster sizes of the team-clustered errors
kap = len(spt) * float(spt.median()) / int(spt.max())                              # Tabord-Meehan (2019, sec. 4.3): kappa = G * median(M_g) / max(M_g)
R["series_per_team"] = dict(median=float(spt.median()), max=int(spt.max()), share_top10=float(spt.nlargest(10).sum() / spt.sum()),
                            tm_kappa=kap, tm_crit=float(student_t.ppf(0.975, kap)))
R["date_range"] = [str(pd.to_datetime(D["date"]).min())[:10], str(pd.to_datetime(D["date"]).max())[:10]]
R["raw_repeat_rate"] = rep(np.ones(N, bool))
R["by_score"] = {k: int(v) for k, v in info.score.value_counts().sort_index().items()}
R["by_format"] = {f"Bo{k}": int(v) for k, v in info.fmt.value_counts().sort_index().items()}
R["informative"] = {k: int((info.score == k).sum()) for k in ("2-1", "3-1", "3-2")}
R["informative_total"] = int(info.score.isin(["2-1", "3-1", "3-2"]).sum())
R["sweeps_total"] = int(info.score.isin(["2-0", "3-0"]).sum())
def blk(k):
    g = info[k]
    return dict(series=int(len(g)), maps=int(g.n.sum()), transitions=int((g.n - 1).sum()), bo3=int((g.fmt == 3).sum()), bo5=int((g.fmt == 5).sum()),
                informative=int(g.score.isin(["2-1", "3-1", "3-2"]).sum()), competitions=int(g.tour.nunique()), repeat_rate=rep(k) if k.sum() else float("nan"))
R["by_season"] = {int(s): dict(all=blk(season == s), major=blk((season == s) & major), other=blk((season == s) & ~major)) for s in np.unique(season)}
R["by_tier"] = dict(major=blk(major), other=blk(~major), all=blk(np.ones(N, bool)))
R["elo"] = dict(abs_mean=float(D["absElo"].mean()), abs_median=float(np.median(D["absElo"])), share_lt50=float((D["absElo"] < 50).mean()), share_ge150=float((D["absElo"] >= 150).mean()),
                series_with_a_team_first_game=int(((pd.read_parquet(L.PANEL, columns=["series", "map_no", "elo_a", "elo_b", "in_sample"]).query("in_sample and map_no == 1")[["elo_a", "elo_b"]] == 1500.0).any(axis=1)).sum()))

# ── draft regime (fearless draft read from the drafts)
tl = pd.crosstab(pd.Series(season, name="season"), pd.Series(reg, name="regime"))
R["regime_by_season"] = {int(k): {a: int(b) for a, b in v.items()} for k, v in tl.to_dict("index").items()}
R["regime_totals"] = {r: int((reg == r).sum()) for r in ("none", "soft", "hard", "mixed")}
own = pd.DataFrame(dict(season=season, n=n, own=D["own_rep"]))
R["own_repeat_share_2019_21_by_maps"] = {int(k): float(g.own.mean()) for k, g in own[own.season <= 2021].groupby("n")}
R["within_regime_error_rates"] = {r: dict(n=int((reg == r).sum()), own=float(D["own_rep"][reg == r].mean()) if (reg == r).any() else None) for r in ("none", "soft", "hard", "mixed")}
late = season >= 2025
R["fearless_2025_26"] = dict(series=int(late.sum()), fearless=int(D["fearless"][late].sum()), share=float(D["fearless"][late].mean()))
R["fearless_before_2025"] = dict(series=int((~late).sum()), fearless=int(D["fearless"][~late].sum()))
cells = D["regime_cells"].copy(); cells["first"] = cells["first"].astype(str).str[:10]; cells["last"] = cells["last"].astype(str).str[:10]
cells.to_csv(os.path.join(L.OUTD, "regime_cells.csv"), index=False)

# ── side assignment
ls, c, v = L.transitions(Y, S, M)
rows = []
for se in np.unique(season):
    k = season == se
    a = c[k][v[k] & (ls[k] == 1)]; b = c[k][v[k] & (ls[k] == 0)]
    rows.append(dict(season=int(se), n=int(v[k].sum()), p_loser_blue=float(c[k][v[k]].mean()), p_blue_given_lost_on_blue=float(a.mean()), n_lost_on_blue=int(len(a)),
                     p_blue_given_lost_on_red=float(b.mean()), n_lost_on_red=int(len(b)),
                     blue_win_rate=float(((Y[k] == (S[k] == 1)) * M[k]).sum() / M[k].sum())))
R["side_law_by_season"] = rows
pre = season <= 2025
R["side_law_pooled"] = {nm: dict(p_blue_given_lost_on_red=float(c[k][v[k] & (ls[k] == 0)].mean()), p_blue_given_lost_on_blue=float(c[k][v[k] & (ls[k] == 1)].mean()),
                                 p_loser_blue=float(c[k][v[k]].mean())) for nm, k in (("2019-25", pre), ("2026", ~pre))}
LA = Y == 0; lprev = (np.where(LA[:, 1], S[:, 0], -S[:, 0]) == 1); k = v[:, 1]; so = {}
for nm, sel in (("2019-25", season <= 2025), ("2026", season == 2026)):
    kk = k & sel
    so[nm] = {f"now_{'blue' if a else 'red'}|prev_{'blue' if b else 'red'}": [float(c[kk & (ls[:, 1] == a) & (lprev == b), 1].mean()), int((kk & (ls[:, 1] == a) & (lprev == b)).sum())] for a in (1, 0) for b in (1, 0)}
R["side_law_second_order_transition_2to3"] = so
comp = pd.factorize(pd.Series(list(zip(D["tournament"], season, D["bo5"]))))[0]   # descriptive only: the side law itself is by season x format (lib.SideLaw)
tab = pd.DataFrame(dict(tournament=D["tournament"], season=season, bo5=D["bo5"], g=comp)).drop_duplicates("g").set_index("g").sort_index()
ii, mm = np.nonzero(v); n2 = np.zeros((len(tab), 2, 2)); np.add.at(n2, (comp[ii], ls[ii, mm], c[ii, mm]), 1)   # [group, side the loser just played, side it plays next]
tab["n_lost_red"] = n2[:, 0].sum(1); tab["p_blue_lost_red"] = n2[:, 0, 1] / np.maximum(n2[:, 0].sum(1), 1)
tab["n_lost_blue"] = n2[:, 1].sum(1); tab["p_blue_lost_blue"] = n2[:, 1, 1] / np.maximum(n2[:, 1].sum(1), 1)
tab.to_csv(os.path.join(L.OUTD, "side_law_cells.csv"), index=False)
R["side_law_cells"] = int(len(tab))
a_, b_ = tab.p_blue_lost_blue, tab.p_blue_lost_red; w_ = tab.n_lost_red + tab.n_lost_blue
rule = np.select([(a_ <= 0.1) & (b_ >= 0.9), (a_ >= 0.85) & (b_ >= 0.85), (a_ <= 0.5) & (b_ <= 0.5)], ["sides alternate", "loser takes blue", "loser mostly red"], "mixed")
R["side_rule_classes_transitions"] = {r: int(w_[rule == r].sum()) for r in sorted(set(rule))}
F = D["F"]; fp = {}
for se in (2025, 2026):
    k = season == se; mm = v[k]; f_ = F[k][:, 1:]; kn = mm & (f_ != 0)
    lo = (Y[k][:, :-1] == 0); a_blue = S[k][:, 1:] == 1; a_fp = f_ == 1
    r = dict(n_transitions=int(mm.sum()), coverage=float(kn.sum() / max(mm.sum(), 1)))
    if kn.sum() > 50:
        lf = np.where(lo, a_fp, ~a_fp)[kn]
        r.update(p_loser_first_pick=float(lf.mean()), p_blue_side_has_first_pick=float((a_blue == a_fp)[kn].mean()))
    fp[se] = r
R["first_pick"] = fp
L.merge_results("sample", R)
print({k: R[k] for k in ("n_series", "n_maps", "n_transitions", "by_format", "by_score", "by_tier", "regime_by_season", "side_law_by_season", "side_law_pooled", "first_pick", "elo", "fearless_2025_26")})
