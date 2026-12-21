"""lib - shared machinery of the pipeline: the panel loader, the side law, the ordering test, the
random-effects logit, cluster-robust (series / competition / team-dyadic) standard errors, the series formula and the simulator.

Notation.  A series is a sequence of maps m = 1..t between teams A and B (A = the team on blue in map 1).
y_m = 1 if A wins map m, s_m = +1 / -1 if A plays blue / red, w_m = 2 y_{m-1} - 1 (0 for map 1).

Null model (maps conditionally independent, constant strength within the series):
        logit P(y_m = 1 | past) = theta + beta * s_m            theta arbitrary, one per series
Side law: the side of map m+1 is drawn from q(s_{m+1} | results and sides so far); q does not involve theta.

Why theta cancels (exact test J).  The probability of a complete path (y, s) given s_1 is
        prod_m  exp(y_m (theta + beta s_m)) / (1 + exp(theta + beta s_m))   *   prod_m q(s_{m+1} | history_m)
      = exp(theta * W + beta * sum y_m s_m) / [ (1+e^{theta+beta})^{n_blue} (1+e^{theta-beta})^{t-n_blue} ] * Q(path)
with W = A's wins and n_blue = A's maps on blue.  Fix the final score (so t and W), the series winner, the map-1
side and n_blue: every factor that contains theta is then the same for all admissible paths, so
        P(path | score, winner, s_1, n_blue)  is proportional to  exp(beta * sum y_m s_m) * Q(path)
whatever theta is - no distribution for theta, no strength covariate.  beta (one side effect per side group, SIDE_BY) is profiled by
conditional maximum likelihood and Q is the plug-in side law (first-order Markov in the loser's current side, by
season x Bo5 x transition, plain frequencies, and tilted (coefficients fitted once on all series) by the pre-series ratings of the
loser and of its opponent: the stronger team takes blue more often, and ratings are fixed before the series).  A tilt exp(lambda * R) on a statistic R of
the ordering tests the null; for R = number of repeats, lambda is on the scale of the momentum coefficient b
in logit P = theta + beta s_m + b w_m, because sum_m y_m w_m = R + constant on the conditioning set.

Sensitivity variants:  S = sides treated as exogenous (the realised side sequence is kept for every ordering);
C = history-free sides (condition on the loser's side-choice path, valid only if "loser takes blue next" is
independent of the history);  J2 = J with a second-order side law (also the loser's side one map earlier).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, itertools, re, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize, brentq
from scipy.stats import norm, chi2
from scipy.special import betaln, comb
warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # repository root
GAMES = os.path.join(HERE, "data", "oe_games.parquet")                      # the match records (Oracle's Elixir), the only input
PANEL = os.path.join(HERE, "data", "panel.parquet")                         # the built sample (build.py)
RATIOS = os.path.join(HERE, "data", "win_ratios.parquet")                   # the win ratios (ratios.py)
OUTD = os.path.join(HERE, "out")
RES = os.path.join(OUTD, "results.json")
TABD = os.path.join(OUTD, "tables")
FIGD = os.path.join(OUTD, "fig")
SCRATCH = os.path.join(HERE, "scratch")                                     # partial simulation runs (not tracked)
NPROC = min(8, int(os.environ.get("IID_NPROC", "6")))
SEED = 20261110
T = 5
ROLES = ["top", "jungle", "mid", "bot", "sup"]
RE_GTOL = 0.05  # largest gradient component accepted at a random-effects optimum (log-likelihoods are of order 1e4)
ELO0 = 1500.0   # centre of the rating scale (the start value of build.py)
ERAS = ["2019-21", "2022-24", "2025", "2026"]
SIDE_BY = "season"   # the blue-side advantage beta is separate for each "season" (the map changes every season) | "era" | "common"


def expit(x): return 1.0 / (1.0 + np.exp(-x))
def pp(b): return 100.0 * (expit(np.asarray(b, float)) - 0.5)          # logit momentum -> percentage points at equal strength


def merge_results(section, obj, path=RES):
    """read-modify-write of out/results.json (one section per stage); a NaN or infinity anywhere raises"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import fcntl
    with open(path + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        R = json.load(open(path)) if os.path.exists(path) else {}
        R[section] = obj
        tmp = path + ".tmp"; json.dump(R, open(tmp, "w"), indent=1, default=_js, allow_nan=False); os.replace(tmp, path)
    print(f"[results.json] section '{section}' written")


def _js(o):
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.bool_,)): return bool(o)
    return str(o)


def results(path=RES): return json.load(open(path))


# ════════════════════════════════════ data ════════════════════════════════════
def _pack(P, sid, idx, pos, a_win, a_blue):
    def pad(v, fill=0.0, dtype=float):
        a = np.full((len(sid), T), fill, dtype=dtype); a[idx, pos] = np.asarray(v); return a
    return pad(a_win), pad(np.where(np.asarray(a_blue) == 1, 1.0, -1.0)), pad(np.ones(len(P))), pad


def load(path=PANEL, sample="paper"):
    """panel -> padded arrays, one row per series, team A = blue in map 1.
    sample='paper': the paper's sample (Bo3 and Bo5; the panel's flag in_sample);  'multi': every valid multi-map series (adds the 1-1 series and
    the 2-0 and 2-1 series of the best-of-two splits)."""
    if sample not in ("paper", "multi"): raise ValueError(f"unknown sample {sample!r}")   # a typo must not select the other sample
    P = pd.read_parquet(path)
    P = P[P.in_sample] if sample == "paper" else P[P.n >= 2]
    P = P.sort_values(["series", "map_no"])
    sid, idx = np.unique(P.series.to_numpy(), return_inverse=True); pos = P.map_no.to_numpy() - 1
    Y, S, M, pad = _pack(P, sid, idx, pos, P.a_win, P.a_blue)
    g = P.groupby("series").first().reindex(sid)
    fp = P.a_first_pick.map({1.0: 1.0, 0.0: -1.0}).fillna(0.0)
    D = dict(sid=sid, Y=Y, S=S, M=M, F=pad(fp), elo=g.elo_diff.to_numpy() / 400.0, season=g.season.to_numpy().astype(int),
             tournament=g.tournament.to_numpy(), split=g.split.fillna("NA").to_numpy(), date=pd.to_datetime(g.date).to_numpy(),
             fmt=g.fmt.to_numpy(float), score=g.score.to_numpy(), teamA=g.teamA.to_numpy(), teamB=g.teamB.to_numpy(),
             own_rep=g.own_rep.to_numpy().astype(bool), cross_rep=g.cross_rep.to_numpy().astype(bool), tier=g.tier.to_numpy(),
             cs_has_bo2=g.cs_has_bo2.to_numpy().astype(bool))
    gid = np.full((len(sid), T), None, dtype=object); gid[idx, pos] = P.game_id.to_numpy(); D["gid"] = gid
    _derive(D)
    if not np.allclose(g.elo_a - g.elo_b, g.elo_diff): raise ValueError("elo_diff is not elo_a - elo_b")
    D["Zc"] = chooser((g.elo_a.to_numpy() - ELO0) / 400.0, (g.elo_b.to_numpy() - ELO0) / 400.0, D["season"])
    D["regime"], D["regime_cells"] = regimes(D)
    D["fearless"] = np.isin(D["regime"], ["soft", "hard"])
    return D


def _derive(D):
    D["n"] = D["M"].sum(1).astype(int); D["N"] = len(D["Y"])
    D["bo5"] = (D["fmt"] == 5).astype(int); D["need"] = np.where(D["bo5"] == 1, 3, 2); D["fixed2"] = D["fmt"] == 2
    D["major"] = D["tier"] == "major"
    names = pd.Index(np.unique(np.r_[D["teamA"].astype(str), D["teamB"].astype(str)]))
    D["tA"] = names.get_indexer(D["teamA"].astype(str)); D["tB"] = names.get_indexer(D["teamB"].astype(str))
    D["pair"] = pd.factorize(pd.Series(list(zip(np.minimum(D["tA"], D["tB"]), np.maximum(D["tA"], D["tB"])))))[0]
    D["comp"] = pd.factorize(pd.Series(D["tournament"].astype(str)))[0]
    D["era"] = np.select([D["season"] <= 2021, D["season"] <= 2024, D["season"] == 2025, D["season"] == 2026], [0, 1, 2, 3], -1)
    if (D["era"] < 0).any(): raise ValueError("season outside ERAS: extend ERAS before using a sample that runs past 2026")
    D["sg"] = {"season": D["season"], "era": D["era"], "common": np.zeros(D["N"], int)}[SIDE_BY]   # side-effect group of each series
    D["absElo"] = np.abs(D["elo"]) * 400.0
    wa = (D["Y"] * D["M"]).sum(1); D["wa"] = wa.astype(int); D["wb"] = D["n"] - D["wa"]
    D["sf"] = pd.factorize(pd.Series(list(zip(D["season"], D["bo5"]))))[0]                          # season x format: the cell of the side law
    D["W"] = lagw(D["Y"], D["M"])


def chooser(ea, eb, season):  # Time: O(N)
    """(N, 2, 4) covariates of the team that lost a game, for the side law: [.., 0, :] if that team is A, [.., 1, :] if B.
    Columns: own rating, opponent's rating (centred, /400), each separately for seasons to 2025 and for 2026 (the
    first-selection rule).  All are fixed before the series, so the law stays free of theta."""
    base = np.stack([np.stack([ea, eb], 1), np.stack([eb, ea], 1)], 1); new = (season == 2026)[:, None, None]
    return np.concatenate([base * ~new, base * new], 2)


def lagw(Y, M):
    W = np.zeros_like(Y); W[:, 1:] = (2 * Y[:, :-1] - 1) * M[:, 1:]; return W


def subset(D, sel):
    """row subset of every per-series array"""
    N = D["N"]; out = {}
    for k, v in D.items():
        out[k] = v[sel] if isinstance(v, np.ndarray) and v.shape[:1] == (N,) else v
    out["N"] = int(np.sum(sel)) if np.asarray(sel).dtype == bool else len(sel)
    return out


def lineups(D):  # Time: O(games)
    """(changed, unknown) per series, from the player names of the match records.  changed: a team fields a different five
    in some game of the series (a swap of roles among the same five is not a change); unknown: a player name is missing."""
    G = pd.read_parquet(GAMES, columns=["game_id"] + [f"pl_{s}_{r}" for s in ("blue", "red") for r in ROLES]).set_index("game_id")
    i, g = np.nonzero(D["M"]); P = G.loc[D["gid"][i, g]].to_numpy(object); blue = (D["S"][i, g] == 1)[:, None]   # .loc raises on a game the file lacks
    def many(X): return pd.Series(["|".join(sorted(map(str, r))) for r in X]).groupby(i).nunique().to_numpy() > 1   # more than one five in the series
    return many(np.where(blue, P[:, :5], P[:, 5:])) | many(np.where(blue, P[:, 5:], P[:, :5])), pd.Series(pd.isna(P).any(1)).groupby(i).any().to_numpy()


# ───────────── draft regime from the drafts themselves ─────────────
OWN_NONE = 0.60     # share of series with an own-champion repeat at or above this: no fearless rule
OWN_FEAR = 0.12     # at or below this: fearless (soft if cross-team repeats still occur, hard if they do not)
MIN_CELL = 5


def regimes(D):
    """Draft regime per series.  own = some team re-picks a champion it already played in the series (impossible under
    any fearless rule); cross = some champion is picked twice in the series by anyone (impossible under 'hard' fearless).
    A cell (tournament, season, split) is  none: share(own) >= 0.60;  soft: share(own) <= 0.12 < share(cross);
    hard: both <= 0.12.  Cells in between are re-split by calendar month, then pooled to the tournament-season; what is
    still unresolved (or has < 5 series) is 'none' before 2022 and 'mixed' afterwards (kept in pooled analyses, left
    out of regime contrasts).  Without a fearless rule 84 % of 2-map and 98 % of 3-map series show an own repeat."""
    info = pd.DataFrame(dict(tournament=D["tournament"], season=D["season"], split=D["split"], own=D["own_rep"], cross=D["cross_rep"],
                             month=pd.to_datetime(D["date"]).month, n=D["n"], date=D["date"]))

    def classify(o, c, k):
        if k < MIN_CELL: return None
        if o >= OWN_NONE: return "none"
        if o <= OWN_FEAR: return "hard" if c <= OWN_FEAR else "soft"
        return None
    reg = pd.Series([None] * len(info), dtype=object); level = pd.Series(["-"] * len(info), dtype=object)
    for lev, keys in (("split", ["tournament", "season", "split"]), ("month", ["tournament", "season", "split", "month"]), ("season", ["tournament", "season"])):
        todo = reg.isna()
        if not todo.any(): break
        a = info[todo].groupby(keys).agg(o=("own", "mean"), c=("cross", "mean"), k=("own", "size"))
        lab = {ix: classify(r.o, r.c, r.k) for ix, r in a.iterrows()}
        kk = list(zip(*[info.loc[todo, c] for c in keys]))
        vals = [lab.get(k if len(keys) > 1 else k[0]) for k in kk]
        reg[todo] = vals; level[todo & reg.notna()] = lev
    todo = reg.isna()                                    # left-overs (tiny cells): the tournament-season as a whole, if it is clear-cut
    if todo.any():
        a = info.groupby(["tournament", "season"]).agg(o=("own", "mean"), c=("cross", "mean"), k=("own", "size"))
        lab = {ix: classify(r.o, r.c, r.k) for ix, r in a.iterrows()}
        reg[todo] = [lab.get(k) for k in zip(info.loc[todo, "tournament"], info.loc[todo, "season"])]; level[todo & reg.notna()] = "season-all"
    todo = reg.isna()
    reg[todo & (info.season <= 2021)] = "none"; reg[reg.isna()] = "mixed"
    info["regime"] = reg.to_numpy(); info["level"] = level.to_numpy()
    cells = info.groupby(["tournament", "season", "split"]).agg(n=("own", "size"), own=("own", "mean"), cross=("cross", "mean"), first=("date", "min"), last=("date", "max"),
                                                                 regime=("regime", lambda s: "/".join(sorted(set(s))))).reset_index()
    return info["regime"].to_numpy(), cells


# ════════════════════════════════════ side law ════════════════════════════════════
def transitions(Y, S, M):
    """for the loser of map m: ls = its side at m (1 blue), c = its side at m+1 (1 blue), v = transition exists; (N, T-1)"""
    LA = Y == 0
    ls = (np.where(LA, S, -S)[:, :-1] == 1).astype(int)
    c = (np.where(LA[:, :-1], S[:, 1:], -S[:, 1:]) == 1).astype(int)
    v = M[:, 1:] == 1
    return ls, c, v


_TR = np.array([0, 1, 2, 2])


EMPTY = 0.5  # value given to a cell that cannot occur; never read (checked: the estimates do not move when it is changed)


def _freq(n):  # Time: O(cells)
    """Share of blue in each cell.  A cell with no transitions cannot occur (a best-of-three has no later transition)
    and gets EMPTY, because the vectorised likelihood multiplies it by zero and a NaN would spread."""
    tot = n.sum(-1); p = np.divide(n[..., 1], tot, out=np.full(tot.shape, EMPTY), where=tot > 0)
    if ((p == 0) | (p == 1)).any(): raise ValueError("side-selection cell with one side only: orderings through it would get probability 0")
    return p


class SideLaw:
    """P(loser of map m plays blue in m+1 | cell, transition index (1->2, 2->3, later), side the loser just played, who the
    loser is).  Cell part: the plain frequency in cell x transition x side just played, cell k = (season, Bo5?): 80 cells that
    can occur, the smallest with 137 transitions.  Z (N, 2, p), from chooser(): covariates of the loser if it is A / B; they tilt the
    cell law on the logit scale, logit q = logit(cell law) + Z eta + constant, by maximum likelihood (eta[-1] is the constant).  Z=None
    is the cell law alone.  order=2 adds the side the same team played one map earlier (transitions 2->3 and later)."""

    def __init__(self, Y, S, M, k, Z, order=1):
        ls, c, v = transitions(Y, S, M); N = len(Y)
        if Z is not None: Z = np.concatenate([Z, np.ones(Z.shape[:2] + (1,))], 2)     # constant last: the shifted law is calibrated on average
        self.order, self.Z = order, Z
        ii, mm = np.nonzero(v); tr = _TR[mm]; a = ls[ii, mm]; y = c[ii, mm]
        n3 = np.zeros((k.max() + 1, 3, 2, 2)); np.add.at(n3, (k[ii], tr, a, y), 1)
        self.p3 = _freq(n3)[k]                                                   # (N, 3, 2): the cell law of each series
        LA = Y == 0
        if order == 2:
            lprev = np.zeros((N, T - 1), int); lprev[:, 1:] = (np.where(LA[:, 1:-1], S[:, :-2], -S[:, :-2]) == 1)   # the loser's side one map earlier
            kk = mm >= 1; b = lprev[ii, mm]
            n4 = np.zeros((k.max() + 1, 2, 2, 2, 2)); np.add.at(n4, (k[ii[kk]], tr[kk] - 1, a[kk], b[kk], y[kk]), 1)
            self.p4 = _freq(n4)[k]                                               # (N, 2, 2, 2)
        self.eta = None
        if Z is not None:                                                        # tilt: logit with the cell law as offset
            who = (~LA[ii, mm]).astype(int); p = self.p3[ii, tr, a]
            if order == 2: p = np.where(kk, self.p4[ii, np.maximum(tr - 1, 0), a, b], p)
            X = Z[ii, who]; off = np.log(p) - np.log1p(-p); eta = np.zeros(X.shape[1])
            for _ in range(50):
                pr = expit(off + X @ eta); st = np.linalg.solve((X * (pr * (1 - pr))[:, None]).T @ X + 1e-8 * np.eye(len(eta)), X.T @ (y - pr)); eta += st
                if np.abs(st).max() < 1e-10: break
            else: raise RuntimeError("side-law tilt did not converge")
            self.eta = eta

    def probs(self):
        """(N, 3, 2, 2): P(loser -> blue | transition class, loser's side now (0 red, 1 blue), loser is A (0) / B (1));
        order 2 also returns (N, 2, 2, 2, 2) with the loser's side one map earlier before the last axis"""
        sh = np.zeros((len(self.p3), 2)) if self.Z is None else self.Z @ self.eta      # (N, 2) logit shift by who lost
        tilt = lambda p, s_: expit(np.log(p)[..., None] - np.log1p(-p)[..., None] + s_)
        q3 = tilt(self.p3, sh[:, None, None, :])
        return q3 if self.order == 1 else (q3, tilt(self.p4, sh[:, None, None, None, :]))


# ════════════════════════════════════ exact conditional tests ════════════════════════════════════
def admissible(w, l):
    out = []
    for o in itertools.product((0, 1), repeat=w + l):
        a = b = 0; stop = None
        for m, v in enumerate(o):
            a += v; b += 1 - v
            if a == w or b == w: stop = m; break
        if stop == w + l - 1 and a == w: out.append(o)
    return out


ADM = {3: admissible(2, 1), 4: admissible(3, 1), 5: admissible(3, 2)}           # keyed by number of maps
STATS = ["rep", "rep_m2", "rep_m3p", "rep_dec", "rep_nondec", "lag2", "state", "lead", "time", "repcount", "dec", "late"]


def ord_stats(o):
    """sum_m o_m x_m(history) for each regressor x of a dynamic logit (winner's perspective; all x antisymmetric in the
    teams except 'time', which is multiplied by the winner's Elo edge when used).  repcount = plain number of repeats."""
    t = len(o); need = 2 if t == 3 else 3; wa = wb = 0; r = dict.fromkeys(STATS, 0.0)
    for m in range(t):
        if m >= 1:
            w = 2 * o[m - 1] - 1
            r["rep"] += o[m] * w
            r["rep_m2" if m == 1 else "rep_m3p"] += o[m] * w
            r["rep_dec" if (wa == wb == need - 1) else "rep_nondec"] += o[m] * w
            r["repcount"] += float(o[m] == o[m - 1])
        if m >= 2: r["lag2"] += o[m] * (2 * o[m - 2] - 1)
        r["state"] += o[m] * (int(wa == need - 1 and wb < need - 1) - int(wb == need - 1 and wa < need - 1))
        r["lead"] += o[m] * np.sign(wa - wb)
        r["time"] += o[m] * m
        r["dec"] += o[m] * float(wa == wb == need - 1)
        r["late"] += o[m] * float(m >= 1)
        wa += o[m]; wb += 1 - o[m]
    return [r[k] for k in STATS]


def _code(a): return (a * (2 ** np.arange(a.shape[1]))[None, :]).sum(1).astype(int)


def _trans_counts(o, so):
    """loser-transition counts of a (results, sides) path: first-order (3,2,2,2) and second-order (2,2,2,2,2); the axis
    before the last is who lost the map (0 = the team the path is written for, 1 = its opponent)"""
    c1 = np.zeros((3, 2, 2, 2)); c2 = np.zeros((2, 2, 2, 2, 2)); t = len(o)
    for m in range(t - 1):
        sg = 1 if o[m] == 0 else -1
        a = int(sg * so[m] == 1); b = int(sg * so[m + 1] == 1); d = o[m]
        c1[min(m, 2), a, d, b] += 1
        if m >= 1: c2[min(m, 2) - 1, a, int(sg * so[m - 1] == 1), d, b] += 1
    return c1, c2


_CAND = {}


def _cands(mode, t, s1, nb, ccode=None):
    key = (mode, t, s1, nb, ccode)
    if key in _CAND: return _CAND[key]
    out = []
    if mode == "J":
        for rest in itertools.product((1, -1), repeat=t - 1):
            so = (s1,) + rest
            if sum(v == 1 for v in so) != nb: continue
            for o in ADM[t]:
                c1, c2 = _trans_counts(o, so)
                out.append((o, so, c1, c2))
    elif mode == "C":
        cp = [(ccode >> m) & 1 for m in range(t - 1)]
        for o in ADM[t]:
            so = [s1]
            for m in range(t - 1): so.append(1 if ((o[m] == 0) == (cp[m] == 1)) else -1)
            if sum(v == 1 for v in so) != nb: continue
            out.append((o, tuple(so), None, None))
    res = dict(oc=np.array([sum(v << m for m, v in enumerate(o)) for o, *_ in out], int),
               sc=np.array([sum(int(v == 1) << m for m, v in enumerate(so)) for _, so, *_ in out], int),
               F=np.array([sum(a * b for a, b in zip(o, so)) for o, so, *_ in out], float),
               ST=np.array([ord_stats(o) for o, *_ in out], float).reshape(-1, len(STATS)))
    if mode == "J":
        res["C1"] = np.array([c for *_, c, _ in out]); res["C2"] = np.array([c for *_, c in out])
    _CAND[key] = res
    return res


class CSet:
    """conditional candidate sets of one test mode.  i = series index, column OB = the observed path"""

    def __init__(self, i, flip, t, F, ST, LP, MK, OB, sg):
        self.i, self.flip, self.t, self.F, self.ST, self.LP, self.MK, self.OB = i, flip, t, F, ST, LP, MK, OB
        self.n = len(i); self.sg = np.asarray(sg)                     # sg: side-effect group of every series (data index)


def build(Y, S, M, sg, mode="J", law=None):
    """mode J / J2 (law = SideLaw of order 1 / 2), C, S.  sg: side-effect group per series (D["sg"]), the default
    grouping of the side effect in cl_fit"""
    n = M.sum(1).astype(int); parts = []
    if mode in ("J", "J2"):
        pr = law.probs()
        p3, p4 = (pr, None) if mode == "J" else pr
        fl = (Y * M).sum(1) < n / 2                                            # paths are written for the series winner: swap who lost
        p3 = np.where(fl[:, None, None, None], p3[..., ::-1], p3)
        L1 = np.stack([np.log1p(-p3), np.log(p3)], -1)                        # (N,3,2,2,2) [.., who, b]
        if p4 is not None: p4 = np.where(fl[:, None, None, None, None], p4[..., ::-1], p4)
        L2 = None if p4 is None else np.stack([np.log1p(-p4), np.log(p4)], -1)  # (N,2,2,2,2,2)
    for t in (3, 4, 5):
        rows = np.nonzero(n == t)[0]
        if len(rows) == 0: continue
        y = Y[rows, :t].astype(int); s = S[rows, :t].astype(int); wa = y.sum(1); need = 2 if t == 3 else 3
        flip = wa < t - wa
        y = np.where(flip[:, None], 1 - y, y); s = np.where(flip[:, None], -s, s)
        ok = (y.sum(1) == need) & (y[:, -1] == 1)
        rows, y, s, flip = rows[ok], y[ok], s[ok], flip[ok]
        yc = _code(y); sc = _code((s == 1).astype(int)); nb = (s == 1).sum(1); s1 = s[:, 0]
        if mode == "S":
            O = np.array(ADM[t]); F = s @ O.T; ST = np.array([ord_stats(tuple(o)) for o in O])
            oc = _code(O); ob = np.argmax(yc[:, None] == oc[None, :], 1)
            parts.append((rows, flip, np.full(len(rows), t), F.astype(float), np.broadcast_to(ST, (len(rows),) + ST.shape).copy(), np.zeros(F.shape), np.ones(F.shape, bool), ob))
            continue
        if mode == "C":
            cpath = ((s[:, 1:] == 1) == (y[:, :-1] == 0)).astype(int); cc = _code(cpath)
            keys = np.stack([s1, nb, cc], 1)
        else:
            keys = np.stack([s1, nb], 1)
        uk, inv = np.unique(keys, axis=0, return_inverse=True); inv = inv.ravel()
        for j, kk in enumerate(uk):
            m = inv == j; r = rows[m]
            cd = _cands("C", t, int(kk[0]), int(kk[1]), int(kk[2])) if mode == "C" else _cands("J", t, int(kk[0]), int(kk[1]))
            K = len(cd["oc"])
            if K < 2: continue
            ob = np.argmax((yc[m][:, None] == cd["oc"][None, :]) & (sc[m][:, None] == cd["sc"][None, :]), 1)
            assert ((cd["oc"][ob] == yc[m]) & (cd["sc"][ob] == sc[m])).all()
            F = np.broadcast_to(cd["F"], (len(r), K)).copy(); ST = np.broadcast_to(cd["ST"], (len(r), K, len(STATS))).copy()
            if mode == "C": LP = np.zeros((len(r), K))
            elif mode == "J": LP = np.einsum("kabdc,iabdc->ik", cd["C1"], L1[r])
            else:
                C1f = cd["C1"].copy(); C1f[:, 1:] = 0                              # first transition: first-order law
                LP = np.einsum("kabdc,iabdc->ik", C1f, L1[r]) + np.einsum("kabedc,iabedc->ik", cd["C2"], L2[r])
            parts.append((r, flip[m], np.full(len(r), t), F, ST, LP, np.ones((len(r), K), bool), ob))
    K = max(p[3].shape[1] for p in parts); ntot = sum(len(p[0]) for p in parts)
    F = np.zeros((ntot, K)); ST = np.zeros((ntot, K, len(STATS))); LP = np.zeros((ntot, K)); MK = np.zeros((ntot, K), bool)
    I = np.zeros(ntot, int); FL = np.zeros(ntot, bool); TT = np.zeros(ntot, int); OB = np.zeros(ntot, int); a = 0
    for r, fl, tt, f, st, lp, mk, ob in parts:
        b = a + len(r); k = f.shape[1]
        I[a:b], FL[a:b], TT[a:b], OB[a:b] = r, fl, tt, ob
        F[a:b, :k], ST[a:b, :k], LP[a:b, :k], MK[a:b, :k] = f, st, lp, mk; a = b
    o = np.argsort(I, kind="stable")
    return CSet(I[o], FL[o], TT[o], F[o], ST[o], LP[o], MK[o], OB[o], sg)


def _cl_solve(X, MK, OB, OFF, th0=None):
    n, K, P = X.shape; th = np.zeros(P) if th0 is None else th0.copy(); ar = np.arange(n)

    def probs(th):
        u = (X @ th if P else np.zeros((n, K))) + OFF; u = np.where(MK, u, -np.inf); mx = u.max(1, keepdims=True)
        lz = mx[:, 0] + np.log(np.exp(u - mx).sum(1)); return u, lz, np.exp(u - lz[:, None])
    for _ in range(100 if P else 0):
        u, lz, pi = probs(th)
        xb = (pi[:, :, None] * X).sum(1); g = (X[ar, OB] - xb).sum(0)
        H = np.einsum("nk,nkp,nkq->pq", pi, X, X) - xb.T @ xb
        step = np.linalg.solve(H + 1e-10 * np.eye(P), g); step = np.clip(step, -2, 2); th = th + step
        if np.abs(step).max() < 1e-10: break
    else:
        if P: raise RuntimeError(f"conditional ML did not converge in 100 Newton steps (last step {np.abs(step).max():.2e})")
    u, lz, pi = probs(th); ll = float((u[ar, OB] - lz).sum())
    if P == 0: return th, np.zeros((0, 0)), ll, pi
    xb = (pi[:, :, None] * X).sum(1); H = np.einsum("nk,nkp,nkq->pq", pi, X, X) - xb.T @ xb
    return th, np.linalg.pinv(H), ll, pi


def cl_fit(cs, tests=(("rep", None),), sel=None, zn=None, names=None, fix_beta=None, profile=False, levels=(0.95, 0.99), scores=False):
    """Conditional ML.  tests: sequence of (statistic[, z[, antisym]]) with z None or a per-series multiplier indexed like
    the data arrays; antisym=True for a covariate that changes sign with the team label (e.g. A's Elo edge).
    zn: side-effect nuisance.  None: one beta per side group (cs.sg) present in the selection; "common": one beta;
    or a list of per-series arrays, one beta each.
    sel: boolean per-series selector (data index).  Returns estimates, Wald se, LR and score tests against the
    nuisance-only model, observed and null-expected statistic; profile=True adds profile-likelihood limits (one test)."""
    k = np.ones(cs.n, bool) if sel is None else np.asarray(sel)[cs.i]
    F, ST, LP, MK, OB, ii = cs.F[k], cs.ST[k], cs.LP[k], cs.MK[k], cs.OB[k], cs.i[k]
    cols = []; nn = []
    if fix_beta is None:
        if zn is None: zn = [cs.sg == g for g in np.unique(cs.sg[ii])]
        elif isinstance(zn, str):
            if zn != "common": raise ValueError(f"unknown side-effect grouping {zn!r}")
            zn = [None]
        for j, z in enumerate(zn):
            cols.append(F if z is None else F * np.asarray(z, float)[ii][:, None]); nn.append(f"beta{j}")
        if getattr(cs, "F2", None) is not None: cols.append(cs.F2[k]); nn.append("phi")
    off = LP if fix_beta is None else LP + fix_beta * F
    p0 = len(cols); tn = []
    for j, tst in enumerate(tests):
        st = tst[0]; z = tst[1] if len(tst) > 1 else None; anti = len(tst) > 2 and tst[2]
        base = ST[:, :, STATS.index(st)]
        if z is not None:
            zz = np.asarray(z, float)[ii]
            if anti: zz = zz * np.where(cs.flip[k], -1.0, 1.0)      # covariate defined for team A -> series winner's perspective
            base = base * zz[:, None]
        cols.append(base); tn.append(names[j] if names else (st if z is None else f"{st}x{j}"))
    X = np.stack(cols, 2) * MK[:, :, None] if cols else np.zeros(F.shape + (0,))
    th0, cov0, ll0, pi0 = _cl_solve(X[:, :, :p0], MK, OB, off)
    th1, cov, ll1, _ = _cl_solve(X, MK, OB, off, np.r_[th0, np.zeros(len(tn))])
    if 2 * (ll1 - ll0) < -1e-6: raise RuntimeError(f"conditional likelihood: full model below the nuisance-only fit (LR {2 * (ll1 - ll0):.3e})")
    if (np.diag(cov) <= 0).any() or (np.diag(cov0) <= 0).any(): raise RuntimeError("conditional likelihood: non-positive variance (singular information)")
    out = dict(n=int(k.sum()), ll0=ll0, ll1=ll1, LR=float(max(2 * (ll1 - ll0), 0.0)), df=len(tn),
               nuis={a: float(b) for a, b in zip(nn, th1[:p0])}, nuis_se={a: float(np.sqrt(cov[j, j])) for j, a in enumerate(nn)},
               nuis0={a: float(b) for a, b in zip(nn, th0)}, nuis0_se={a: float(np.sqrt(cov0[j, j])) for j, a in enumerate(nn)})
    out["p_LR"] = float(chi2.sf(out["LR"], len(tn))) if tn else None
    ar = np.arange(len(OB)); out["est"] = {}
    for j, nm in enumerate(tn):
        c = p0 + j; se = float(np.sqrt(cov[c, c])); x = X[:, :, c]
        e = (pi0 * x).sum(1)
        out["est"][nm] = dict(est=float(th1[c]), se=se, z=float(th1[c] / se) if se > 0 else float("nan"), p=float(2 * norm.sf(abs(th1[c] / se))) if se > 0 else float("nan"),
                              ci95=[float(th1[c] - 1.959964 * se), float(th1[c] + 1.959964 * se)], obs=float(x[ar, OB].sum()), exp=float(e.sum()))
    if len(tn) == 1:
        nm = tn[0]; x = X[:, :, p0]; e = (pi0 * x).sum(1)
        # efficient score test: variance of the statistic net of the nuisance directions
        if p0:
            Xn = X[:, :, :p0]; xb = (pi0[:, :, None] * Xn).sum(1)
            Vnn = np.einsum("nk,nkp,nkq->pq", pi0, Xn, Xn) - xb.T @ xb
            Vtn = np.einsum("nk,nk,nkq->q", pi0, x, Xn) - e @ xb
            Vtt = float((pi0 * x * x).sum() - (e * e).sum()); veff = Vtt - float(Vtn @ np.linalg.pinv(Vnn) @ Vtn)
        else: veff = float((pi0 * x * x).sum() - (e * e).sum())
        q = out["est"][nm]; q["z_score"] = float((q["obs"] - q["exp"]) / np.sqrt(veff)) if veff > 0 else float("nan")
        q["z_LR"] = float(np.sign(q["est"]) * np.sqrt(out["LR"]))
        if profile:
            def pl(v):
                th, _, ll, _ = _cl_solve(X[:, :, :p0], MK, OB, off + v * x)
                return ll
            q["profile"] = {}
            for lev in levels:
                crit = chi2.ppf(lev, 1) / 2; f = lambda v: pl(v) - (ll1 - crit); w = max(6 * q["se"], 0.05)
                q["profile"][f"{lev:.2f}"] = [float(brentq(f, q["est"] - w, q["est"])), float(brentq(f, q["est"], q["est"] + w))]
    out["cov"] = cov[p0:, p0:].tolist(); out["names"] = tn
    if scores:                                               # per-series scores and information of the full model
        _, _, _, pi1 = _cl_solve(X, MK, OB, off, th1)
        xb = (pi1[:, :, None] * X).sum(1); G = X[ar, OB] - xb
        H = np.einsum("nk,nkp,nkq->pq", pi1, X, X) - xb.T @ xb
        out["_G"], out["_H"], out["_idx"], out["_p0"] = G, H, ii, p0
    return out


def one(o, nm=None):
    """flatten a single-test cl_fit result"""
    nm = nm or o["names"][0]; q = dict(o["est"][nm]); q.update(n=o["n"], LR=o["LR"], p_LR=o["p_LR"], betas=o["nuis0"], betas_se=o["nuis0_se"])
    return q


# ════════════════════════════════════ logit / random-effects dynamic logit ════════════════════════════════════
def sides(D, side=None):
    """names of the side columns of design(D): one per side group present in D (SIDE_BY), or one common column"""
    return ["side"] if side == "common" or SIDE_BY == "common" else [f"side{g}" for g in np.unique(D["sg"])]


def names(D, side=None): return ["elo", *sides(D, side), "const", "b"]


def design(D, Y=None, S=None, M=None, side=None):
    """base design [elo, side columns, const, w], named names(D).  One blue-side advantage per side group (SIDE_BY)
    present in D; side="common" gives a single one (the forecasting models, which cannot know a test season's own).
    const is the intercept of team A, the team on blue in game 1: that team is not a random label (the side of game 1
    is chosen), so its unmeasured strength need not average zero.  Y, S, M: results other than D's (simulations)."""
    if Y is None: Y, S, M = D["Y"], D["S"], D["M"]
    SD = [S * M] if len(sides(D, side)) == 1 else [S * M * (D["sg"] == g)[:, None] for g in np.unique(D["sg"])]
    return [D["elo"][:, None] * M, *SD, M.copy(), lagw(Y, M)]


def live(Xs, nm):
    """a design restricted to a subsample: side columns of groups absent from it (all zero) are dropped"""
    k = [j for j, (x, a) in enumerate(zip(Xs, nm)) if not (re.fullmatch(r"side\d*", a) and not x.any())]
    return [Xs[j] for j in k], [nm[j] for j in k]


def side_of(coef, D, side=None):
    """per-series blue-side advantage from a coefficient dict {name: value or [value, ...]} of a model with design(D)"""
    v = {a: float(np.ravel(coef[a])[0]) for a in sides(D, side)}
    return np.full(D["N"], v["side"]) if "side" in v else np.array([v[f"side{g}"] for g in D["sg"]])


def logit_fit(Y, M, Xs, names, offset=None):
    """pooled logit on maps (no random effect); model-based and series-clustered standard errors"""
    SG = 2 * Y - 1; XS = np.stack(Xs, 0); k = len(Xs); th = np.zeros(k); off = 0.0 if offset is None else offset
    for _ in range(50):
        eta = np.tensordot(th, XS, 1) + off; p = expit(eta)
        r = (Y - p) * M; g = (XS * r).sum((1, 2)); wgt = p * (1 - p) * M
        H = np.einsum("ant,bnt,nt->ab", XS, XS, wgt)
        st = np.linalg.solve(H, g); th = th + st
        if np.abs(st).max() < 1e-10: break
    else: raise RuntimeError(f"pooled logit did not converge in 50 Newton steps (last step {np.abs(st).max():.2e})")
    eta = np.tensordot(th, XS, 1) + off; p = expit(eta); r = (Y - p) * M; wgt = p * (1 - p) * M
    H = np.einsum("ant,bnt,nt->ab", XS, XS, wgt); Hi = np.linalg.inv(H)
    sc = (XS * r).sum(2).T                                                   # (N, k) series scores
    V = Hi @ (sc.T @ sc) @ Hi
    ll = float(-(np.logaddexp(0, -SG * eta) * M).sum())
    return dict(n_series=int(len(Y)), n_maps=int(M.sum()), ll=ll, x=th.tolist(),
                coef={nm: [float(th[j]), float(np.sqrt(Hi[j, j])), float(np.sqrt(V[j, j]))] for j, nm in enumerate(names)}, note="coef = [estimate, model se, series-clustered se]")


_GH = {}


def _gh(n):
    if n not in _GH:
        x, w = np.polynomial.hermite_e.hermegauss(n); _GH[n] = (x, w / w.sum())
    return _GH[n]


def _numhess(g, x, h=1e-4):
    n = len(x); H = np.zeros((n, n))
    for i in range(n):
        e = np.zeros(n); e[i] = h
        H[i] = (g(x + e) - g(x - e)) / (2 * h)
    return 0.5 * (H + H.T)


def re_fit(Y, M, Xs, names, mix="normal", Zs=None, zs_names=None, n_gh=32, K=5, starts=(0.5, 1.0), se=True, offset=None, x0=None, profile=None,
           levels=(0.95, 0.99), polish=False):
    """Dynamic logit with a series random effect, sequential (map by map) likelihood:
           logit P(y_m = 1 | past) = sum_j coef_j X_jm + u,
       mix='normal':  u ~ N(0, sigma_i^2), log sigma_i = Zs_i . gamma (default one common sigma); Gauss-Hermite, n_gh nodes
       mix='disc'  :  u on K free mass points with free probabilities (no intercept in Xs; distribution-free check)
    Analytic gradient; standard errors from a finite-difference Hessian of the gradient.  profile='name' adds profile-
    likelihood confidence limits for that coefficient.  (Series are processed in blocks of equal length.)"""
    XS = np.stack(Xs, 0); k = len(Xs); N = len(Y); nmap = M.sum(1).astype(int)
    off = np.zeros_like(Y) if offset is None else offset
    if mix == "normal":
        gx, gw = _gh(n_gh); lgw = np.log(gw)
        Z = np.ones((N, 1)) if Zs is None else np.asarray(Zs, float); q = Z.shape[1]
    else:
        q = 2 * K - 1
    blocks = []
    for t in np.unique(nmap):
        ix = np.nonzero(nmap == t)[0]
        assert (M[ix, :t] == 1).all()
        blocks.append((ix, (2 * Y[ix, :t] - 1), XS[:, ix, :t], off[ix, :t]))

    def nllg(par, drop=None, extra=0.0):
        """drop = index of a coefficient held fixed at `extra` (profile likelihood)"""
        if drop is None: coef = par[:k]; rest = par[k:]
        else: coef = np.insert(par[:k - 1], drop, extra); rest = par[k - 1:]
        if mix == "normal":
            sig = np.exp(Z @ rest)
        else:
            loc = rest[:K]; a = np.r_[0.0, rest[K:]]; a = a - a.max(); pi = np.exp(a) / np.exp(a).sum(); lpi = np.log(pi)
        tot = 0.0; gc = np.zeros(k); gr = np.zeros(len(rest)); gsig = np.zeros(N) if mix == "normal" else None
        for ix, SGb, XSb, offb in blocks:
            eta = np.tensordot(coef, XSb, 1) + offb
            if mix == "normal": nodes = sig[ix, None] * gx[None, :]; lw = lgw[None, :]
            else: nodes = loc[None, :]; lw = lpi[None, :]
            A = np.clip(SGb[:, :, None] * (eta[:, :, None] + nodes[:, None, :]), -35, 35)
            E = np.exp(-A)
            lt = lw - np.log1p(E).sum(1); mx = lt.max(1, keepdims=True)
            w = np.exp(lt - mx); sw = w.sum(1); tot += float((mx[:, 0] + np.log(sw)).sum()); post = w / sw[:, None]
            R = SGb[:, :, None] * (E / (1.0 + E))                              # d log p / d eta
            de = (R * post[:, None, :]).sum(2)
            gc += (XSb * de).sum((1, 2))
            ru = R.sum(1) * post
            if mix == "normal": gsig[ix] = (ru * nodes).sum(1)
            else: gr[:K] += ru.sum(0); gr[K:] += (post - pi[None, :]).sum(0)[1:]
        if mix == "normal": gr = Z.T @ gsig
        if drop is not None: gc = np.delete(gc, drop)
        return -tot, -np.r_[gc, gr]

    def run(x0_, **kw):
        f = lambda p: nllg(p, **kw)
        r = minimize(f, x0_, jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-7})
        if polish:
            r2 = minimize(f, r.x, jac=True, method="BFGS", options={"gtol": 1e-6, "maxiter": 100})
            if r2.fun <= r.fun: r = r2
        return r

    best = None
    if x0 is not None: inits = [np.asarray(x0, float)]
    elif mix == "normal": inits = [np.r_[np.zeros(k), np.log(s0), np.zeros(q - 1)] for s0 in starts]
    else: inits = [np.r_[np.zeros(k), s0 * np.linspace(-2.0, 2.0, K), np.zeros(K - 1)] for s0 in starts]
    for xi in inits:
        r = run(xi)
        if best is None or r.fun < best.fun: best = r
    gmax = float(np.abs(nllg(best.x)[1]).max())
    if not np.isfinite(best.fun) or gmax > RE_GTOL: raise RuntimeError(f"random-effects fit not at a stationary point: max |gradient| {gmax:.2e} ({best.message})")
    x = best.x; out = dict(n_series=int(N), n_maps=int(M.sum()), ll=float(-best.fun), x=x.tolist(), mix=mix)
    sd = np.full(len(x), np.nan)
    if se:
        H = _numhess(lambda p: nllg(p)[1], x)
        cov = np.linalg.pinv(H); d = np.diag(cov); sd = np.sqrt(np.where(d > 0, d, np.nan)); out["cov_coef"] = cov[:k, :k].tolist()   # NaN, never 0, where the Hessian gives no variance
        if not np.isfinite(sd[:k]).all(): raise ValueError(f"random-effects fit: no finite standard error for coefficients {np.nonzero(~np.isfinite(sd[:k]))[0].tolist()}")   # the mixing parameters may sit on a boundary (sigma = 0): theirs stay NaN
    out["coef"] = {nm: [float(x[j]), float(sd[j])] for j, nm in enumerate(names)}
    if mix == "normal":
        zs_names = zs_names or (["log_sigma"] if q == 1 else [f"g{j}" for j in range(q)])
        out["log_sigma"] = {nm: [float(x[k + j]), float(sd[k + j])] for j, nm in enumerate(zs_names)}
        if q == 1: s = float(np.exp(x[k])); out["sigma"] = [s, float(s * sd[k])]
    else:
        loc = x[k:k + K]; a = np.r_[0.0, x[k + K:]]; pi = np.exp(a - a.max()); pi /= pi.sum(); mu = float((pi * loc).sum())
        o = np.argsort(loc)
        out["mixture"] = dict(points=loc[o].tolist(), probs=pi[o].tolist(), mean=mu, sd=float(np.sqrt((pi * (loc - mu) ** 2).sum())))
    if profile is not None:
        j = names.index(profile); xr0 = np.delete(x, j)

        def pl(v):
            r = minimize(lambda p: nllg(p, drop=j, extra=v), xr0, jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-14, "gtol": 1e-7})
            return -r.fun
        out["profile"] = {}; s_ = sd[j] if np.isfinite(sd[j]) and sd[j] > 0 else 0.03
        for lev in levels:
            crit = chi2.ppf(lev, 1) / 2; f = lambda v: pl(v) - (out["ll"] - crit); zq = np.sqrt(2 * crit)
            lim = []
            for sgn in (-1, 1):
                try: lim.append(float(brentq(f, x[j] + sgn * 0.6 * zq * s_, x[j] + sgn * 1.6 * zq * s_, xtol=2e-5)))
                except ValueError: lim.append(float(brentq(f, x[j], x[j] + sgn * 8 * zq * s_, xtol=2e-5)))
            out["profile"][f"{lev:.2f}"] = lim
    return out


def re_predict(Y, M, eta, sigma=None, points=None, probs=None, n_gh=64):
    """posterior-predictive P(A wins map m | maps 1..m-1) and the posterior mean of u before map m.
    eta (N,T) is the fixed part INCLUDING any momentum term; mixing normal(sigma) or discrete(points, probs)"""
    if points is None:
        gx, gw = _gh(n_gh); nodes = np.atleast_1d(sigma)[:, None] * gx[None, :] if np.ndim(sigma) else (sigma * gx)[None, :]; lw = np.log(gw)[None, :]
    else:
        nodes = np.asarray(points)[None, :]; lw = np.log(np.asarray(probs))[None, :]
    SG = 2 * Y - 1
    A = eta[:, :, None] + nodes[:, None, :]
    lp = -np.logaddexp(0, -SG[:, :, None] * A) * M[:, :, None]
    cum = np.cumsum(lp, 1); prev = np.concatenate([np.zeros_like(cum[:, :1]), cum[:, :-1]], 1) + lw[:, None, :]
    w = np.exp(prev - prev.max(2, keepdims=True)); w /= w.sum(2, keepdims=True)
    return (w * expit(A)).sum(2), (w * nodes[:, None, :]).sum(2)


# ════════════════════════════════════ series formula (beta-binomial) ════════════════════════════════════
def bb_series(q, n, k, l):  # Time: O(len(q) * max(l))
    """P(A wins k more games before B wins l) when A's per-game p ~ Beta(n q, n (1-q)), maps i.i.d. given p.
    Closed form: sum_{j<l} C(k-1+j, j) B(a+k, b+j) / B(a, b).  n = inf is the plug-in formula at p = q.
    After A wins w and loses v maps the posterior is Beta(a+w, b+v): call again with q' = (a+w)/(n+w+v), n' = n+w+v."""
    q, n, k, l = np.broadcast_arrays(*map(np.asarray, (q, n, k, l)))
    k, l = k.astype(int), l.astype(int); out = np.zeros(q.shape)
    if np.any((k < 1) | (l < 1)): raise ValueError("series already decided: k and l must be >= 1")
    inf = np.isinf(n); a, b = q * np.where(inf, 1.0, n), (1 - q) * np.where(inf, 1.0, n)
    for j in range(int(l.max())):
        c = comb(k - 1 + j, j) * (j < l)                                          # paths with exactly j losses
        bb = np.exp(betaln(a + k, b + j) - betaln(a, b))                           # E[p^k (1-p)^j] under the Beta
        out += c * np.where(inf, q ** k * (1 - q) ** j, bb)
    return out


def bb_loglik(q, n, w, v):
    """log-likelihood of an ordered map sequence with w wins and v losses for A (order and stopping are ignorable)"""
    if np.isinf(n): return w * np.log(q) + v * np.log1p(-q)
    a, b = q * n, (1 - q) * n
    return betaln(a + w, b + v) - betaln(a, b)


# ════════════════════════════════════ simulation ════════════════════════════════════
def simulate(D, rng, delta, beta, b, sigma, PT, intercept=0.0):
    """Series on the real skeleton (Elo, format, map-1 side, cell) with the EMPIRICAL side law PT (N,3,2,2):
    logit P(A wins m) = intercept + delta*elo + u + beta*s_m + b*w_m,  u ~ N(0, sigma^2)  (beta: a scalar or one value per series)."""
    N = D["N"]; u = rng.normal(0, 1, N) * sigma
    Y = np.zeros((N, T)); S = np.zeros((N, T)); M = np.zeros((N, T))
    s = D["S"][:, 0].copy(); w = np.zeros(N); wa = np.zeros(N); wb = np.zeros(N); alive = np.ones(N, bool); ar = np.arange(N)
    for m in range(T):
        eta = intercept + delta * D["elo"] + u + beta * s + b * w
        y = (rng.random(N) < expit(eta)).astype(float)
        Y[alive, m] = y[alive]; S[alive, m] = s[alive]; M[alive, m] = 1
        wa += y * alive; wb += (1 - y) * alive; w = 2 * y - 1
        la = (y == 0).astype(int); lsd = np.where(la == 1, s, -s)               # loser's side in this map
        cc = rng.random(N) < PT[ar, min(m, 2), (lsd == 1).astype(int), 1 - la]
        s = np.where((la == 1) == cc, 1.0, -1.0)
        alive = alive & np.where(D["fixed2"], m < 1, (wa < D["need"]) & (wb < D["need"]))
    return Y, S, M


def analyse_sim(D, Y, S, M, re=True, n_gh=32, modes=("J", "C", "S"), re_x0=None):
    """every estimator on one (simulated) dataset, as on the real data; the side law is re-estimated from that dataset"""
    out = {}
    Xs = design(D, Y, S, M); nm = names(D)
    nv = logit_fit(Y, M, Xs, nm); out["naive_b"] = nv["coef"]["b"][0]; out["naive_se"] = nv["coef"]["b"][1]
    if re:
        q = re_fit(Y, M, Xs, nm, n_gh=n_gh, starts=(0.9,), x0=re_x0)
        out["re_b"] = q["coef"]["b"][0]; out["re_se"] = q["coef"]["b"][1]; out["re_sigma"] = q["sigma"][0]
    law = SideLaw(Y, S, M, D["sf"], D["Zc"]) if "J" in modes else None
    for md in modes:
        cs = build(Y, S, M, D["sg"], md, law); o = one(cl_fit(cs))
        out[f"{md}_lam"] = o["est"]; out[f"{md}_se"] = o["se"]; out[f"{md}_z"] = o["z_LR"]; out[f"{md}_n"] = o["n"]
    return out


def check_theta_cancellation(beta=0.17, thetas=(-1.3, 0.0, 0.9), need=3, seed=3):
    """Numerical check of the derivation in the module header: enumerate EVERY complete path (results and sides) of a
    first-to-`need` series under an arbitrary first-order side law that also depends on WHICH team lost, for several strengths theta, and compare the
    conditional distribution given (number of maps, A's wins, map-1 side, A's maps on blue) (a) across theta and
    (b) with the formula exp(beta * sum y s) * Q(path) / normaliser.  Returns the largest absolute discrepancies."""
    rng = np.random.default_rng(seed); q = rng.uniform(0.15, 0.85, (3, 2, 2))       # P(loser -> blue | transition class, loser's side now, who lost)
    paths = []

    def rec(y, s_, wa, wb, lq):
        if wa == need or wb == need: paths.append((tuple(y), tuple(s_), lq)); return
        for yy in (0, 1):
            y2 = y + [yy]
            if wa + yy == need or wb + 1 - yy == need: rec(y2, s_, wa + yy, wb + 1 - yy, lq); continue
            m = len(y2) - 1; lose_side = s_[m] if yy == 0 else -s_[m]; p = q[min(m, 2), int(lose_side == 1), yy]
            for c in (1, 0):                                                       # the loser plays blue (1) / red (0) next
                nxt = (1 if c else -1) * (1 if yy == 0 else -1)
                rec(y2, s_ + [nxt], wa + yy, wb + 1 - yy, lq + np.log(p if c else 1 - p))
    rec([], [1], 0, 0, 0.0)
    key = lambda y, s_: (len(y), sum(y), s_[0], sum(v == 1 for v in s_))
    cond = []
    for th in thetas:
        pr = np.array([np.exp(sum(yy * (th + beta * ss) - np.log1p(np.exp(th + beta * ss)) for yy, ss in zip(y, s_)) + lq) for y, s_, lq in paths])
        assert abs(pr.sum() - 1) < 1e-10
        tot = {}
        for (y, s_, _), p in zip(paths, pr): tot[key(y, s_)] = tot.get(key(y, s_), 0.0) + p
        cond.append(np.array([p / tot[key(y, s_)] for (y, s_, _), p in zip(paths, pr)]))
    f = np.array([np.exp(beta * sum(yy * ss for yy, ss in zip(y, s_)) + lq) for y, s_, lq in paths]); tot = {}
    for (y, s_, _), p in zip(paths, f): tot[key(y, s_)] = tot.get(key(y, s_), 0.0) + p
    form = np.array([p / tot[key(y, s_)] for (y, s_, _), p in zip(paths, f)])
    return dict(n_paths=len(paths), n_conditioning_sets=len(tot), max_abs_diff_across_theta=float(max(np.abs(c - cond[0]).max() for c in cond)),
                max_abs_diff_from_formula=float(max(np.abs(c - form).max() for c in cond)), thetas=list(thetas), beta=beta)


def pool(n=None):
    import multiprocessing as mp
    return mp.get_context("fork").Pool(n or NPROC)


# ════════════════════════════════════ small helpers ════════════════════════════════════
def wilson(k, n, z=1.959964):
    if n == 0: return [float("nan")] * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((c - h) / d), float((c + h) / d)]


def tex_table(path, header, rows, align=None, note=None):
    """booktabs tabular snippet (no float wrapper), numbers already formatted"""
    align = align or ("l" + "r" * (len(header) - 1))
    L = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        L.append("\\midrule" if r == "-" else " & ".join(str(c) for c in r) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    if note: L.append(f"% {note}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(L) + "\n"); print("wrote", path)


# ════════════════════════════════════ cluster-robust standard errors ════════════════════════════════════
def _meat(G, cl):
    u, inv = np.unique(cl, return_inverse=True); Sg = np.zeros((len(u), G.shape[1])); np.add.at(Sg, inv, G)
    return Sg.T @ Sg, len(u)


def sandwich(G, H, idx, D):
    """G (n, p) per-series scores, H (p, p) information, idx (n,) series index into D.  Returns covariance matrices:
    model (H^-1), series (model-free sandwich), competition, and team ('dyadic': two series may be correlated whenever
    they share a team; Aronow, Samii and Assenova 2015: sum over teams of outer products of team score sums, minus the
    team-pair terms that are counted twice)."""
    Hi = np.linalg.pinv(H); out = {"model": Hi}
    B, _ = _meat(G, np.arange(len(G))); out["series"] = Hi @ B @ Hi
    B, nc = _meat(G, D["comp"][idx]); out["competition"] = Hi @ B @ Hi
    Bt, nt = _meat(np.concatenate([G, G]), np.r_[D["tA"][idx], D["tB"][idx]]); Bp, npair = _meat(G, D["pair"][idx])
    out["team"] = Hi @ (Bt - Bp) @ Hi
    out["_n"] = dict(n_series=int(len(G)), n_competitions=int(nc), n_teams=int(nt), n_team_pairs=int(npair))
    return out


def team_ci(da, db, cnt, D, idx):  # Time: O(n)
    """Difference in mean loss per game between two forecasts (per-series loss sums da, db; cnt games per series) on the
    series idx of D, with the same team-clustered ('dyadic') standard error as the estimates and a normal 95 % interval."""
    da, db, c = da[idx], db[idx], cnt[idx].astype(float); n = c.sum(); est = (da.sum() - db.sum()) / n
    e = ((da - db - est * c) / n)[:, None]                                # linearised ratio estimator: one score per series
    Bt, _ = _meat(np.concatenate([e, e]), np.r_[D["tA"][idx], D["tB"][idx]]); Bp, _ = _meat(e, D["pair"][idx])
    v = Bt[0, 0] - Bp[0, 0]
    if v <= 0: raise ValueError("team-clustered variance of the loss difference is not positive")  # fail loudly
    se = float(np.sqrt(v)); return dict(est=float(est), se=se, ci95=[float(est - 1.959964 * se), float(est + 1.959964 * se)])


def se_dict(V, j):
    """the four standard errors of parameter j from sandwich()"""
    v = {k: float(V[k][j, j]) for k in ("model", "series", "competition", "team")}
    if min(v.values()) <= 0: raise ValueError(f"non-positive variance for parameter {j}: {v}")  # the dyadic meat is not positive by construction
    d = {k: float(np.sqrt(x)) for k, x in v.items()}; d.update(V["_n"]); return d


def cl_fit_cl(cs, D, **kw):
    """cl_fit plus cluster-robust standard errors for every tested parameter: out['est'][name]['se_cl'] = {model, series,
    competition, team}"""
    o = cl_fit(cs, scores=True, **kw); V = sandwich(o["_G"], o["_H"], o["_idx"], D)
    for j, nm in enumerate(o["names"]):
        q = o["est"][nm]; q["se_cl"] = se_dict(V, o["_p0"] + j); q["se_team"] = q["se_cl"]["team"]
        q["z_team"] = q["est"] / q["se_team"] if q["se_team"] > 0 else float("nan"); q["p_team"] = float(2 * norm.sf(abs(q["z_team"])))
        q["ci95_team"] = [q["est"] - 1.959964 * q["se_team"], q["est"] + 1.959964 * q["se_team"]]
    for k in ("_G", "_H", "_idx", "_p0"): o.pop(k)
    return o


def re_ll_i(par, Y, M, XS, n_gh=32, Z=None):
    """per-series log-likelihood of the normal random-effects dynamic logit; par = [coef..., log sigma (or gamma: log sigma_i = Z_i . gamma)]"""
    gx, gw = _gh(n_gh); k = XS.shape[0]; SG = 2 * Y - 1
    eta = np.tensordot(par[:k], XS, 1); sig = np.exp(par[k]) * np.ones(len(Y)) if Z is None else np.exp(Z @ par[k:])
    A = SG[:, :, None] * (eta[:, :, None] + sig[:, None, None] * gx[None, None, :])
    lt = -(np.logaddexp(0, -A) * M[:, :, None]).sum(1) + np.log(gw)[None, :]
    mx = lt.max(1); return mx + np.log(np.exp(lt - mx[:, None]).sum(1))


def re_fit_cl(Y, M, Xs, names, D, idx=None, n_gh=32, Zs=None, **kw):
    """re_fit (normal mixing) plus cluster-robust standard errors: out['se_cl'][name] = {model, series, competition, team}.
    idx: series index into D of the rows of Y (default: all).  Zs: optional (n, q) design of log sigma."""
    q = re_fit(Y, M, Xs, names, n_gh=n_gh, Zs=Zs, **kw); x = np.array(q["x"], float); XS = np.stack(Xs, 0); p = len(x)
    idx = np.arange(len(Y)) if idx is None else np.asarray(idx); Z = None if Zs is None else np.asarray(Zs, float)

    def scores(par, h=1e-5):
        G = np.zeros((len(Y), p))
        for j in range(p):
            e = np.zeros(p); e[j] = h; G[:, j] = (re_ll_i(par + e, Y, M, XS, n_gh, Z) - re_ll_i(par - e, Y, M, XS, n_gh, Z)) / (2 * h)
        return G
    G = scores(x); H = np.zeros((p, p))
    for j in range(p):
        e = np.zeros(p); e[j] = 1e-4; H[j] = -(scores(x + e).sum(0) - scores(x - e).sum(0)) / 2e-4
    H = 0.5 * (H + H.T); V = sandwich(G, H, idx, D)
    q["se_cl"] = {nm: se_dict(V, j) for j, nm in enumerate(names)}
    if "sigma" in q:                                                      # one common sigma: log sigma is the parameter after the coefficients
        lo, hi = (x[len(names)] + s * 1.959964 * se_dict(V, len(names))["team"] for s in (-1, 1))
        q["sigma_ci95_team"] = [float(np.exp(lo)), float(np.exp(hi))]     # interval on the log scale, so it stays positive
    q["score_sum_max"] = float(np.abs(G.sum(0)).max())
    q["_V"] = V
    return q


def wald(q, names, which, kind="team"):
    """Wald test that the coefficients `which` of a re_fit_cl / cl_fit result are jointly zero"""
    j = [names.index(w) for w in which]; b = np.array([q["coef"][w][0] for w in which]); V = q["_V"][kind][np.ix_(j, j)]
    if np.linalg.eigvalsh(V).min() <= 0: raise ValueError(f"{kind}-clustered covariance of {which} is not positive definite")  # no pseudo-inverse on a deficient matrix
    st = float(b @ np.linalg.solve(V, b)); return dict(stat=st, df=len(j), p=float(chi2.sf(st, len(j))), terms=list(which), se=kind)


def logit_fit_cl(Y, M, Xs, names, D, idx=None):
    """pooled logit with the same four kinds of standard error"""
    q = logit_fit(Y, M, Xs, names); th = np.array(q["x"]); XS = np.stack(Xs, 0)
    p = expit(np.tensordot(th, XS, 1)); r = (Y - p) * M; G = (XS * r).sum(2).T
    H = np.einsum("ant,bnt,nt->ab", XS, XS, p * (1 - p) * M)
    idx = np.arange(len(Y)) if idx is None else np.asarray(idx); V = sandwich(G, H, idx, D)
    q["se_cl"] = {nm: se_dict(V, j) for j, nm in enumerate(names)}
    return q

