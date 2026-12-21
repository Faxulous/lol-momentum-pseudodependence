"""Stage 10 of 12 (stacking) - the pre-game model of Hitar-Garcia, Moran-Fernandez and Bolon-Canedo (2023) rebuilt on this sample, and
series updating applied to a model's own predictions.
   model      their stacking meta-model: a naive Bayes classifier and a one-hidden-layer network, whose out-of-fold
              probabilities are the inputs of gradient boosting, on their 28 win ratios (ratios.py).
              Their software was R with caret; the three parts are rebuilt here as their sources define them:
                features    laid out blue/red, Z-scored, the outcome a blue win
                naive Bayes klaR::NaiveBayes(usekernel=TRUE, adjust): R's density() of each feature in each class
                network     caret mlpKerasDropout: 256 tanh units, dropout, softmax, RMSprop (rho 0.9) with learning-rate
                            decay, batch 2275
                meta-model  XGBoost, trees of depth 2, gamma 0, min_child_weight 1
              SPEC = "retuned" (the one our paper reports): their model with the values of GRID chosen again by their
                procedure (Section V-C: grid search, tenfold cross-validation with five repetitions), on the seasons before
                TUNE, with log-loss for accuracy and every series kept in one fold.  Their own values (Appendix) were chosen
                for accuracy on 6,826 games of 2014-18; the candidate values of their grid are not printed, so GRID is ours.
              SPEC = "paper": their values as printed: adjust 8; dropout 0.4, lr 3e-4, decay 0.2; 14,000 trees, eta 1e-6,
                colsample_bytree 1e-9, subsample 0.15.  Not stated there, so set here: 10 epochs (the Keras default of
                fit()), the meta-model's inputs as out-of-fold probabilities over ten folds (their cross-validation is
                tenfold), the exact tree method and a base score of 0.5 (the XGBoost defaults of the time).  With eta 1e-6
                the probabilities stay within 0.5 +/- 0.01, and the network is barely trained, so the fitted model
                depends on its starting weights.
   protocol   their evaluation and two alternatives, same model, accuracy and log-loss on held-out games:
                random games   a random 10% of the sample's games; ratios counted over every other game (theirs);
                               both random protocols are repeated over PSEEDS splits and averaged
                random series  the games of a random 10% of series; ratios counted over every other game
                forecast       seasons 2025-26; ratios counted over the games before each series (ours)
   updating   for the rebuilt model and for the boosted model of boosting.py (rating + win ratios): the model's log-odds
              take the place of the rating in the logit and in the random-effects model of the paper,
                  logit P = c + s * logit(p_model) [+ b * previous result] [+ u],
              fitted on the TUNE season from the predictions of the model fitted on earlier seasons, and applied to the
              test seasons (model fitted on 2019-24).  'static' is the logit without u, 'updated' the one with it,
              'static+prev' the logit with the previous result (momentum left in the recalibrated model, no u).
   live       both models again with the win ratios recounted before every game (ratios.features(live=True)), so that
              the earlier games of the series enter the model's own inputs: the model's own way of using them.
   drop       the models fitted on the ratios frozen at the series start, predicting from the recounted ratios:
              recounting without refitting, the counterpart of updating, which also leaves the fitted model alone.
-> results.json["stacking"]      Run: python stacking.py [--smoke]   (after boosting.py; --smoke: a 10% training subset, nothing written)
"""
import argparse, itertools
import numpy as np, pandas as pd
import lightgbm as lgb, xgboost as xgb
from joblib import Parallel, delayed
from rich.console import Console
from rich.table import Table
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lib as L, ratios as RT
from boosting import GBM, STOP, VAL, BASE, ll

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SEED = 8
TUNE = 2024                                # the updating parameters are fitted on this season, the model on the seasons before it
SPEC = "retuned"                           # "retuned": their model, values of GRID chosen on our data; "paper": their printed values
SPECS = dict(                              # folds: series-grouped folds for the out-of-fold probabilities of the base learners
    retuned=dict(folds=10, nb={}, net=dict(size=256, batch=2275, rho=0.9), meta=dict(max_depth=2, gamma=0, min_child_weight=1, base_score=0.5, tree_method="exact")),   # filled in by tune()
    paper=dict(folds=10, nb=dict(adjust=8), net=dict(size=256, dropout=0.4, batch=2275, lr=3e-4, rho=0.9, decay=0.2, epochs=10),
               meta=dict(n_estimators=14000, max_depth=2, learning_rate=1e-6, gamma=0, colsample_bytree=1e-9, min_child_weight=1, subsample=0.15, base_score=0.5, tree_method="exact")))
GRID = dict(nb=dict(adjust=[1, 2, 4, 8, 16]),                                # every grid holds their printed value where one exists
            net=dict(lr=[3e-4, 1e-3, 3e-3], decay=[0, 0.2], dropout=[0.2, 0.4], epochs=[10, 30, 100]),
            meta=dict(n_estimators=[100, 300, 1000], learning_rate=[0.01, 0.03, 0.1], colsample_bytree=[0.5, 1], subsample=[0.15, 0.5, 1]))   # colsample 0.5 of two inputs: one per tree, as theirs
JOBS = 12                                  # processes for the base learners of one stack and for the tuning grid
REPS = 5                                   # repetitions of the tenfold cross-validation that scores a setting (their procedure)
HOLD = 0.10                                # share of games (or series) held out in the two random protocols
PSEEDS = [1, 2, 3, 4, 5]                   # the two random protocols are repeated over these splits
HG = RT.COLS                               # inputs of the rebuilt model (the blue/red layout carries the side itself)
SWAP = {c: "ba"[c[0] == "b"] + c[1:] for c in RT.COLS if c[1] == "_"}   # a team's feature -> the other team's


def soft(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)   # row-wise softmax


class KNB(ClassifierMixin, BaseEstimator):  # Time: O(512 * n * d) to fit, O(n * d) to predict
    """klaR::NaiveBayes(usekernel=TRUE): per class and feature a Gaussian kernel density on R's density() grid (512 points,
    3 bandwidths beyond the data, bandwidth = adjust * bw.nrd0), read off at the nearest grid point as predict.NaiveBayes does."""
    def __init__(self, adjust=1.0): self.adjust = adjust

    def fit(self, X, y):
        self.classes_ = np.unique(y); self.prior_ = np.log([np.mean(y == c) for c in self.classes_]); self.grid_, self.dens_ = [], []
        for c in self.classes_:
            Z = X[y == c]; sd = Z.std(0, ddof=1); q = np.percentile(Z, [25, 75], axis=0); lo = np.minimum(sd, (q[1] - q[0]) / 1.34)
            if not (sd > 0).all(): raise ValueError("a feature is constant within a class")    # bw.nrd0 would fall back to |x[1]|: fail instead
            bw = self.adjust * 0.9 * np.where(lo > 0, lo, sd) * len(Z) ** -0.2             # bw.nrd0 times adjust
            g = np.linspace(Z.min(0) - 3 * bw, Z.max(0) + 3 * bw, 512)                     # (512, d): density()'s grid, cut = 3
            self.grid_.append(g); self.dens_.append(np.column_stack([np.exp(-0.5 * ((g[:, j, None] - Z[None, :, j]) / bw[j]) ** 2).mean(1) / (bw[j] * np.sqrt(2 * np.pi)) for j in range(X.shape[1])]))
        return self

    def predict_proba(self, X):
        L = []
        for pr, g, d in zip(self.prior_, self.grid_, self.dens_):
            i = np.clip(np.rint((X - g[0]) / (g[1] - g[0])), 0, 511).astype(int); v = np.take_along_axis(d, i, 0)   # nearest grid point, the end points beyond the grid
            L.append(pr + np.log(np.where(v == 0, 1e-3, v)).sum(1))                        # predict.NaiveBayes: a zero density counts as 0.001
        return soft(np.column_stack(L))


class Net(ClassifierMixin, BaseEstimator):  # Time: O(epochs * n * d * size)
    """caret's mlpKerasDropout: dense(size, activation) -> dropout -> dense(2, softmax), cross-entropy, Keras RMSprop with
    time decay of the learning rate, Glorot-uniform weights, batches reshuffled every epoch."""
    def __init__(self, size=256, dropout=0.4, batch=2275, lr=3e-4, rho=0.9, decay=0.2, epochs=10, seed=SEED):
        self.size, self.dropout, self.batch, self.lr, self.rho, self.decay, self.epochs, self.seed = size, dropout, batch, lr, rho, decay, epochs, seed

    def fit(self, X, y):
        r = np.random.default_rng(self.seed); n, d = X.shape; self.classes_ = np.unique(y); T = (y[:, None] == self.classes_).astype(float)
        glorot = lambda a, b: r.uniform(-1, 1, (a, b)) * np.sqrt(6 / (a + b))
        self.w_ = w = [glorot(d, self.size), np.zeros(self.size), glorot(self.size, 2), np.zeros(2)]; ms = [np.zeros_like(v) for v in w]; it = 0
        for _ in range(self.epochs):
            o = r.permutation(n)
            for k in range(0, n, self.batch):
                x, t = X[o[k:k + self.batch]], T[o[k:k + self.batch]]; h = np.tanh(x @ w[0] + w[1])
                keep = (r.random(h.shape) >= self.dropout) / (1 - self.dropout); z = (h * keep) @ w[2] + w[3]   # inverted dropout, as Keras
                dz = (soft(z) - t) / len(x); dh = dz @ w[2].T * keep * (1 - h ** 2)        # gradients of the mean cross-entropy
                lr = self.lr / (1 + self.decay * it); it += 1                              # Keras: lr / (1 + decay * iterations)
                for v, m, g in zip(w, ms, [x.T @ dh, dh.sum(0), (h * keep).T @ dz, dz.sum(0)]):
                    m *= self.rho; m += (1 - self.rho) * g ** 2; v -= lr * g / (np.sqrt(m) + 1e-7)   # RMSprop, in place
        return self

    def predict_proba(self, X):
        return soft(np.tanh(X @ self.w_[0] + self.w_[1]) @ self.w_[2] + self.w_[3])


def learners(seed, sp):  # the two base learners on Z-scored inputs; the settings are passed in, so that worker processes see the tuned ones
    return [make_pipeline(StandardScaler(), KNB(**sp["nb"])), make_pipeline(StandardScaler(), Net(seed=seed, **sp["net"]))]


def bases(Xtr, ytr, gtr, Xte, seed=SEED):  # Time: O(folds * fit)
    """Probabilities of naive Bayes and the network: out of fold on the training rows, and on Xte from fits on every training row."""
    sp = SPECS[SPEC]
    one = lambda s, a, b: np.column_stack([m.fit(Xtr[a], ytr[a]).predict_proba(b)[:, 1] for m in learners(s, sp)])   # both base learners fitted on rows a
    folds = list(GroupKFold(sp["folds"]).split(Xtr, ytr, gtr)); every = np.arange(len(ytr))                     # a series never straddles two folds
    res = Parallel(n_jobs=JOBS)([delayed(one)(seed + i, a, Xtr[b]) for i, (a, b) in enumerate(folds)] + [delayed(one)(seed, every, Xte)])
    oof = np.zeros((len(ytr), 2))
    for (a, b), z in zip(folds, res): oof[b] = z
    return oof, res[-1]


def stack(Xtr, ytr, gtr, Xte, seed=SEED):  # Time: O(folds * fit)
    """Their meta-model: out-of-fold probabilities of naive Bayes and a network -> gradient boosting.  Returns P(y=1) on Xte."""
    oof, Zte = bases(Xtr, ytr, gtr, Xte, seed)
    return xgb.XGBClassifier(random_state=seed, n_jobs=1, **SPECS[SPEC]["meta"]).fit(oof, ytr).predict_proba(Zte)[:, 1]   # a fixed number of trees: no early stopping


def tune(X, y, g, n=None):  # Time: O(grid * 10 * REPS * fit)
    """SPEC "retuned": their procedure (grid search, each setting scored by tenfold cross-validation with five repetitions),
    with log-loss for accuracy and every series kept in one fold.  The meta-model is tuned last, on the out-of-fold probabilities
    of the base learners already chosen.  Fills SPECS["retuned"] and returns the choices.  n: the first n settings of each grid only."""
    sp, out = SPECS["retuned"], {}; u, gi = np.unique(g, return_inverse=True); net0, meta0 = dict(sp["net"]), dict(sp["meta"])   # their fixed values, by value to the workers
    F = [np.random.default_rng([SEED, r]).permutation(len(u))[gi] % 10 for r in range(REPS)]   # the fold of every row in each repetition, drawn by series
    def pick(k, make, Z):
        C = [dict(zip(GRID[k], v)) for v in itertools.product(*GRID[k].values())][:n]
        one = lambda c, f, j: ll(y[f == j], make(c).fit(Z[f != j], y[f != j]).predict_proba(Z[f == j])[:, 1]).mean()   # one setting on one held-out fold
        sc = np.reshape(Parallel(n_jobs=JOBS)(delayed(one)(c, f, j) for c in C for f in F for j in range(10)), (len(C), -1)).mean(1); i = int(np.argmin(sc))
        sp[k] = sp[k] | C[i]; out[k] = dict(chosen=C[i], logloss=float(sc[i]), tried=len(C), worst=float(sc.max())); Console().print(f"  tuned {k}: {C[i]}, log-loss {sc[i]:.4f} (worst of {len(C)}: {sc.max():.4f})")   # progress: each grid takes minutes
    pick("nb", lambda c: make_pipeline(StandardScaler(), KNB(**c)), X); pick("net", lambda c: make_pipeline(StandardScaler(), Net(**(net0 | c))), X)
    pick("meta", lambda c: xgb.XGBClassifier(random_state=SEED, n_jobs=1, **(meta0 | c)), bases(X, y, g, X[:1])[0])   # X[:1]: bases() also predicts a test set, not needed here
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    np.random.seed(SEED); rng = np.random.default_rng(SEED); con = Console()
    D = L.load(); Y, S, M, N = D["Y"], D["S"], D["M"], D["N"]; season = D["season"]; W = L.lagw(Y, M)
    R = L.results(); ref = R["forecast"]["test 2025-26, maps 2+"]; pl = M == 1; gi = np.argwhere(pl); sid = np.repeat(np.arange(N)[:, None], L.T, 1)
    tr, te, sub = season <= 2024, season >= 2025, np.random.default_rng([SEED, 1]).random(N) < (0.1 if a.smoke else 1.0)
    mk = np.zeros_like(M, bool); mk[:, 1:] = M[:, 1:] == 1; mk &= te[:, None]
    if (int(te.sum()), int(mk.sum())) != (ref["n_series"], ref["n_maps"]): raise ValueError("test games differ from forecast.py: rerun it")

    def arrays(H):                                                             # feature table keyed by game_id -> name -> (N, T)
        H = pd.DataFrame({"game_id": D["gid"][pl]}).merge(H, on="game_id", how="left", validate="1:1")
        if H[RT.COLS].isna().any().any(): raise ValueError("sample games without win-ratio inputs")
        F = dict(side=S, elo=np.repeat(D["elo"][:, None], L.T, 1), game=np.tile(np.arange(1, L.T + 1.0), (N, 1)), bo5=np.repeat(D["bo5"][:, None].astype(float), L.T, 1), prev=W)
        for c in RT.COLS: F[c] = np.zeros(M.shape); F[c][gi[:, 0], gi[:, 1]] = H[c].to_numpy()
        return F
    F = arrays(pd.read_parquet(RT.OUT)); X = lambda F, fs, m: np.column_stack([F[c][m] for c in fs]); G_ = lambda sel: pl & sel[:, None]
    def full(v): p = np.full(M.shape, 0.5); p[pl] = v; return p             # predictions of every played game as (N, T)

    # ── the two models, each as fit(feature names, training series) -> probabilities of every played game
    def XB(F, fs, m):                                                          # the paper's layout: the blue team's features where ours has team A's
        b = F["side"][m] > 0; v = lambda c: F[c][m]
        return np.column_stack([v(c) * np.where(b, 1, -1) if c == "prev" else np.where(b, v(c), 25 - v(c)) if c[:3] == "vs_" else np.where(b, v(c), v(SWAP[c])) for c in fs])   # vs_: 25 pairs, each ratio r becomes 1 - r seen from the other team
    def run(F, fs, m, mt, grp, seed=SEED, Fp=None):                            # P(team A wins) on the games mt, model fitted on the games m; Fp: other inputs to predict from
        p = stack(XB(F, fs, m), np.where(F["side"][m] > 0, Y[m], 1 - Y[m]), grp, XB(Fp or F, fs, mt), seed); return np.where(F["side"][mt] > 0, p, 1 - p)   # outcome: a blue win
    def hg(fs, fit, F, Fp=None): m = G_(fit & sub); return full(run(F, fs, m, pl, sid[m], Fp=Fp))
    tuned = {}
    if SPEC == "retuned":                                                      # on the seasons before TUNE (the TUNE season then stays out of sample for the recalibration), ratios frozen at the series start
        m = G_((season < TUNE) & sub); tuned = tune(XB(F, HG, m), np.where(F["side"][m] > 0, Y[m], 1 - Y[m]), sid[m], n=2 if a.smoke else None); con.print("  tuned:", tuned)
    def gbm(fs, fit, F, Fp=None, hp=R["boosting_ratios"]["tuned"]["rating"]):                        # the boosted model of boosting.py with its tuned hyperparameters
        hold = np.random.default_rng(SEED).random(N) < VAL; m, h = G_(fit & ~hold & sub), G_(fit & hold)
        g = lgb.LGBMClassifier(random_state=SEED, **GBM, **hp).fit(X(F, fs, m), Y[m], eval_X=X(F, fs, h), eval_y=Y[h], callbacks=[lgb.early_stopping(STOP, verbose=False)])
        return full(g.predict_proba(X(Fp or F, fs, pl))[:, 1])
    G = RT.source(set(pd.read_parquet(L.PANEL, columns=["game_id"]).game_id)); PN = pd.read_parquet(L.PANEL, columns=["game_id", "series", "a_blue"])
    FL = arrays(RT.features(G, PN, live=True))                                 # the same ratios recounted before every game, in training and in testing
    MODELS = {"hg": (hg, HG, F, F), "gbm": (gbm, BASE + RT.COLS, F, F), "hg_live": (hg, HG, FL, FL), "gbm_live": (gbm, BASE + RT.COLS, FL, FL),
              "hg_drop": (hg, HG, F, FL), "gbm_drop": (gbm, BASE + RT.COLS, F, FL)}   # (fit, inputs, ratios fitted on, ratios predicted from)

    def diff(pa, pb, m=mk):                                                    # mean log-loss of pa minus pb on the games m, team-clustered interval
        if np.array_equal(pa[m], pb[m]): return dict(est=0.0, se=0.0, ci95=[0.0, 0.0], identical=True)   # the added input was never used: no difference to put an interval on
        return L.team_ci((ll(Y, pa) * m).sum(1), (ll(Y, pb) * m).sum(1), m.sum(1).astype(float), D, np.nonzero(m.any(1))[0])

    out = dict(test=dict(n_series=int(te.sum()), n_games=int(mk.sum())), config=dict(spec=SPEC, **SPECS[SPEC], tune=TUNE, hold=HOLD), tuned=tuned, models={})
    tn = season == TUNE; lo = lambda p: np.log(p / (1 - p)) * M
    for k, (fit, fs, FF, FP) in MODELS.items():
        P = {"model": fit(fs, tr, FF, FP), "+prev": fit(fs + ["prev"], tr, FF, FP)}; pt = fit(fs, season < TUNE, FF, FP)   # pt: out-of-sample on the TUNE season
        Xs, nm = [lo(pt)[tn], M[tn].copy(), W[tn]], ["slope", "const", "b"]
        f0 = L.logit_fit(Y[tn], M[tn], Xs[:2], nm[:2]); f1 = L.logit_fit(Y[tn], M[tn], Xs, nm); f2 = L.re_fit(Y[tn], M[tn], Xs[:2], nm[:2], starts=(0.5, 1.0), se=False); f3 = L.re_fit(Y[tn], M[tn], Xs, nm, starts=(0.5, 1.0), se=False)
        eta = lambda f: f["coef"]["const"][0] * M + f["coef"]["slope"][0] * lo(P["model"])
        ptp = fit(fs + ["prev"], season < TUNE, FF, FP); fp = L.logit_fit(Y[tn], M[tn], [lo(ptp)[tn], M[tn].copy()], nm[:2])   # the model with the previous result as an input, recalibrated in the same way
        P["+prev static"] = L.expit(fp["coef"]["const"][0] * M + fp["coef"]["slope"][0] * lo(P["+prev"]))
        P["static"] = L.expit(eta(f0)); P["static+prev"] = L.expit(eta(f1) + f1["coef"]["b"][0] * W); P["updated"] = L.re_predict(Y, M, eta(f2), sigma=f2["sigma"][0])[0]
        P["updated+prev"] = L.re_predict(Y, M, eta(f3) + f3["coef"]["b"][0] * W, sigma=f3["sigma"][0])[0]
        pairs = [("model", "elo"), ("+prev", "model"), ("static", "model"), ("updated", "static"), ("updated", "model"), ("updated+prev", "updated"), ("updated", "elo updated"), ("static+prev", "static"), ("static", "elo"), ("+prev static", "static"), ("updated", "+prev static")]
        if "_" in k: pairs += [("model", "frozen"), ("updated", "frozen updated"), ("model", "frozen updated"), ("static", "frozen updated"), ("static", "frozen static"), ("updated", "frozen static")]   # against the same model with the ratios frozen at the series start
        out["models"][k] = dict(logloss={n: float(ll(Y, p)[mk].mean()) for n, p in P.items()}, accuracy={n: float(((p > 0.5) == (Y == 1))[mk].mean()) for n, p in P.items()},
                                fit={n: dict(slope=f["coef"]["slope"][0], const=f["coef"]["const"][0], **({"sigma": f["sigma"][0]} if "sigma" in f else {}), **({"b": f["coef"]["b"][0]} if "b" in f["coef"] else {}))
                                     for n, f in [("static", f0), ("static+prev", f1), ("updated", f2), ("updated+prev", f3)]}, prev_logit=dict(b=f1["coef"]["b"][0], se_series=f1["coef"]["b"][2]), n_tune=int(tn.sum()), _P=P, _pairs=pairs)
        con.print(f"  {k}: fitted", {n: {x: round(y, 4) for x, y in v.items()} for n, v in out["models"][k]["fit"].items()})

    # the Elo forecasts (i) and (iii) of forecast.py, from its stored parameters, as in boosting.py
    ELO, SIDE, ONE, _ = L.design(D, side="common"); f = R["forecast"]["fits"]; upd = f["(iii) i.i.d. + updating"]
    lin = lambda c: c["elo"][0] * ELO + c["side"][0] * SIDE + c["const"][0] * ONE
    EL = {"elo": L.expit(lin(f["(i) static Elo"])), "elo updated": L.re_predict(Y, M, lin(upd), sigma=upd["sigma"][0])[0]}
    for k, r in [("elo", "(i) static Elo"), ("elo updated", "(iii) i.i.d. + updating")]:
        if abs(ll(Y, EL[k])[mk].mean() - ref["logloss"][r]) > 1e-6: raise ValueError(f"{r} of forecast.py not reproduced")
    out["elo"] = {k: float(ll(Y, p)[mk].mean()) for k, p in EL.items()}
    for k, o in out["models"].items():
        b = out["models"][k.partition("_")[0]]; P = o["_P"] | EL | ({"frozen": b["_P"]["model"], "frozen updated": b["_P"]["updated"], "frozen static": b["_P"]["static"]} if "_" in k else {})
        o["diff"] = {f"{p} minus {q}": diff(P[p], P[q]) for p, q in o.pop("_pairs")}
        t = Table(f"{k}: test log-loss {o['logloss']['model']:.4f}", "change", "95% CI")
        for n, v in o["diff"].items(): t.add_row(n, f"{v['est']:.4f}", f"[{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]")
        con.print(t); con.print(f"  {k} fits on {TUNE}:", {n: {x: round(y, 3) for x, y in v.items()} for n, v in o["fit"].items()})

    for o in out["models"].values(): del o["_P"]

    # ── the evaluation protocol: the rebuilt model on held-out games under the paper's random split, a split by series, and ours
    prot = {}
    for name, by_series in [("random games", False), ("random series", True)]:
        runs = []
        for q in PSEEDS:
            r = np.random.default_rng([SEED, q]); held = (np.repeat((r.random(N) < HOLD)[:, None], L.T, 1) if by_series else r.random(M.shape) < HOLD) & pl
            Fs = arrays(RT.features(G, PN, train=set(G.game_id) - set(D["gid"][held])))   # ratios over every game not held out
            m = pl & ~held & sub[:, None]; p = run(Fs, HG, m, held, sid[m] if by_series else np.arange(m.sum()), seed=SEED + q)
            runs.append(dict(n_games=int(held.sum()), accuracy=float(((p > 0.5) == (Y[held] == 1)).mean()), logloss=float(ll(Y[held], p).mean())))
            con.print(f"  {name}, split {q}: accuracy {runs[-1]['accuracy']:.4f}")
        prot[name] = dict(runs=runs, **{k: float(np.mean([x[k] for x in runs])) for k in ("n_games", "accuracy", "logloss")}, accuracy_sd=float(np.std([x["accuracy"] for x in runs], ddof=1)))
    d = [a_["accuracy"] - b_["accuracy"] for a_, b_ in zip(prot["random games"]["runs"], prot["random series"]["runs"])]
    prot["games minus series"] = dict(accuracy=float(np.mean(d)), accuracy_min=float(np.min(d)), accuracy_max=float(np.max(d)))
    p = hg(HG, tr, F); ta = pl & te[:, None]
    prot["forecast"] = dict(n_games=int(ta.sum()), accuracy=float(((p > 0.5) == (Y == 1))[ta].mean()), logloss=float(ll(Y, p)[ta].mean()))
    out["protocol"] = prot
    t = Table("rebuilt model: evaluation protocol", "held-out games", "accuracy", "log-loss")
    for n in ("random games", "random series", "forecast"): v = prot[n]; t.add_row(n, f"{v['n_games']:,.0f}", f"{v['accuracy']:.4f}", f"{v['logloss']:.4f}")
    con.print("  random games minus random series, accuracy:", {k: round(x, 4) for k, x in prot["games minus series"].items()})
    con.print(t)
    if not a.smoke: L.merge_results("stacking", out)


if __name__ == "__main__":
    main()
