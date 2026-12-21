"""Stage 5 of 12 (simulation) - simulation evidence under the EMPIRICAL side law.
   Series are simulated on the real skeleton (Elo, format, map-1 side, competition-season cell of every real series) over
   a grid of true momentum b, with sigma / Elo slope / side effects / intercept at the real random-effects estimates;
   the side of each later map is drawn from the side law estimated on the real data (first-order Markov in the loser's
   current side, by season x Bo5 x transition).  Every estimator is then run exactly as on the real data -
   test J re-estimates its plug-in side law from each simulated dataset.  The first n runs at b = 0 also fit the
   position tests of identical.py, which gives their rejection rates under the null.
   -> out/sims.csv, results.json["simulation"]
Run: python simulation.py [n_sims_per_point=500]   (2x at b = 0)    (python simulation.py summarise  re-reads out/sims.csv)
Partial results are kept in scratch/sims_partial_<signature>.csv, so an interrupted run resumes; a finished run
removes the partial files of earlier signatures.
"""
import lib as L
import os, sys, time, numpy as np, pandas as pd

NS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 500
CSV = os.path.join(L.OUTD, "sims.csv")
GRID = [-0.10, -0.075, -0.05, -0.025, 0.0, 0.025, 0.05, 0.075, 0.10, 0.20]
EST = ["naive", "C", "S", "J", "re"]


def worker(job):
    b, i, seed = job
    rng = np.random.default_rng(seed); P = PAR
    Ys, Ss, Ms = L.simulate(D, rng, P["delta"], BETA, b, P["sigma"], PT, intercept=P["alpha"])   # alpha: intercept of team A (blue in game 1)
    out = dict(b=b, i=i, seed=seed)
    out.update(L.analyse_sim(D, Ys, Ss, Ms, re_x0=np.array([P["delta"], *P["beta"].values(), P["alpha"], 0.0, np.log(max(P["sigma"], 0.3))])))
    out["raw_repeat"] = float(((Ys[:, 1:] == Ys[:, :-1]) * Ms[:, 1:]).sum() / Ms[:, 1:].sum()); out["n_inf"] = int(out["J_n"])
    if b == 0.0 and i < NS:                       # null calibration of the identical-distribution tests of identical.py
        cs = L.build(Ys, Ss, Ms, D["sg"], "J", L.SideLaw(Ys, Ss, Ms, D["sf"], D["Zc"]))
        b5 = D["fmt"] == 5
        o = L.cl_fit(cs, tests=(("rep", None), ("time", D["elo"], True), ("state", b5.astype(float))), names=["rep", "elo_x_m", "state"])["est"]   # the joint tilts of stage 3
        out["J_elotime"] = o["elo_x_m"]["est"]; out["J_elotime_z"] = o["elo_x_m"]["z"]; out["J_state"] = o["state"]["est"]; out["J_state_z"] = o["state"]["z"]
        o = L.cl_fit(cs, tests=(("rep", None), ("rep", D["absElo"] / 400.0)), names=["rep", "rep_absElo"]); out["J_repabs"] = o["est"]["rep_absElo"]["est"]; out["J_repabs_z"] = o["est"]["rep_absElo"]["z"]
        mi = np.arange(L.T)[None, :] * Ms; XB = L.design(D, Ys, Ss, Ms); NB = L.names(D); EL, Wm = XB[0], XB[-1]; kb = len(NB) - 1   # stage-3 designs; kb = position of b
        cw = np.cumsum(Ys * Ms, 1) - Ys * Ms; cl_ = np.cumsum((1 - Ys) * Ms, 1) - (1 - Ys) * Ms
        ST = (((cw == 2) & (cl_ < 2)).astype(float) - ((cl_ == 2) & (cw < 2)).astype(float)) * Ms * b5[:, None]
        q = L.re_fit(Ys, Ms, XB + [EL * mi, ST], NB + ["elo_x_m", "state"], starts=(0.9,))
        out["re_elotime"] = q["coef"]["elo_x_m"][0]; out["re_elotime_z"] = q["coef"]["elo_x_m"][0] / q["coef"]["elo_x_m"][1]
        out["re_state"] = q["coef"]["state"][0]; out["re_state_z"] = q["coef"]["state"][0] / q["coef"]["state"][1]
        out["re_mainb"] = q["coef"]["b"][0]; out["re_mainb_z"] = q["coef"]["b"][0] / q["coef"]["b"][1]
        cov = np.array(q["cov_coef"])[kb:kb + 3, kb:kb + 3]; bb = np.array([q["coef"][k][0] for k in ("b", "elo_x_m", "state")]); out["re_iid_wald"] = float(bb @ np.linalg.solve(cov, bb))
        q = L.re_fit(Ys, Ms, XB + [Wm * (D["absElo"] / 400.0)[:, None]], NB + ["b_absElo"], starts=(0.9,)); out["re_repabs"] = q["coef"]["b_absElo"][0]; out["re_repabs_z"] = q["coef"]["b_absElo"][0] / q["coef"]["b_absElo"][1]
        nvs = L.logit_fit(Ys[b5], Ms[b5], *L.live([x[b5] for x in XB + [ST]], NB + ["state"])); out["naive_state"] = nvs["coef"]["state"][0]   # Bo5 series only, as in stage 3
    return out


def summarise(df):
    R = {"n_sims_per_point": int(df.groupby("b").size().min()), "design": PAR_PUBLIC}
    def block(g, b):
        r = dict(n=int(len(g)), true_b=b, raw_repeat=float(g.raw_repeat.mean()), n_informative=float(g.n_inf.mean()))
        for e in EST:
            est = g[f"{e}_b"] if e in ("naive", "re") else g[f"{e}_lam"]; se = g[f"{e}_se"]; z = est / se
            rej = float((z.abs() > 1.959964).mean())
            r[e] = dict(mean=float(est.mean()), bias=float(est.mean() - b), sd=float(est.std()), mc_se_of_mean=float(est.std() / np.sqrt(len(g))), mean_se=float(se.mean()), rmse=float(np.sqrt(((est - b) ** 2).mean())),
                        reject=rej, reject_mc_se=float(np.sqrt(max(rej * (1 - rej), 1e-12) / len(g))), reject_pos=float((z > 1.959964).mean()), reject_neg=float((z < -1.959964).mean()),
                        coverage95=float(((est - 1.959964 * se <= b) & (b <= est + 1.959964 * se)).mean()))
        r["re_sigma_mean"] = float(g.re_sigma.mean())
        return r
    R["grid"] = {f"{b:+.3f}": block(g, float(b)) for b, g in df.groupby("b")}
    g0 = df[(df.b == 0) & df.J_elotime.notna()]
    R["null_calibration_stage3"] = {k: dict(mean=float(g0[k].mean()), sd=float(g0[k].std()), reject=float((g0[k + "_z"].abs() > 1.959964).mean()), n=int(len(g0)))
                                    for k in ("J_elotime", "J_repabs", "J_state", "re_elotime", "re_state", "re_mainb", "re_repabs")}
    from scipy.stats import chi2 as _c
    R["null_calibration_stage3"]["re_iid_wald"] = dict(reject=float((g0.re_iid_wald > _c.ppf(0.95, 3)).mean()), mean=float(g0.re_iid_wald.mean()), n=int(len(g0)))
    R["null_calibration_stage3"]["naive_state"] = dict(mean=float(g0.naive_state.mean()), sd=float(g0.naive_state.std()), n=int(len(g0)))
    return R


if __name__ == "__main__":
    D = L.load(); reb = L.results()["independence"]["re"]["base"]
    law1 = L.SideLaw(D["Y"], D["S"], D["M"], D["sf"], D["Zc"]); PT = law1.probs()
    PAR = dict(delta=reb["coef"]["elo"][0], beta={a: float(np.ravel(reb["coef"][a])[0]) for a in L.sides(D)}, alpha=reb["coef"]["const"][0], sigma=reb["sigma"])   # beta: blue-side advantage per side group
    BETA = L.side_of(PAR["beta"], D)                                                # per series
    PAR_PUBLIC = dict(PAR, grid=GRID, side_law_eta=law1.eta.tolist())
    if len(sys.argv) > 1 and sys.argv[1] == "summarise":
        df = pd.read_csv(CSV, float_precision="round_trip")
    else:
        jobs = [(b, i, 7_000_000 + 10_000 * j + i) for j, b in enumerate(GRID) for i in range(2 * NS if b == 0.0 else NS)]
        os.makedirs(L.SCRATCH, exist_ok=True)
        import hashlib, json, inspect                                           # the signature covers the panel, every design parameter, the grid, the run size and the simulation code
        code = inspect.getsource(worker) + inspect.getsource(L)                   # any change to the library starts a fresh run
        sig = hashlib.md5(json.dumps([D["N"], float(D["Y"].sum()), {k: np.round(list(v.values()) if isinstance(v, dict) else v, 6).tolist() for k, v in PAR.items()}, np.round(law1.eta, 6).tolist(), GRID, NS, code], sort_keys=True).encode()).hexdigest()[:10]
        part = os.path.join(L.SCRATCH, f"sims_partial_{sig}.csv")
        done = pd.read_csv(part) if os.path.exists(part) else pd.DataFrame()
        if len(done):
            have = set(done.seed); jobs = [j for j in jobs if j[2] not in have]
        print(f"{len(jobs)} simulations to run on {L.NPROC} processes ({len(done)} already done)", flush=True)
        rows = done.to_dict("records"); t0 = time.time()
        rng = np.random.default_rng(1); order = rng.permutation(len(jobs)); jobs = [jobs[k] for k in order]
        with L.pool() as pool:
            for k, r in enumerate(pool.imap_unordered(worker, jobs, chunksize=2)):
                rows.append(r)
                if (k + 1) % 100 == 0 or k + 1 == len(jobs):
                    pd.DataFrame(rows).to_csv(part + ".tmp", index=False); os.replace(part + ".tmp", part)
                    print(f"  {k + 1}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
        df = pd.DataFrame(rows).sort_values(["b", "i"]); df.to_csv(CSV, index=False)
        for f in os.listdir(L.SCRATCH):                                         # partial runs of other signatures can never be resumed
            if f.startswith("sims_partial_") and f != os.path.basename(part): os.remove(os.path.join(L.SCRATCH, f))
    R = summarise(df)
    L.merge_results("simulation", R)
    for k, v in R["grid"].items():
        print(f"b={k}: " + " | ".join(f"{e} {v[e]['mean']:+.4f} sd {v[e]['sd']:.4f} rej {v[e]['reject']:.3f}" for e in EST) + f" | n={v['n']}")
