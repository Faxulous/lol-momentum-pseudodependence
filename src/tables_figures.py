"""Stage 11 of 12 (tables_figures) - tables (out/tables/*.tex, booktabs tabular snippets) and figures (fig/*.pdf, vector, single column 7.7 cm; the workflow diagram is full width, 15.8 cm,
colour-blind-safe Okabe-Ito colours with distinct markers, no in-figure titles), all from out/results.json.
Run: python tables_figures.py
"""
import lib as L
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# main change to the game at the start of each season (Riot patch notes 9.23, 10.23, 11.23, 12.22, 25.S1.1 and the dev post
# on the 2024 map; refs.bib riot2019notes ... riot2025notes, riot2024map) and, for 2026, the draft rule of professional play (riot2026)
CHANGE = {2019: "", 2020: "Elemental Rifts", 2021: "Mythic items", 2022: "Chemtech, Hextech dragons", 2023: "Jungle companions",
          2024: "Lane terrain, Voidgrubs", 2025: "Atakhan, Feats of Strength", 2026: "Draft order split from side"}

R = L.results(); B = R["build"]; SM = R["sample"]; I = R["independence"]; ID = R["identical"]; PR = R["forecast"]; FS = R["formula"]["scores"]["test"]
T = lambda name: os.path.join(L.TABD, name)
os.makedirs(L.TABD, exist_ok=True); os.makedirs(L.FIGD, exist_ok=True)


def f(x, d=3):  # minus sign only: positives carry no "+", and a rounded zero no sign
    if x is None or not np.isfinite(x): return "--"
    s = f"{abs(x):.{d}f}"
    return ("$-$" if x < 0 and float(s) != 0 else "") + s
def n(x): return f"{int(round(x)):,}".replace(",", "{,}")
def pc(x, d=1): return f"{100 * x:.{d}f}"
def ci(lo, hi, d=3): return f"[{f(lo, d)}, {f(hi, d)}]"
def eci(e, s, d=3): return [f(e, d), ci(e - 1.959964 * s, e + 1.959964 * s, d)]  # estimate and its 95 % confidence interval
def group_header(path, line):
    """insert a line of column-group headers (with cmidrules) after \\toprule of a written table"""
    t = open(path).read().replace("\\toprule\n", "\\toprule\n" + line + "\n", 1); open(path, "w").write(t)


# ───────────────────────── Table: sample
def srow(lab, v):  # tier split, format split, then totals: both splits sum to "Series"
    a = v["all"]; return [lab, n(v["major"]["series"]), n(v["other"]["series"]), n(a["bo3"]), n(a["bo5"]), n(a["series"]), n(a["maps"]), n(a["informative"])]
rows = [srow(s, v) for s, v in SM["by_season"].items()] + ["-", srow("All", SM["by_tier"])]
L.tex_table(T("tab_sample.tex"), ["Season", "Major", "Minor", "Bo3", "Bo5", "Series", "Games", "Not sweeps"], rows)
group_header(T("tab_sample.tex"), " & \\multicolumn{2}{c}{Tier} & \\multicolumn{2}{c}{Format} & \\multicolumn{3}{c}{Total} \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}")

# ───────────────────────── Table: main model (i.i.d. test)
M = ID["main_model"]; c = M["coef"]
def r2(lab, sym, k): return [f"${sym}$", lab, *eci(c[k]["est"], c[k]["se_team"]), f(M["impact_pp"][k], 1)]  # team-clustered interval, as in tab_main; impact = marginal effect on the win probability, percentage points
rows = [r2("Rating difference", "\\delta", "elo"), r2("Team on blue in game 1", "\\alpha", "const"),            # the side effects, one per season, are in tab_side
        r2("Momentum", "b", "b"), r2("Series progress", "\\gamma", "elo_x_m"), r2("Series point", "\\kappa", "state"),
        ["$\\sigma$", "Rating error s.d.", f(M["sigma"]), ci(*M["sigma_ci95_team"]), ""]]                # one list of parameters, the variance parameter last (Otting et al.; Michels et al. 2023)
L.tex_table(T("tab_iid.tex"), ["Parameter", "Description", "Estimate", "95\\% CI", "Impact"], rows, align="llrcr")

# ───────────────────────── Table: out-of-sample comparisons: the baseline's log-loss, the change from it with its team-clustered 95 % interval (negative: the first-named model is better)
dd = PR["test 2025-26, maps 2+"]["differences"]; ll = PR["test 2025-26, maps 2+"]["logloss"]
def chg(lab, base, v, k="diff"): return [lab, f(base, 4), f(v[k], 4), ci(*v["ci95"], 4)]
def frm(lab, e): return chg(lab, FS[e]["logloss"]["plug-in"], FS[e]["diff"]["beta - plug-in"], "est")
rows = [["\\multicolumn{4}{l}{\\emph{Next game, from game 2}}"],
        chg("Momentum added to rating", ll["(i) static Elo"], dd["(ii) naive momentum minus (i) static Elo"]),
        chg("Updating added to rating", ll["(i) static Elo"], dd["(iii) i.i.d. + updating minus (i) static Elo"]),
        chg("Momentum added to both", ll["(iii) i.i.d. + updating"], dd["(iv) updating + momentum minus (iii) i.i.d. + updating"]), "-",
        ["\\multicolumn{4}{l}{\\emph{Closed form replacing the fixed-probability formula}}"],
        frm("Next game, from game 2", "E2 maps 2+"), frm("Series winner, after game 1", "E3 series from in-series states"), frm("Series winner, at 0--0", "E1 series from 0-0")]
L.tex_table(T("tab_pred.tex"), ["", "Baseline", "Change", "95\\% CI"], rows, align="@{}lrrc@{}")

# ───────────────────────── Table: the rebuilt model of Hitar-Garcia et al. (stacking.py): mean log-loss of each version, all recalibrated on the
# TUNE season in the same way; the model's own log-loss on the first row (its comparison with the rating-only logit is in the text), the next three rows compared with the model and the last row with updating alone; team-clustered 95 % interval
HGR = R["stacking"]
def lev(lab, level, v): return [lab, f(level, 4), f(v["est"], 4), ci(*v["ci95"], 4)]
def mlp(name, k, gap=""):  # lv: the same model with the win ratios recounted before every game
    o, lv = HGR["models"][k], HGR["models"][k + "_live"]; lo, d, q = o["logloss"], o["diff"], "\\quad "
    return [[f"{gap}{name}", f(lo["static"], 4), "", ""],
            lev(q + "with momentum feature", lo["+prev static"], d["+prev static minus static"]), lev(q + "with win ratios recounted", lv["logloss"]["static"], lv["diff"]["static minus frozen static"]),
            lev(q + "with updating", lo["updated"], d["updated minus static"]), lev(q + "with updating and momentum", lo["updated+prev"], d["updated+prev minus updated"])]
L.tex_table(T("tab_ml.tex"), ["Model", "Log-loss", "Change", "95\\% CI"], mlp("\\citet{hitar2023}", "hg"), align="@{}lrrc@{}")   # the boosted trees of stacking.py stay in results.json and out of the table (owner, 2 Dec 2026)

# ───────────────────────── Table: simulation, by true momentum: bias of each estimator and share of datasets rejecting b = 0 at the 5 % level
rows = [[f(g["true_b"]), *(f(g[e]["bias"]) for e in ("naive", "J", "re")), *(pc(g[e]["reject"]) for e in ("J", "re"))] for g in sorted(R["simulation"]["grid"].values(), key=lambda g: g["true_b"])]
L.tex_table(T("tab_sim.tex"), ["True $b$", "logit", "test", "effects", "test", "effects"], rows, align="rrrrrr")   # method names on two header lines: the table has to fit one column
group_header(T("tab_sim.tex"), " & \\multicolumn{3}{c}{Bias} & \\multicolumn{2}{c}{Rejection \\%} \\\\ \\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n & Pooled & Ordering & Random & Ordering & Random \\\\")

# ═════════════════════════ figures
BLUE, VERM, INK = "#0072B2", "#D55E00", "#222222"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 6.8, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "lines.linewidth": 1.1, "lines.markersize": 3.6, "grid.linewidth": 0.3, "grid.color": "#cccccc", "legend.frameon": False, "savefig.pad_inches": 0.01})
W1 = 7.7 / 2.54
def save(fig, name):  # PDF for the paper, PNG beside it as a preview for the editor
    fig.savefig(os.path.join(L.FIGD, name)); fig.savefig(os.path.join(L.FIGD, name[:-3] + "png"), dpi=300); plt.close(fig); print("wrote", os.path.join(L.FIGD, name))

# Figure: true win probability at equal rating under independence, all teams and the winner of the previous game (model without momentum)
WS = I["winner_strength"]; P = 100 * np.array(WS["p"]); da, dw = np.array(WS["all"]) / 100, np.array(WS["winner"]) / 100; top = dw[(P > 10) & (P < 90)].max()
fig, ax = plt.subplots(figsize=(W1, 1.5), layout="constrained")
ax.fill_between(P, da, color="#dddddd", lw=0); ax.plot(P, da, "--", color=INK, label="all teams"); ax.plot(P, dw, color=VERM, label="winner of the previous game")
for m, col, ha, dx in ((50, INK, "right", -1), (100 * WS["mean_winner"], VERM, "left", 1)):
    ax.plot([m, m], [0, 1.06 * top], ":", color=col, lw=0.8); ax.annotate(f"{m:.0f}%", (m + dx, 1.09 * top), ha=ha, fontsize=6.8, color=col)
ax.set_xlim(10, 90); ax.set_ylim(0, 1.75 * top); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("Win probability against an opponent of equal rating (%)")
ax.legend(loc="upper left", borderaxespad=0.1, labelspacing=0.25, handlelength=1.6)
save(fig, "fig_winner.pdf")

PCT = (lambda x: 100 * L.expit(x), lambda q: np.log(np.clip(q, 1e-9, 100 - 1e-9) / (100 - np.clip(q, 1e-9, 100 - 1e-9))))   # top axis of the two estimate figures: the log-odds scale in win-probability units; clipped because matplotlib probes the inverse outside (0, 100)

# Figure: blue-side advantage by season (random effects, team-clustered 95 % interval), one row per season labelled with its main change to the game; top axis: blue's win probability between equal teams
if L.SIDE_BY != "season": raise ValueError(f"the side figure needs one side advantage per season, not SIDE_BY = {L.SIDE_BY}")
G = I["side_effect_by_group"]; ys = np.arange(len(G))[::-1]
fig, ax = plt.subplots(figsize=(W1, 1.9), layout="constrained")
ax.axvline(0, color=INK, lw=0.5); ax.errorbar([v["RE"]["est"] for v in G.values()], ys, xerr=[1.959964 * v["RE"]["se_team"] for v in G.values()], fmt="o", color=BLUE, mec=INK, mew=0.4, elinewidth=0.9)
ax.set_yticks(ys, [f"{CHANGE[int(k)]}   {k}".strip() for k in G]); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlim(-0.01, 0.28); ax.set_ylim(-0.6, len(G) - 0.4); ax.set_xlabel("Blue-side advantage (log-odds), 95% CI", loc="right")
top = ax.secondary_xaxis("top", functions=PCT); top.set_xticks([50, 52, 54, 56]); top.set_xlabel("Blue-side win probability (%)")
save(fig, "fig_side.pdf")

# Figure: momentum estimates with team-clustered 95 % intervals: the pooled logit, then the ordering test and the random-effects model at the baseline,
# with one side advantage for all seasons, and in separate fits by tier and by format; top axis: the implied win probability of the previous winner against an equally rated opponent
h, C = I["headline"], I["cuts"]
specs = [("Baseline", h), ("Common side advantage", dict(J=I["side_effect_ladder"]["common"]["J"], re=I["re"]["common side"])),
         ("Major tier", C["major"]), ("Minor tier", C["other"]), ("Best-of-three", C["Bo3"]), ("Best-of-five", C["Bo5"])]
def bar(q, y, mk, col, lab=None): ax.errorbar(q["est"], y, xerr=1.959964 * q["se_team"], fmt=mk, color=col, mec=INK, mew=0.4, elinewidth=0.9, label=lab)
ys = [6.05, 4.7, 3.35, 2.35, 1, 0]; y0 = 7.5   # rows grouped by a little space: baseline, side advantage, tier, format; the pooled logit on its own above a rule
fig, ax = plt.subplots(figsize=(W1, 2.15), layout="constrained")
ax.axvline(0, color=INK, lw=0.5); bar(h["naive"], y0, "^", "#777777"); ax.axhline(y0 - 0.75, color="#cccccc", lw=0.4)
lo = h["naive"]["est"] - 1.959964 * h["naive"]["se_team"]   # the gap between no momentum and the pooled logit, named: the text calls this excess pseudodependence
ax.annotate("", (lo - 0.006, y0), (0.004, y0), arrowprops=dict(arrowstyle="<->", color="#777777", lw=0.5, mutation_scale=5, shrinkA=0, shrinkB=0)); ax.text(lo / 2, y0 + 0.2, "pseudodependence", ha="center", va="bottom", fontsize=6.5, style="italic", color="#555555")
for i, ((lab, v), y) in enumerate(zip(specs, ys)):   # the two methods side by side in each row
    bar(v["J"], y + 0.19, "o", BLUE, None if i else "ordering test"); bar(v["re"], y - 0.19, "s", VERM, None if i else "random effects")
ax.set_yticks([y0, *ys], ["Pooled logit", *(lab for lab, _ in specs)]); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_ylim(-0.6, y0 + 0.85); ax.set_xlim(-0.15, 0.25); ax.set_xticks([-0.1, 0, 0.1, 0.2]); ax.set_xlabel("Momentum estimate (log-odds), 95% CI")
top = ax.secondary_xaxis("top", functions=PCT)
top.set_xticks([48, 50, 52, 54, 56]); top.set_xlabel("Win probability of the previous winner (%)")
ax.legend(loc="lower right", handletextpad=0.2, labelspacing=0.3, borderaxespad=0.2)
save(fig, "fig_momentum.pdf")

# Figure: workflow diagram, full text width: the statistical tests (series model, two estimators, hypotheses with their verdicts) and what they imply for a forecasting model.
# The verdicts are printed as words, so they are checked against results.json first: a rerun that flips one stops here and the labels have to be rewritten
inside = lambda c: c[0] < 0 < c[1]; HL = I["headline"]; DD = PR["test 2025-26, maps 2+"]["differences"]
if not (inside(HL["J"]["ci95_team"]) and inside(HL["re"]["ci95_team"])): raise ValueError("fig_workflow: 'independence not rejected' no longer holds")
if not ID["main_model"]["tests"]["team"]["identical"]["p"] < 0.05: raise ValueError("fig_workflow: 'identical distribution rejected' no longer holds")
if not (DD["(iii) i.i.d. + updating minus (i) static Elo"]["ci95"][1] < 0 and inside(DD["(iv) updating + momentum minus (iii) i.i.d. + updating"]["ci95"])): raise ValueError("fig_workflow: 'updating helps, momentum adds nothing' no longer holds")
GREEN, GREY = "#009E73", "#777777"
W2, H, Y0 = 15.8, 5.1, 0.28  # cm: full text width of the two-column template; the drawing starts at Y0
fig = plt.figure(figsize=(W2 / 2.54, (H - Y0) / 2.54)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W2); ax.set_ylim(Y0, H); ax.axis("off")
def box(x, y, w, h, ec=INK, fc="white", ls="-", lw=0.6): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", ec=ec, fc=fc, ls=ls, lw=lw))
def arr(p, q, col=INK, lw=0.7, ms=6, rad=0): ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))
def txt(x, y, s, col=INK, fs=7, ha="center", **kw): ax.text(x, y, s, color=col, fontsize=fs, ha=ha, va="center", linespacing=0.95, **kw)
def node(x, y, s, ec=INK, r=0.3, latent=False):  # observed: square; unobserved: dashed circle
    ax.add_patch(Circle((x, y), r, ec=ec, fc="white", ls=(0, (2.5, 1.5)), lw=0.8) if latent else Rectangle((x - r, y - r), 2 * r, 2 * r, ec=ec, fc="white", lw=0.6)); txt(x, y, s, fs=7.5)
for x0, x1, s in ((0.1, 11.82, "Statistical tests of the i.i.d. assumption"), (12.25, 15.75, "Win prediction model")):  # the two parts of the paper, bracketed
    ax.plot([x0, x0, x1, x1], [H - 0.5, H - 0.42, H - 0.42, H - 0.5], color=INK, lw=0.5); txt((x0 + x1) / 2, H - 0.2, s, fs=7.5)
for x, s in ((2.35, "Links between games"), (6.97, "Two estimators"), (10.62, "Hypotheses"), (14.0, "Model design")): txt(x, 4.4, s, GREY, style="italic")
for x in (4.72, 9.0, 11.87): arr((x, 2.2), (x + 0.31, 2.2), GREY, lw=1.4, ms=9)

# 1 links between games: every arrow is one term of the alternative model, and each starts at a variable
TH, X_ = (2.0, 3.55), (3.7, 3.55)  # strength gap; rating, straight above the game it also acts on through the series progress term
arr((1.8, 3.33), (1.1, 2.52), BLUE); arr((2.24, 3.37), (3.5, 2.52), BLUE); ax.plot([2.3, 3.4], [3.55, 3.55], color=BLUE, lw=0.7)
arr((1.3, 2.28), (3.4, 2.28), VERM, lw=1.2, ms=8); arr((1.3, 2.02), (3.4, 2.02), GREEN, rad=0.22); arr((3.7, 3.25), (3.7, 2.52), GREEN); arr((1.1, 1.9), (2.05, 1.0), GREY); arr((2.65, 1.0), (3.6, 1.9), GREY)
node(*TH, r"$\theta$", BLUE, latent=True); node(*X_, "$x$"); node(1.0, 2.2, r"$y_{g-1}$"); node(3.7, 2.2, r"$y_g$"); node(2.35, 0.85, r"$s_g$")
txt(1.58, 3.62, "strength gap,\nunobserved", BLUE, ha="right"); txt(2.85, 3.7, "error $u$", BLUE, 6.8); txt(3.7, 4.03, "rating"); txt(3.85, 2.9, "series\nprogress $\\gamma$", GREEN, ha="left")
txt(2.35, 2.46, r"momentum $b$", VERM); txt(2.35, 1.58, r"series point $\kappa$", GREEN, 6.8)
txt(1.3, 1.3, "side\nselection $q$", GREY, ha="right"); txt(3.4, 1.3, "side\nadvantage " + r"$\beta$", GREY, ha="left")

# 2 the two estimators, and the classifier they replace
X, Wd = 5.2, 3.55
box(X, 3.3, Wd, 0.85, GREY, ls=(0, (3, 2))); txt(X + Wd / 2, 3.92, "Pooled logit", GREY, 7.5); txt(X + Wd / 2, 3.55, "learns rating error as momentum", GREY, 6.8)
box(X - 0.12, 0.38, Wd + 0.24, 2.72, GREY, "#f3f3f3", lw=0.4)
box(X, 2.05, Wd, 0.92, BLUE); txt(X + Wd / 2, 2.68, "Conditional ordering test", fs=7.5); txt(X + Wd / 2, 2.36, r"$\theta$ cancels given the final score", fs=6.8)
box(X, 0.95, Wd, 0.92, BLUE); txt(X + Wd / 2, 1.58, "Random-effects dynamic logit", fs=7.5); txt(X + Wd / 2, 1.26, r"$\theta$ = rating + error $u\sim N(0,\sigma^2)$", fs=6.8)
txt(X + Wd / 2, 0.66, "validated by simulation with known $b$", fs=6.8)

# 3 hypotheses, in the colour of the term each one sets to zero, with the verdict
X, Wd = 9.42, 2.4
box(X, 2.35, Wd, 1.2, VERM); txt(X + Wd / 2, 3.27, "Independence", fs=7.5); txt(X + Wd / 2, 2.93, r"$b=0$"); txt(X + Wd / 2, 2.58, "not rejected", VERM, 6.8)
box(X, 0.85, Wd, 1.2, GREEN); txt(X + Wd / 2, 1.77, "Identical distribution", fs=7.3); txt(X + Wd / 2, 1.43, r"$\gamma=\kappa=0$"); txt(X + Wd / 2, 1.08, "rejected, small effect", GREEN, 6.8)

# 4 what the verdicts imply for a forecasting model: pre-game log-odds, from the rating or from any model, plus an error u that is updated on the results so far;
# momentum is crossed out under the updating, and the output is a box of its own beneath the design. Series progress is not listed: no fitted prediction model has it
X, Wd = 12.25, 3.5; CX = X + Wd / 2; SX = CX - 0.75; z = np.linspace(-3, 3, 121)   # SX: the sketch sits left of centre, its legend to the right
PRE, EQ = r"Pre-game log-odds $\hat\eta_g$", r"$\eta_g=\hat\eta_g+u$,   $u\mid y_1,\ldots,y_{g-1}$"
def sketch(YS, HS):  # the error before the series and after a win: narrower and shifted (baseline YS, height scale HS), with a two-line legend to its right
    dens = lambda m, sd, h: HS * h * np.exp(-0.5 * ((z - m) / sd) ** 2); LX = CX + 0.1
    ax.plot([SX - 0.78, SX + 0.78], [YS, YS], color=INK, lw=0.4); ax.plot([SX, SX], [YS - 0.04, YS + 0.04], color=INK, lw=0.4)
    for y, lab, col, kw, par in ((YS + 0.52 * HS, "before", GREY, dict(lw=0.8, ls=(0, (3, 2))), (0, 1, 0.42)), (YS + 0.2 * HS, "after a win", BLUE, dict(lw=1.0), (0.8, 0.8, 0.54))):
        ax.plot(SX + z * 0.24, YS + dens(*par), color=col, **kw); ax.plot([LX, LX + 0.27], [y, y], color=col, **kw); txt(LX + 0.34, y, lab, col, 6.8, ha="left")   # curve, its sample, its label
box(X, 1.16, Wd, 2.99, INK)
box(X + 0.2, 3.47, Wd - 0.4, 0.57, GREY); txt(CX, 3.87, PRE, fs=7.5); txt(CX, 3.61, "from the rating or any model", GREY, 6.8)
arr((CX, 3.47), (CX, 3.31), GREY, lw=1.0, ms=7)
box(X + 0.2, 1.9, Wd - 0.4, 1.41, BLUE); txt(CX, 3.14, "Within-series updating", BLUE, 7.3); txt(CX, 2.87, EQ, fs=7.5); sketch(2.08, 0.9)
box(X + 0.2, 1.26, Wd - 0.4, 0.56, VERM); txt(CX, 1.67, r"$\times$ momentum", VERM, 7.5); txt(CX, 1.41, "adds nothing once updated", VERM, 6.8)
arr((CX, 1.16), (CX, 0.9), GREY, lw=1.0, ms=7); txt(CX + 0.15, 1.04, "output", GREY, 6.8, ha="left", style="italic")
box(X, 0.38, Wd, 0.52, INK); txt(CX, 0.64, r"$P(\mathrm{next\ game})$,   $P(\mathrm{series})$", fs=7.5)
save(fig, "fig_workflow.pdf")

print("tables and figures written")
