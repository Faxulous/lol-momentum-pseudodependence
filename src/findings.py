"""Stage 12 of 12 (findings) - FINDINGS.txt (plain text), every headline number read from out/results.json.
Run: python findings.py
"""
import lib as L
import os, numpy as np

R = L.results(); B = R["build"]; S = R["sample"]; I = R["independence"]; D = R["identical"]; M = R["simulation"]; P = R["forecast"]
h = I["headline"]; lad = I["side_effect_ladder"]; re = I["re"]; bd = I["bounds"]; C = I["cuts"]
mm = D["main_model"]; mi = D["map_index"]; Q = D["quality"]; qr = Q["RE"]
o = []
def w(s=""): o.append(s)
def es(e, s, d=3): return f"{e:+.{d}f} ({s:.{d}f})"
def e2(v): return f"{v['est']:+.3f} (model se {v['se']:.3f}; team-clustered se {v['se_team']:.3f}; z_team {v['est'] / v['se_team']:+.2f})"
pr = lambda b: f"{100 * L.expit(b):.1f} %"

w("FINDINGS  -  are maps in a professional LoL best-of series independent and identically distributed?")
w("=" * 118)
w(f"Written by src/findings.py from out/results.json; no number is typed by hand.")
w(f"DATA: {B['source']} (Oracle's Elixir match records); last game in file {B['file_last_game']}; cutoff {B['cutoff']}; last game used {B['last_game']}.")
lw = B.get("last_worlds_series")
if lw: w(f"Last Worlds 2026 series in the data: {lw['teams']}, {lw['score']}, {lw['date']}.")
w("Momentum is in log-odds: b > 0 means the winner of the previous map is more likely to win the next one against an equal opponent, sides apart; in")
w("brackets its win probability. 'team se' = sandwich standard error allowing two series that share a team to be correlated. Intervals are 95 %.")
w()
w("1. SAMPLE"); w("-" * 118)
w(f"Source: Oracle's Elixir match file, {B['games_in_file']:,} game records, {B['games']:,} after dropping {B['games_without_teams_or_winner_dropped']} without teams/winner, {B['duplicate_records_dropped']} duplicates and {B['games_after_cutoff_dropped']} in series starting after the cutoff; {B['first_game'][:10]} to {B['last_game'][:10]}; {B['competitions_in_file']} competitions.")
w("Rules: seasons 2019-2026 (calendar years; series starting on or before the cutoff); ALL competitions in the file; series = chain of games of one pairing")
w("in one competition, uninterrupted by other opponents, provider game numbers 1, 2, 3, ...; formats Bo3 and Bo5 (2-1 => Bo3, three wins => Bo5; a split counts as Bo3")
fr = B["format_rule"]; w(f"only if its 2-1 results outnumber its 1-1 results, else only its Bo5 series are kept: {fr['bo2_splits']} best-of-two splits in {fr['bo2_competitions']} competitions); Elo (K=24, 25 % yearly shrink) from all prior games in the file.")
for e in B["exclusions"]: w(f"   {e['step']:70s} {e['series']:>7,} series {e['games']:>7,} games")
w(f"Sample: {S['n_series']:,} series ({S['by_format']['Bo3']:,} Bo3, {S['by_format']['Bo5']:,} Bo5), {S['n_maps']:,} maps, {S['n_transitions']:,} transitions, {S['n_competitions']} competitions, {S['n_teams']:,} teams.")
w(f"Scorelines: " + ", ".join(f"{k}: {v:,}" for k, v in S["by_score"].items()) + f".  Not sweeps (ordering test): {S['informative_total']:,}.")
w(f"Tiers: major = {', '.join(f'{k} {a}-{b}' if a != b else f'{k} {a}' for k, (a, b) in B['major_leagues'].items())} + internationals {', '.join(B['international_events'])} (without {B['promotion_series_to_minor']} promotion and {B['ewc_qualifier_series_to_minor']} EWC-qualifier series, which are minor): {S['by_tier']['major']['series']:,} series in {S['by_tier']['major']['competitions']} codes; other: {S['by_tier']['other']['series']:,} series in {S['by_tier']['other']['competitions']} competitions.")
w(f"   major: " + ", ".join(f"{k} {v:,}" for k, v in B["leagues"]["major"].items()))
w(f"   largest other: " + ", ".join(f"{k} {v:,}" for k, v in B["leagues"]["largest_other"].items()) + "   (full list: out/tables/leagues.csv)")
v = B["validation_against_match_id"]; w(f"Series reconstruction against the match in the game id (Chinese leagues): {v['series_exact']:,} of {v['series_kept']:,} kept series are exactly one true match ({100 * v['share']:.2f} %)")
w("season  series (major / other)   maps   transitions  Bo5   not sweeps  repeat %   P(loser blue | lost red)  P(loser blue | lost blue)")
sl = {r["season"]: r for r in S["side_law_by_season"]}
for s_, v in S["by_season"].items():
    a = v["all"]; w(f"  {s_}   {a['series']:>6,} ({v['major']['series']:>5,} / {v['other']['series']:>6,})  {a['maps']:>6,}  {a['transitions']:>6,}  {a['bo5']:>5,}  {a['informative']:>6,}     {100 * a['repeat_rate']:.1f}        {100 * sl[int(s_)]['p_blue_given_lost_on_red']:.0f} %                      {100 * sl[int(s_)]['p_blue_given_lost_on_blue']:.0f} %")
w(f"Side assignment is result-dependent before 2026 and changed in 2026 (first-selection rule): blue held first pick in {100 * S['first_pick']['2026']['p_blue_side_has_first_pick']:.0f} % of maps 2+ in 2026.")
w(f"Blue-side advantage beta by side group ({L.SIDE_BY}), random effects (team se) and blue's win probability between equal teams: " + "; ".join(f"{k}: {es(v['RE']['est'], v['RE']['se_team'])}, {100 * v['p_blue_equal_strength']:.1f} %" for k, v in I["side_effect_by_group"].items()) + ".")
w(f"Blue-side win probability between equal teams, expit(beta) from the ordering test by era: " + ", ".join(f"{k}: {100 * L.expit(v['beta']):.1f} %" for k, v in I["side_effect_by_era"].items()) + ".")
w(f"Fearless draft (read from the drafts): {S['fearless_2025_26']['fearless']:,} of {S['fearless_2025_26']['series']:,} series in 2025-26; {S['fearless_before_2025']['fearless']:,} of {S['fearless_before_2025']['series']:,} before.")
w()
w("2. HYPOTHESIS 1 - INDEPENDENCE"); w("-" * 118)
w(f"Raw: previous winner wins the next map {100 * S['raw_repeat_rate']:.1f} % of the time.")
w(f"Pooled logit (Elo, side):              b = {e2(h['naive'])}   [{pr(h['naive']['est'])}]   n = {h['n_transitions']:,} transitions")
for k, lab in (("S", "Ordering test S (sides fixed)      "), ("C", "Ordering test C (history-free)    "), ("J", "ORDERING TEST J (primary)         ")):
    w(f"{lab}: lambda = {e2(h[k])}   [{pr(h[k]['est'])}]   n = {h[k]['n']:,} series")
w(f"   J: 95 % CI (team) [{h['J']['ci95_team'][0]:+.3f}, {h['J']['ci95_team'][1]:+.3f}]; profile-likelihood (model) [{h['J']['profile']['0.95'][0]:+.3f}, {h['J']['profile']['0.95'][1]:+.3f}]; p (team) {h['J']['p_team']:.3f}; p (model, LR) {h['J']['p']:.3f}")
w(f"   J: repeats observed {I['J_repeats_observed_vs_expected']['obs']:.0f} vs expected {I['J_repeats_observed_vs_expected']['exp']:.1f}; second-order side law (J2) {e2(h['J2'])}")
w(f"RANDOM-EFFECTS DYNAMIC LOGIT (normal): b = {e2(h['re'])}   [{pr(h['re']['est'])}]   n = {h['re']['n']:,} series; sigma = {h['re']['sigma']:.3f} ({h['re']['sigma_se']:.3f}); LR(sigma=0) = {re['base']['LR_sigma0']:.1f}")
w(f"   RE: 95 % CI (team) [{h['re']['ci95_team'][0]:+.3f}, {h['re']['ci95_team'][1]:+.3f}]; profile (model) [{h['re']['profile']['0.95'][0]:+.3f}, {h['re']['profile']['0.95'][1]:+.3f}]; p (team) {h['re']['p_team']:.3f}")
w(f"   RE discrete mixing (K = {re['discrete']['K_bic']} by BIC; more points do not raise the likelihood): b = {es(re['discrete']['est'], re['discrete']['se'])};  without the intercept: {es(re['no intercept']['est'], re['no intercept']['se_team'])} (intercept of the game-1 blue team {es(re['base']['const']['est'], re['base']['const']['se_team'])});  no Elo: {es(re['no Elo']['est'], re['no Elo']['se'])}, sigma {re['no Elo']['sigma']:.2f}")
w("Standard errors (model / series sandwich / competition / team-dyadic):")
for k, lab in (("naive", "naive"), ("J", "J    "), ("re", "RE   ")):
    c = h[k]["se_cl"]; w(f"   {lab}: {c['model']:.4f} / {c['series']:.4f} / {c['competition']:.4f} / {c['team']:.4f}   ({c['n_teams']:,} teams, {c['n_competitions']} competitions)")
w("Intervals, tests and bounds use the team-clustered errors (the dependence the design suggests; larger than")
w("the model-based errors for the primary estimates; valid under misspecification). Caveat: in small subsets the dyadic estimator can fall below the model se.")
w("Side-effect specification ladder (J team se; RE):")
for k, v in lad.items():
    w(f"   side effect by {k:22s} ({v['n_side_effects']:2d}): J {es(v['J']['est'], v['J']['se_team'])}   RE {(es(v['RE']['est'], v['RE']['se_team']) if 'se_team' in v['RE'] else f"{v['RE']['est']:+.3f} (model se {v['RE']['se']:.3f})")}" + (f"   LR vs common p = {v['p_vs_common_J']:.3f} (J)" if "p_vs_common_J" in v else ""))
w("Model-free deciders (previous winner's win rate; side-balanced = mean of the blue and red rates; team se):")
for k, v in I["deciders"].items():
    b_ = v["side_balanced"]; w(f"   {k}: n = {v['all']['n']:,}; raw {100 * v['all']['rate']:.1f} %; on blue {100 * v['blue']['rate']:.1f} % (n {v['blue']['n']:,}); on red {100 * v['red']['rate']:.1f} % (n {v['red']['n']:,}); balanced {100 * b_['rate']:.1f} % (se {100 * b_['se_team']:.2f} pp, z {b_['z_team']:+.2f})")
w("One-sided bound on positive momentum (team-clustered, upper one-sided 95 % limit; in brackets percentage points above 50 %):")
for k, v in bd["rows"].items(): w(f"   {k:44s} est {v['est']:+.3f}   upper {v['upper95_one_sided']:+.4f} ({v['upper95_one_sided_pp']:+.2f} pp)   two-sided 95 % upper {v['upper975']:+.4f} ({v['upper975_pp']:+.2f} pp)")
w(f"   largest across the {bd['n_rows']} specifications: {bd['largest']['upper95_one_sided']:+.4f} ({bd['largest']['upper95_one_sided_pp']:+.2f} pp) one-sided, {bd['largest']['upper975']:+.4f} ({bd['largest']['upper975_pp']:+.2f} pp) two-sided; lowest 95 % lower limit {bd['smallest_lower975']:+.3f} ({pr(bd['smallest_lower975'])})")
w(f"   one percentage point (b = {bd['margin_logit']:.3f}) rejected one-sided in every specification, largest p = {bd['largest_p_vs_1pp']:.4f} (margin chosen after seeing the estimates). MDE (80 % power): {bd['mde80']['J']:.3f} = {bd['mde80']['J_pp']:.1f} pp.")
w()
w("3. HYPOTHESIS 2 - IDENTICAL DISTRIBUTION (does the win probability depend on position in the series?)"); w("-" * 118)
c = mm["coef"]
w("Main model (RE dynamic logit): logit P = delta*Elo + beta*side + b*previous + gamma*Elo*(map-1) + kappa*state(Bo5: series point - facing elimination) + u")
for k, lab in (("elo", "delta "), ("b", "b     "), ("elo_x_m", "gamma "), ("state", "kappa ")): w(f"   {lab} = {e2(c[k])}")
w(f"   sigma = {mm['sigma']:.3f}")
t = mm["tests"]["team"]; tm = mm["tests"]["model"]
w(f"   Wald tests (team-clustered | model): independence b=0: p = {t['independence']['p']:.4f} | {tm['independence']['p']:.4f};  identical distribution gamma=kappa=0: p = {t['identical']['p']:.4f} | {tm['identical']['p']:.4f};  i.i.d.: p = {t['iid']['p']:.4f} | {tm['iid']['p']:.4f}")
j = mm["J"]["est"]
w(f"   Ordering test, same three tilts: momentum {es(j['rep']['est'], j['rep']['se_team'])}; Elo x (map-1) {es(j['elo_x_m']['est'], j['elo_x_m']['se_team'])} (z {j['elo_x_m']['z_team']:+.2f}); state (test only) z {j['state']['z_team']:+.2f}; joint LR p = {mm['J']['p_LR']:.3f}")
a = mi["J elo x map alone, all"]["est"]["elo_x_m"]; w(f"   Ordering test, Elo x (map-1) alone: {es(a['est'], a['se_team'])} (z {a['z_team']:+.2f})")
sl_ = mi["RE elo by map (1, 2, 3+)"]["coef"]; w(f"   Elo coefficient by map: map 1 {sl_['elo_m1']['est']:.2f}, map 2 {sl_['elo_m2']['est']:.2f}, maps 3+ {sl_['elo_m3p']['est']:.2f}; equality p (team) = {mi['RE elo by map (1, 2, 3+)']['wald_equal_slopes_team']['p']:.4f}")
f_ = mm["implied_favourite_win_probability"]; w(f"   Implied favourite win probability: gap 100: map 1 {100 * f_['gap 100']['map 1']:.1f} %, map 3 {100 * f_['gap 100']['map 3']:.1f} %; gap 200: {100 * f_['gap 200']['map 1']:.1f} % -> {100 * f_['gap 200']['map 3']:.1f} %")
w("   gamma by era: " + "; ".join(f"{e}: {es(Q['subgroups'][e]['coef']['elo_x_m']['est'], Q['subgroups'][e]['coef']['elo_x_m']['se_team'])}" for e in L.ERAS))
st = D["bo5_state"]; w(f"   Bo5 state: raw win rate on series point {100 * st['raw']['win_rate_on_series_point']:.1f} %, facing elimination {100 * st['raw']['win_rate_facing_elimination']:.1f} %; naive coefficient {es(st['RE Bo5: + state']['naive']['state']['est'], st['RE Bo5: + state']['naive']['state']['se_team'])}; RE (Bo5 only) {es(st['RE Bo5: + state']['coef']['state']['est'], st['RE Bo5: + state']['coef']['state']['se_team'])}")
dd = D["deciders"]; w(f"   Deciders: Elo x decider (with Elo x map) {es(dd['RE: elo x decider + elo x map']['coef']['elo_x_dec']['est'], dd['RE: elo x decider + elo x map']['coef']['elo_x_dec']['se_team'])}; momentum at deciders minus elsewhere {es(dd['RE: momentum at deciders minus elsewhere']['diff'], dd['RE: momentum at deciders minus elsewhere']['se_team'])}; second lag {es(D['other']['RE + second lag']['coef']['lag2']['est'], D['other']['RE + second lag']['coef']['lag2']['se_team'])}")
w("VERDICT: independence is not rejected; identical distribution is rejected - the favourite's edge shrinks on later maps (concentrated before 2025); no series-point, elimination or decider effect.")
w()
w("4. QUALITY INTERACTION (do the departures differ by rating gap, tier, format?)"); w("-" * 118)
qc = qr["coef"]
w("Main model with b, gamma, kappa linear in centred |Elo|/400, major, Bo5; Elo slope and log sigma linear in the same three:")
for k in ("b", "b_x_gap", "b_x_major", "b_x_bo5", "elo_x_m", "elom_x_major", "elom_x_bo5", "state", "state_x_gap", "state_x_major"): w(f"   {k:14s} {e2(qc[k])}")
tq = qr["tests"]["team"]; w(f"   Wald homogeneity (7 interactions, team): chi2 = {tq['homogeneity']['stat']:.1f}, p = {tq['homogeneity']['p']:.4f}; momentum interactions p = {tq['momentum_homogeneity']['p']:.4f}; position interactions p = {tq['position_homogeneity']['p']:.4f}")
w(f"   log sigma: " + ", ".join(f"{k} {v['est']:+.3f} ({v['se']:.3f})" for k, v in qr["log_sigma"].items()))
jq = Q["J momentum"]["est"]; w(f"   Ordering test: momentum x gap {es(jq['rep_x_gap']['est'], jq['rep_x_gap']['se_team'])}, x major {es(jq['rep_x_major']['est'], jq['rep_x_major']['se_team'])}, x Bo5 {es(jq['rep_x_bo5']['est'], jq['rep_x_bo5']['se_team'])}; Elo x map x major {es(Q['J elo x map']['est']['elom_x_major']['est'], Q['J elo x map']['est']['elom_x_major']['se_team'])}")
w(f"   With ONE common sigma the model shows momentum x major = {es(Q['RE common sigma']['coef']['b_x_major']['est'], Q['RE common sigma']['coef']['b_x_major']['se_team'])}: an artefact of sigma being smaller in the major tier ({C['major']['re']['sigma']:.2f} vs {C['other']['re']['sigma']:.2f}).")
w("   Subgroup fits (own nuisance parameters; estimate (team se)):       momentum J      momentum RE     Elo x (map-1)       state (Bo5)")
for k, k2 in (("|Elo| < 50", "gap < 50"), ("|Elo| 50-150", "gap 50-150"), ("|Elo| >= 150", "gap >= 150"), ("major", "major"), ("other", "other"), ("Bo3", "Bo3"), ("Bo5", "Bo5")):
    sg = Q["subgroups"][k2]["coef"]; w(f"      {k:14s} n = {C[k]['n_series']:>6,}:  {es(C[k]['J']['est'], C[k]['J']['se_team'])}   {es(sg['b']['est'], sg['b']['se_team'])}   {es(sg['elo_x_m']['est'], sg['elo_x_m']['se_team'])}   " + (es(sg["state"]["est"], sg["state"]["se_team"]) if "state" in sg else "--"))
w(f"VERDICT: homogeneity {'is' if tq['homogeneity']['p'] < 0.05 else 'is not'} rejected at 5 %. Momentum x rating gap z {qc['b_x_gap']['z_team']:+.2f} (RE), {jq['rep_x_gap']['z_team']:+.2f} (ordering test); fading edge x major tier z {qc['elom_x_major']['z_team']:+.2f}; rating slope x gap z {qc['elo_x_gap']['z_team']:+.2f}.")
w()
w("5. SIMULATION UNDER THE EMPIRICAL SIDE LAW"); w("-" * 118)
A0 = M["grid"]["+0.000"]; w(f"Design: real skeleton; delta {M['design']['delta']:.2f}, beta {min(M['design']['beta'].values()):.3f} to {max(M['design']['beta'].values()):.3f} by side group, sigma {M['design']['sigma']:.3f}; {A0['n']} runs at b = 0, {M['n_sims_per_point']} at each other point.")
w("b = 0:   estimator   mean      sd      mean se   rejection rate")
for e in ("naive", "C", "S", "J", "re"): w(f"         {e:6s}   {A0[e]['mean']:+.4f}   {A0[e]['sd']:.4f}   {A0[e]['mean_se']:.4f}   " + ("n/a" if e == "naive" else f"{100 * A0[e]['reject']:.1f} % (mc se {100 * A0[e]['reject_mc_se']:.1f})"))
w("Recovery (mean estimate) and power (rejection of b = 0):  true b: naive / C / S / J / RE | J rejects / RE rejects")
for k, v in M["grid"].items(): w(f"   {k}: {v['naive']['mean']:+.3f} / {v['C']['mean']:+.3f} / {v['S']['mean']:+.3f} / {v['J']['mean']:+.3f} / {v['re']['mean']:+.3f} | {100 * v['J']['reject']:.0f} % / {100 * v['re']['reject']:.0f} %")
sj = I["J_sensitivity"]; et = sj["side_law_tilt"]["eta"]
w(f"Side law tilt (logit of 'loser plays blue' per 400 rating points): own {et['own to 2025']:+.3f}, opponent {et['opponent to 2025']:+.3f} to 2025; own {et['own 2026']:+.3f}, opponent {et['opponent 2026']:+.3f} in 2026.")
w("Ordering test under other side laws (J, team se): " + ";  ".join(f"{k}: {sj[k]['est']:+.4f} ({sj[k]['se_team']:.4f})" for k in ("cells only (no ratings)", "rating gap only", "ratings + team habit", "second order + ratings + team habit")))
nc = M["null_calibration_stage3"]; w(f"Null calibration of the position tests ({nc['re_elotime']['n']} runs): gamma RE {100 * nc['re_elotime']['reject']:.1f} %, gamma J {100 * nc['J_elotime']['reject']:.1f} %, kappa RE {100 * nc['re_state']['reject']:.1f} %, kappa J {100 * nc['J_state']['reject']:.1f} %, joint i.i.d. Wald {100 * nc['re_iid_wald']['reject']:.1f} %; naive state coefficient under the null {nc['naive_state']['mean']:+.3f}.")
w()
w("6. OUT-OF-SAMPLE PREDICTIVE CHECK (train <= 2024; test 2025-26, maps 2+)"); w("-" * 118)
t = P["test 2025-26, maps 2+"]; w(f"{t['n_series']:,} series, {t['n_maps']:,} maps.  log-loss / Brier / predicted P(previous winner wins)   [realised {100 * t['prev_winner']['realised']:.1f} %]")
for k in t["logloss"]: w(f"   {k:44s} {t['logloss'][k]:.5f} / {t['brier'][k]:.5f} / {100 * t['prev_winner']['predicted'][k]:.1f} %")
for k, v in t["differences"].items(): w(f"   {k:76s} {1000 * v['diff']:+.2f}e-3 [{1000 * v['ci95'][0]:+.2f}, {1000 * v['ci95'][1]:+.2f}]")
w()
w("7. SENSITIVITY OF THE MAIN RESULT"); w("-" * 118)
nb = C["competition-seasons without Bo2"]
w(f"a. Format-certain subsample (competition-seasons with no 1-1 series; {nb['n_series']:,} series): J {e2(nb['J'])}; RE {e2(nb['re'])}. Team-clustered z of J there: {nb['J']['z_team']:+.2f}.")
sig = lambda p: "significant" if p < 0.05 else "not significant"   # the verdicts are computed, so a rerun cannot leave a false one behind
w(f"b. The primary J is {sig(h['J']['p'])} at 5 % with model-based errors (z {h['J']['est'] / h['J']['se']:+.2f}, LR p {h['J']['p']:.3f}) and {sig(h['J']['p_team'])} with team-clustered errors (z {h['J']['z_team']:+.2f}, p {h['J']['p_team']:.3f}).")
g = C["|Elo| >= 150"]; ss = I["subset_summary"]
w(f"c. Rating gap >= 150: RE {e2(g['re'])}; J {e2(g['J'])}. Here the team-clustered se is SMALLER than the model se; {ss['n_estimates']} subset estimates, most negative z_team {ss['min_z']['z']:+.2f} (Bonferroni p {ss['min_z_bonferroni_p']:.3f}).")
w(f"d. Null rejection rates of the gamma test with model-based errors at nominal 5 % ({nc['re_elotime']['n']} runs): RE {100 * nc['re_elotime']['reject']:.1f} %, ordering test {100 * nc['J_elotime']['reject']:.1f} %.")
w(f"e. The side-effect specification moves the estimate between {bd['range_est'][0]:+.3f} and {bd['range_est'][1]:+.3f}.")
w("None of these touches 'no positive momentum'; together they mean a small negative momentum (about one point against the previous winner) cannot be ruled in or out.")
w()
w("8. IS STRENGTH CONSTANT WITHIN A SERIES, AND DOES THE 2026 CHOICE OF DRAFT POSITION MATTER?"); w("-" * 118)
ot = D["other"]; lu = I["lineups"]; ce = lambda q, k: es(q["coef"][k]["est"], q["coef"][k]["se_team"])
w("Momentum by subset (J; RE; estimate (team se)), then the fade gamma of the main model fitted on the subset:")
for k in ("fearless draft, 2025-26", "no fearless draft, 2019-24"):
    w(f"   {k:30s} n = {C[k]['n_series']:>6,}: J {es(C[k]['J']['est'], C[k]['J']['se_team'])}   RE {es(C[k]['re']['est'], C[k]['re']['se_team'])}   gamma {ce(ot['RE main, ' + k], 'elo_x_m')}")
for k in ("same five players throughout", "without 2026"): w(f"   {k:30s} n = {C[k]['n_series']:>6,}: J {es(C[k]['J']['est'], C[k]['J']['se_team'])}   RE {es(C[k]['re']['est'], C[k]['re']['se_team'])}")
w(f"Lineups: a team changes its five players during the series in {lu['changed']:,} of {S['n_series']:,} series ({100 * lu['changed'] / S['n_series']:.1f} %; {lu['changed_major']:,} in the major tier); a player name is missing in {lu['unknown']:,}.")
fp = ot["RE + first pick 2026"]; w(f"First pick in 2026 (known for {100 * fp['known']:.1f} % of the games; blue holds it in {100 * S['first_pick']['2026']['p_blue_side_has_first_pick']:.0f} % of games 2+): RE with a first-pick term {ce(fp, 'first_pick')}, momentum {ce(fp, 'b')}.")
l2 = ot["J Bo5: rep + lag2"]["est"]["lag2"]; w(f"Result two games back: RE {ce(ot['RE + second lag'], 'lag2')}; ordering test, Bo5 {es(l2['est'], l2['se_team'])}.")
w(f"Wald test of the two terms that depend on earlier results, b = kappa = 0 (team-clustered): p = {mm['tests']['team']['history']['p']:.4f}.")
w()
w("Files: out/results.json (one section per stage); out/tables/*.tex, leagues.csv; out/exclusions.csv;")
w("out/sims.csv; out/fig/*.pdf; data/panel.parquet. Rerun: see README.md.")
open(os.path.join(L.HERE, "FINDINGS.txt"), "w").write("\n".join(o) + "\n")
print("\n".join(o[:14]))
