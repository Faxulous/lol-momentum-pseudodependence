"""Stage 1 of 12 (build) - the sample.   data/oe_games.parquet (Oracle's Elixir match records) -> data/panel.parquet, results.json["build"],
out/tables/leagues.csv, out/exclusions.csv

Sample definition (everything below is decided here and nowhere else):
  source      data/oe_games.parquet: the professional match records of Oracle's Elixir (oracleselixir.com, match data
              downloads), one row per game, as collected by daily downloads up to 2 December 2026.  A game keeps the
              record published in the month after it was played; `game` is the provider's game number within the match
              (game 1, 2, ...), from the provider's yearly files as they stood in late November 2026.
  seasons     calendar years SEASON_MIN..SEASON_MAX; series that START on or before CUTOFF (UTC date, inclusive)
  leagues     every competition in the file;  alternative reported: the major tier only
  tiers       major = the first-division league of each major region in the seasons it was one (MAJOR_LEAGUES below)
              and the international events (INTERNATIONAL), the Esports World Cup only from the first day of its main
              event (EWC_MAIN: the provider files the regional qualifiers under the same code), and without the
              promotion tournaments the provider files under a league's code (a series without a split label in which
              a team plays that appears in no labelled split of that league and season);
              other = every other competition in the file (regional, secondary and development leagues)
  series      a run of games between the same two teams in the same competition in which neither team plays anyone
              else in between and the provider's game numbers run 1, 2, 3, ...  A game without a number joins the run
              it interrupts; runs with a missing number or not starting at game 1 are dropped.  No time threshold.
  formats     best-of-three and best-of-five.  2-1 => Bo3; 3-0, 3-1, 3-2 => Bo5.  A 2-0 is a Bo3 sweep unless its split
              (competition, year, split) played best-of-two, where both games are always played: a split counts as
              best-of-three only if its 2-1 results outnumber its 1-1 results, and from every other split only the
              Bo5 series are kept (its 2-1 series, usually playoffs, go with its 2-0 series so that no scoreline is
              selected).  Dropped: single games (Bo1), 1-1 series, 2-0 and 2-1 series of those splits, impossible
              scorelines, series whose last map was not won by the series winner, runs with incomplete game numbers.
  strength    sequential Elo (K = 24, start 1500, 25 % shrink to the mean at each calendar-year boundary) computed over
              EVERY game in the file in time order (Bo1 games included), read off before the first map of a series,
              so it uses prior games only.

Run:  python build.py [CUTOFF=YYYY-MM-DD]      (env IID_CUTOFF also sets the cutoff)
"""
import os, sys, json
import numpy as np, pandas as pd
import lib as L

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CUTOFF = os.environ.get("IID_CUTOFF", "2026-11-15")
for a in sys.argv[1:]:
    if a.startswith("CUTOFF="): CUTOFF = a.split("=", 1)[1]
    elif len(a) == 10 and a[4] == "-": CUTOFF = a
SEASON_MIN, SEASON_MAX = 2019, 2026
ELO_K = 24.0; ELO_START = 1500.0; ELO_YEAR_SHRINK = 0.25
GAP_H = 12.0                                                                # data cleaning: a series with a longer gap between consecutive games is dropped
# major tier: first-division leagues of the major regions (Korea, China, EMEA, North America / the Americas, Asia-Pacific
# from 2025) and the international events (World Championship, Mid-Season Invitational, First Stand, Esports World Cup)
# (first season, last season) in which each league code is the first division of a major region.  2025 merged LCS and the
# South American CBLOL into the two conferences of the LTA (code "LTA": their cross-conference play) and the Pacific
# leagues into the LCP (the Latin American LLA also went into the LTA); 2026 split the LTA back into LCS and CBLOL, both tier-one leagues with direct slots at the
# international events.  Before 2025 CBLOL and the Pacific leagues were minor regions; that includes the Taiwanese LMS
# of 2019, which is left minor so that the tier through 2024 is the same four regions in every season.
MAJOR_LEAGUES = {"LCK": (2019, 2026), "LPL": (2019, 2026), "LEC": (2019, 2026), "LCS": (2019, 2026),
                 "LTA N": (2025, 2025), "LTA S": (2025, 2025), "LTA": (2025, 2025), "LCP": (2025, 2026), "CBLOL": (2026, 2026)}
INTERNATIONAL = ["WLDs", "MSI", "FST", "EWC"]
# Esports World Cup: first day of the main event, by season.  Earlier series under the code are regional qualifiers
# (2026: April to June) and are minor tier.  A season missing here stops the build.
EWC_MAIN = {2024: "2024-07-04", 2025: "2025-07-16", 2026: "2026-07-15"}


def elo_ratings(df):
    rating = {}; last_season = {}
    pre_blue = np.empty(len(df)); pre_red = np.empty(len(df)); seasons = df.date.dt.year.values
    for i, (bt, rt, w, yr) in enumerate(zip(df.blue_team.values, df.red_team.values, df.winner.values, seasons)):
        for tm in (bt, rt):
            if tm not in rating: rating[tm] = ELO_START; last_season[tm] = yr
            elif last_season[tm] != yr:
                rating[tm] = ELO_START + (1 - ELO_YEAR_SHRINK) * (rating[tm] - ELO_START); last_season[tm] = yr
        rb, rr = rating[bt], rating[rt]; pre_blue[i], pre_red[i] = rb, rr
        exp_b = 1.0 / (1.0 + 10 ** ((rr - rb) / 400.0)); res_b = 1.0 if w == 1 else 0.0
        rating[bt] = rb + ELO_K * (res_b - exp_b); rating[rt] = rr + ELO_K * ((1 - res_b) - (1 - exp_b))
    return pre_blue, pre_red


def main():
    B = {"source": os.path.relpath(L.GAMES, L.HERE), "cutoff": CUTOFF,
         "seasons": [SEASON_MIN, SEASON_MAX], "elo": dict(K=ELO_K, start=ELO_START, year_shrink=ELO_YEAR_SHRINK),
         "major_leagues": {k: list(v) for k, v in MAJOR_LEAGUES.items()}, "international_events": INTERNATIONAL, "ewc_main_event": EWC_MAIN, "max_gap_hours": GAP_H}
    ch = [f"ch_{s}_{r}" for s in ("blue", "red") for r in L.ROLES]
    df = pd.read_parquet(L.GAMES, columns=["tournament", "split", "game_id", "date", "game", "blue_team", "red_team", "winner", "blue_first_pick"] + ch)
    B["games_in_file"] = int(len(df))
    B["file_first_game"] = str(df.date.min()); B["file_last_game"] = str(df.date.max())
    bad = df[["blue_team", "red_team", "winner"]].isna().any(axis=1)
    if bad.mean() > 0.01: raise ValueError("source file looks broken")
    B["games_without_teams_or_winner_dropped"] = int(bad.sum())
    df = df[~bad].copy()
    if not df.winner.isin([1, 2]).all(): raise ValueError("winner must be 1 (blue) or 2 (red)")
    df = df.sort_values(["date", "game", "game_id"]).reset_index(drop=True)      # game number (missing for a few games) orders games that share a recorded time
    dup = df.duplicated(["tournament", "date"] + ch, keep="first")               # one game = one competition, recorded time and draft; the record with a game number is kept
    B["duplicate_records_dropped"] = int(dup.sum())
    df = df[~dup].reset_index(drop=True)
    yr = df.date.dt.year
    B["games_outside_seasons_dropped"] = int(((yr < SEASON_MIN) | (yr > SEASON_MAX)).sum())
    df = df[(yr >= SEASON_MIN) & (yr <= SEASON_MAX)].reset_index(drop=True)
    df["elo_blue_pre"], df["elo_red_pre"] = elo_ratings(df)

    # ---- series = uninterrupted run of one pairing in one competition whose provider game numbers run 1, 2, 3, ...
    df["pair"] = ["|".join(sorted((a, b))) for a, b in zip(df.blue_team, df.red_team)]
    B["games_without_game_number"] = int(df.game.isna().sum())
    i = np.arange(len(df))
    lg = pd.DataFrame({"i": np.tile(i, 2), "team": np.r_[df.blue_team, df.red_team]}).sort_values("i", kind="stable")
    prev = lg.groupby("team").i.shift().to_numpy()                               # each team's previous game, any opponent
    pb, pr = prev[lg.i.duplicated().to_numpy() == 0], prev[lg.i.duplicated().to_numpy()]
    j = np.where(pb == pr, pb, np.nan)                                           # both teams' previous game is one and the same game
    jj = np.nan_to_num(j, nan=0).astype(int); pg = df.game.to_numpy()[jj]; g = df.game.to_numpy()
    cont = ~np.isnan(j) & (df.tournament.to_numpy()[jj] == df.tournament.to_numpy()) & (g != 1) & ((g == pg + 1) | np.isnan(g) | np.isnan(pg))
    sid = i.copy()
    for k in np.flatnonzero(cont): sid[k] = sid[jj[k]]                           # inherit the run of the previous game (time order)
    df["_k"] = sid
    first_date = df.groupby("_k", sort=False).date.transform("min")
    df["series"] = df.tournament + "|" + df.pair + "|" + first_date.dt.strftime("%Y-%m-%dT%H:%M:%S")
    if df.groupby("series")._k.nunique().max() != 1: raise ValueError("two runs share a series label")
    df["map_no"] = df.groupby("series").cumcount() + 1
    df["_gap"] = df.groupby("series").date.diff().dt.total_seconds() / 3600 > GAP_H
    df["_num"] = df.game == df.map_no                                            # all True in a run <=> numbers are 1..n, none missing
    # cutoff: series that start after the cutoff date are dropped (their games do not enter anything)
    late = first_date >= (pd.Timestamp(CUTOFF) + pd.Timedelta(days=1))
    B["games_after_cutoff_dropped"] = int(late.sum())
    df = df[~late].reset_index(drop=True)
    B["games"] = int(len(df)); B["first_game"] = str(df.date.min()); B["last_game"] = str(df.date.max())
    B["competitions_in_file"] = int(df.tournament.nunique())

    first = df[df.map_no == 1].set_index("series")
    A = first.blue_team.reindex(df.series).to_numpy()
    df["a_blue"] = (df.blue_team.to_numpy() == A).astype(int)
    df["a_win"] = np.where(df.a_blue == 1, df.winner == 1, df.winner == 2).astype(int)
    S = df.groupby("series").agg(tournament=("tournament", "first"), split=("split", "first"), date=("date", "min"), n=("map_no", "max"),
                                 wa=("a_win", "sum"), last_a=("a_win", "last"), teamA=("blue_team", "first"), teamB=("red_team", "first"), numbered=("_num", "all"), long=("_gap", "any"),
                                 elo_a=("elo_blue_pre", "first"), elo_b=("elo_red_pre", "first"))
    S["season"] = S.date.dt.year; S["wb"] = S.n - S.wa
    S["top"] = S[["wa", "wb"]].max(1); S["bot"] = S[["wa", "wb"]].min(1)
    S["score"] = S.top.astype(str) + "-" + S.bot.astype(str)
    legal = S.score.isin(["1-0", "1-1", "2-0", "2-1", "3-0", "3-1", "3-2"])
    last_by_winner = np.where(S.wa > S.wb, S.last_a == 1, S.last_a == 0) | (S.score == "1-1")
    S["valid"] = S.numbered & legal & last_by_winner & ~S.long
    # a split played best-of-three only if its 2-1 results outnumber its 1-1 results (both zero: no evidence, not kept)
    k = [S.tournament, S.season, S.split.fillna("-")]
    n11 = (S.valid & (S.score == "1-1")).groupby(k).transform("sum"); n21 = (S.valid & (S.score == "2-1")).groupby(k).transform("sum")
    S["bo2_split"] = n11 >= n21
    fmt = pd.Series(np.nan, index=S.index)
    fmt[S.score == "1-0"] = 1; fmt[S.score == "1-1"] = 2; fmt[S.score == "2-1"] = 3; fmt[S.top == 3] = 5
    fmt[(S.score == "2-0") & ~S.bo2_split] = 3; fmt[(S.score == "2-0") & S.bo2_split & (n11 > 0)] = 2   # 2-0 in a split with no 1-1 and no 2-1 stays NaN
    S["fmt"] = fmt
    lo = S.tournament.map({k: v[0] for k, v in MAJOR_LEAGUES.items()}); hi = S.tournament.map({k: v[1] for k, v in MAJOR_LEAGUES.items()})
    first_div = ((S.season >= lo) & (S.season <= hi)).to_numpy()                 # NaN bounds compare False: not a major-region league
    miss = set(S.season[S.tournament == "EWC"]) - set(EWC_MAIN)
    if miss: raise KeyError(f"EWC main-event start date missing for season {sorted(miss)}")
    qual = ((S.tournament == "EWC") & (S.date < pd.to_datetime(S.season.map(EWC_MAIN)))).to_numpy()   # regional qualifiers
    # promotion tournament filed under a major league's code: a series without a split label, in a league-season that has
    # labelled splits, in which a team plays that appears in no labelled split of that league and season.  (Regional finals
    # and play-offs also lack a label but are between first-division teams, so they stay major.)
    lab = df[df.split.notna()]; ly = lab.date.dt.year
    fd = pd.MultiIndex.from_arrays([pd.concat([lab.tournament] * 2), pd.concat([ly] * 2), pd.concat([lab.blue_team, lab.red_team])]).unique()
    ins = lambda tm: pd.MultiIndex.from_arrays([S.tournament, S.season, tm]).isin(fd)
    promo = (S.split.isna().to_numpy() & first_div & pd.MultiIndex.from_arrays([S.tournament, S.season]).isin(pd.MultiIndex.from_arrays([lab.tournament, ly]).unique())
             & (~ins(S.teamA) | ~ins(S.teamB)))
    S["tier"] = np.where((first_div | S.tournament.isin(INTERNATIONAL).to_numpy()) & ~promo & ~qual, "major", "other")
    S["in_sample"] = S.valid & ((S.top == 3) | (S.score.isin(["2-0", "2-1"]) & ~S.bo2_split))
    # competition-seasons that contain no 1-1 series at all: every 2-0 there is certainly a Bo3 sweep (robustness subsample)
    any11 = S[S.valid].assign(b=(S.score[S.valid] == "1-1")).groupby(["tournament", "season"]).b.transform("any").reindex(S.index).fillna(False)
    S["cs_has_bo2"] = any11.to_numpy()

    # ---- exclusions, in order
    ex = []
    def step(label, mask):
        ex.append(dict(step=label, series=int(mask.sum()), games=int(S.n[mask].sum())))
    rest = pd.Series(True, index=S.index)
    step("all reconstructed series (incl. single games)", rest)
    m = rest & ~S.numbered; step("dropped: game numbers missing or not running from 1", m); rest &= ~m
    m = rest & (S.n == 1); step("dropped: single games (best-of-one)", m); rest &= ~m
    m = rest & ~legal; step("dropped: impossible scoreline", m); rest &= ~m
    m = rest & ~last_by_winner; step("dropped: last map not won by the series winner", m); rest &= ~m
    m = rest & S.long; step(f"dropped: more than {GAP_H:.0f} hours between consecutive games", m); rest &= ~m
    m = rest & (S.score == "1-1"); step("dropped: 1-1 (completed best-of-two)", m); rest &= ~m
    m = rest & S.bo2_split & S.score.isin(["2-0", "2-1"]); step("dropped: 2-0 and 2-1 in splits where 2-1 results do not outnumber 1-1 results", m); rest &= ~m
    step("sample: Bo3 and Bo5 series", rest)
    assert (rest == S.in_sample).all()
    B["exclusions"] = ex
    pd.DataFrame(ex).to_csv(os.path.join(L.OUTD, "exclusions.csv"), index=False)
    T = S[S.in_sample]
    B["promotion_series_to_minor"] = int((promo & S.in_sample).sum()); B["ewc_qualifier_series_to_minor"] = int((qual & S.in_sample).sum())
    V = S[S.valid & (S.n >= 2)]; F = V[V.bo2_split & (n11[V.index] > 0)]                    # flagged splits that contain a 1-1 series
    big = F.groupby(["tournament", "season"]).score.value_counts().unstack(fill_value=0).reindex(columns=["1-1", "2-0", "2-1"], fill_value=0).sort_values("1-1", ascending=False)
    B["format_rule"] = {"rule": "split = (competition, year, split); Bo3 iff its 2-1 results outnumber its 1-1 results",
                        "bo2_splits": int(F.groupby([F.tournament, F.season, F.split.fillna("-")]).ngroups), "bo2_competitions": int(F.tournament.nunique()),
                        "splits_with_dropped_series": int((D := V[V.bo2_split & V.score.isin(["2-0", "2-1"])]).groupby([D.tournament, D.season, D.split.fillna("-")]).ngroups),
                        "dropped_in_bo2_splits": {sc: int((F.score == sc).sum()) for sc in ("1-1", "2-0", "2-1")}, "bo5_kept_in_bo2_splits": int((F.top == 3).sum()),
                        "two_nil_dropped_no_evidence": int((V.bo2_split & (n11[V.index] == 0) & (V.score == "2-0")).sum()),
                        "stray_one_one_in_bo3_splits": int((~V.bo2_split & (V.score == "1-1")).sum()),
                        "largest_bo2_competition_seasons": {f"{t} {se}": {c: int(r[c]) for c in big.columns} for (t, se), r in big.head(20).iterrows()},
                        "two_nil_bo3": int((T.score == "2-0").sum()),
                        "two_nil_bo3_in_competition_seasons_without_bo2": int((T.score.eq("2-0") & ~T.cs_has_bo2).sum()),
                        "sample_series_in_competition_seasons_without_bo2": int((~T.cs_has_bo2).sum())}

    # ---- league table
    nm = np.where(promo[S.in_sample], T.tournament + " promotion", np.where(qual[S.in_sample], T.tournament + " qualifiers", T.tournament))
    mixed = pd.Series(T.tier.to_numpy(), index=nm).groupby(level=0).transform("nunique").to_numpy() > 1          # a league that is major in some seasons only
    nm = np.where(mixed & (T.tier == "other").to_numpy(), nm + " (minor seasons)", nm)
    lg = T.assign(tournament=nm).groupby("tournament").agg(tier=("tier", "first"), series=("n", "size"), maps=("n", "sum"), bo3=("fmt", lambda v: int((v == 3).sum())), bo5=("fmt", lambda v: int((v == 5).sum())),
                                     informative=("score", lambda v: int(v.isin(["2-1", "3-1", "3-2"]).sum())), first_season=("season", "min"), last_season=("season", "max"),
                                     seasons=("season", "nunique")).sort_values(["tier", "series"], ascending=[True, False])
    lg["transitions"] = lg.maps - lg.series
    lg.to_csv(os.path.join(L.TABD, "leagues.csv"))
    B["leagues"] = dict(n_all=int(T.tournament.nunique()), n_major=int(T.tournament[T.tier == "major"].nunique()), n_other=int(T.tournament[T.tier == "other"].nunique()), n_both=int((T.groupby("tournament").tier.nunique() > 1).sum()),   # a code can hold both tiers (seasons, promotion, qualifiers)
                        n_competitions_without_any_bo3_bo5=int(B["competitions_in_file"] - T.tournament.nunique()),   # lg has a second row for a league's promotion tournament
                        major={t: int(r.series) for t, r in lg[lg.tier == "major"].iterrows()},
                        largest_other={t: int(r.series) for t, r in lg[lg.tier == "other"].head(12).iterrows()})

    # ---- draft: champion repeats inside a series (own = a team re-picks its own champion; cross = any champion is picked twice)
    df["blue_ch"] = df[[f"ch_blue_{r}" for r in L.ROLES]].values.tolist(); df["red_ch"] = df[[f"ch_red_{r}" for r in L.ROLES]].values.tolist()
    own = {}; cross = {}
    for s, gdf in df[df.series.isin(S.index[S.n >= 2])].groupby("series", sort=False):
        seen = {}; allc = set(); o = c = False
        for bt, rt, bc, rc in zip(gdf.blue_team, gdf.red_team, gdf.blue_ch, gdf.red_ch):
            bc, rc = set(bc), set(rc)
            if bc & seen.get(bt, set()) or rc & seen.get(rt, set()): o = True
            if (bc | rc) & allc: c = True
            seen.setdefault(bt, set()).update(bc); seen.setdefault(rt, set()).update(rc); allc |= bc | rc
        own[s] = o; cross[s] = c
    S["own_rep"] = pd.Series(own).reindex(S.index); S["cross_rep"] = pd.Series(cross).reindex(S.index)

    # ---- write (every valid multi-map series, with the flag `in_sample`; the analysis reads in_sample == True)
    keep = S.index[S.valid & (S.n >= 2)]
    P = df[df.series.isin(keep)].merge(S[["season", "n", "score", "fmt", "bo2_split", "tier", "in_sample", "cs_has_bo2", "teamA", "teamB", "elo_a", "elo_b", "own_rep", "cross_rep"]],
                                      left_on="series", right_index=True)
    P["a_first_pick"] = np.where(P.blue_first_pick.isna(), np.nan, np.where(P.a_blue == 1, P.blue_first_pick, 1 - P.blue_first_pick))
    P["elo_diff"] = P.elo_a - P.elo_b
    P = P[["series", "tournament", "split", "season", "date", "map_no", "n", "game_id", "blue_team", "red_team", "winner", "teamA", "teamB", "a_blue", "a_win",
           "a_first_pick", "elo_a", "elo_b", "elo_diff", "score", "fmt", "bo2_split", "tier", "in_sample", "cs_has_bo2", "own_rep", "cross_rep"]].sort_values(["series", "map_no"]).reset_index(drop=True)
    P.to_parquet(L.PANEL + ".tmp", index=False); os.replace(L.PANEL + ".tmp", L.PANEL)

    B["sample"] = dict(series=int(len(T)), maps=int(T.n.sum()), transitions=int((T.n - 1).sum()), bo3=int((T.fmt == 3).sum()), bo5=int((T.fmt == 5).sum()),
                     scorelines={k: int(v) for k, v in T.score.value_counts().sort_index().items()},
                     first_series=str(T.date.min()), last_series=str(T.date.max()), competitions=int(T.tournament.nunique()),
                     teams=int(len(set(T.teamA) | set(T.teamB))))
    B["multi_map_valid_series"] = int(len(keep))
    # the last World Championship series in the data (to check that the final is in)
    w = S[(S.tournament == "WLDs") & (S.season == SEASON_MAX) & S.valid].sort_values("date")
    if len(w):
        r = w.iloc[-1]; B["last_worlds_series"] = dict(date=str(r.date), teams=f"{r.teamA} v {r.teamB}", score=r.score, n_bo5_last_14_days=int(((w.fmt == 5) & (w.date >= w.date.max() - pd.Timedelta(days=14))).sum()))

    # ---- check against the true match, where the game id carries it (ids of the form <match>-<game>: the Chinese leagues)
    CN = df[df.game_id.str.match(r"^\d+-")].assign(mid=lambda d: d.game_id.str.extract(r"^(\d+)-")[0])
    CN["msz"] = CN.groupby("mid").game_id.transform("size")
    K = CN[CN.series.isin(keep)]
    exact = (K.groupby("series").mid.transform("nunique") == 1) & (K.groupby("series").game_id.transform("size") == K.msz)
    B["validation_against_match_id"] = dict(games=int(len(CN)), matches_multi_game=int(CN[CN.msz > 1].mid.nunique()), series_kept=int(K.series.nunique()),
                                            series_exact=int(K[exact].series.nunique()), share=float(K[exact].series.nunique() / K.series.nunique()))
    gap = df[df.series.isin(keep)].groupby("series").date.diff().dt.total_seconds() / 3600
    B["gaps_inside_series"] = dict(n=int(gap.notna().sum()), over_4h=int((gap > 4).sum()), max_h=float(gap.max()))
    L.merge_results("build", B)
    print(json.dumps({k: v for k, v in B.items() if k not in ("leagues",)}, indent=1, default=float))
    print("\n================================================================")
    print(f" DATA: last game in file {B['file_last_game']}  |  cutoff {CUTOFF}  |  last game used {B['last_game']}")
    print(f" SAMPLE: {B['sample']['series']:,} series, {B['sample']['maps']:,} maps, {B['sample']['transitions']:,} transitions, {B['sample']['competitions']} competitions")
    if "last_worlds_series" in B: print(f" last Worlds {SEASON_MAX} series in data: {B['last_worlds_series']}")
    print("================================================================")


if __name__ == "__main__":
    os.makedirs(L.TABD, exist_ok=True)
    sys.exit(main())
