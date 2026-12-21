"""Stage 8 of 12 (ratios) - richer pre-game inputs for the machine-learning models of boosting.py: the 28 win-ratio features of
Hitar-Garcia, Moran-Fernandez and Bolon-Canedo (2023, IEEE Trans. Games 15(2), Section V-B, features 1-4 and 6-8; their
selection dropped the ten champion-in-role features), built on the match records of build.py (data/oe_games.parquet).
   role     (10)  win ratio of each player in the role played
   champ    (10)  win ratio of each player on the champion picked
   coop_pl   (2)  sum over the 10 pairs of team-mates of the pair's win ratio when playing together
   vs_pl     (1)  sum over the 25 pairs (own player, opposing player) of the own player's win ratio against that opponent
   coop_ch   (2)  as coop_pl, for the champions of a team
   vs_ch     (1)  as vs_pl, for the champions
   side      (2)  win ratio of each team on the side it plays
A ratio is wins / games, and 0.5 for a combination not yet seen (their rule).  Two departures from the paper, both needed
here: (1) the ratios use only games played BEFORE THE FIRST GAME OF THE SERIES (the paper takes them from a random
training split), so that they are known when the series starts and no result of the series enters them; (2) the
features are stored for team A and team B of the panel (A = blue in game 1); stacking.py lays them out blue/red again.
Players are identified by name (the file has no player id).  A missing player or champion counts as never seen.
-> data/win_ratios.parquet, one row per panel game, keyed by game_id.      Run: python ratios.py   (after build.py)
"""
import os
from collections import Counter
from itertools import combinations, product
import numpy as np, pandas as pd
from rich.console import Console
import lib as L

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUT, ROLES = L.RATIOS, L.ROLES
UNSEEN = 0.5                               # ratio of a combination with no earlier game (Hitar-Garcia et al., Section V-B)
COLS = ([f"{t}_{k}_{r}" for k in ("role", "champ") for t in "ab" for r in ROLES]
        + ["a_coop_pl", "b_coop_pl", "vs_pl", "a_coop_ch", "b_coop_ch", "vs_ch", "a_side", "b_side"])


def features(G, P, train=None, live=False):  # Time: O(games), Space: O(distinct combinations)
    """G: every game (date, blue_team, red_team, winner, players pl_<side>_<role>, champions ch_<side>_<role>);
    P: panel games (game_id, series, a_blue).  Returns the 28 features of each panel game, frozen at its series start.
    train: a set of game ids; the ratios are then counted once over those games, whenever they were played, and read off
    for every panel game (the random-split protocol of the paper, used by stacking.py to measure what that split leaks).
    live: the ratios of a game count every game that started before it, the earlier games of its own series included."""
    miss = {"game_id", "series", "a_blue"} - set(P.columns)
    if miss: raise KeyError(f"panel missing {miss}")
    G = G.sort_values(["date", "game_id"]).reset_index(drop=True)
    P = P.merge(G, on="game_id", validate="1:1")                               # 1:1: every panel game is one source game
    P["start"] = P.date if live else P.groupby("series").date.transform("min")  # ratios are read off before this time
    P = P.sort_values(["start", "series", "date"]).reset_index(drop=True)
    W, N = Counter(), Counter()                                                # wins and games of each combination, keyed by kind (0 if unseen)
    ratio = lambda k: W[k] / N[k] if N[k] else UNSEEN
    pairs = lambda v: [tuple(sorted(q)) for q in combinations(v, 2) if None not in q]   # unordered pairs of known names
    side = lambda r, s: ([getattr(r, f"pl_{s}_{x}") for x in ROLES], [getattr(r, f"ch_{s}_{x}") for x in ROLES])

    def add(r):                                                                # one finished game into the counts
        for s, o, team in (("blue", "red", r.blue_team), ("red", "blue", r.red_team)):
            (pl, ch), (opl, och), w = side(r, s), side(r, o), int(r.winner == (1 if s == "blue" else 2))
            keys = [("side", team, s)] + [("role", p, x) for p, x in zip(pl, ROLES)] + [("champ", p, c) for p, c in zip(pl, ch)]
            keys += [("coop_pl", *q) for q in pairs(pl)] + [("coop_ch", *q) for q in pairs(ch)]
            keys += [("vs_pl", p, q) for p, q in product(pl, opl)] + [("vs_ch", c, d) for c, d in product(ch, och)]
            for k in keys:
                if None in k: continue                                         # a missing name is never counted
                N[k] += 1; W[k] += w

    def row(r):                                                                # the features of one panel game from the current counts
        out = {}
        for t, s in (("a", "blue" if r.a_blue else "red"), ("b", "red" if r.a_blue else "blue")):
            pl, ch = side(r, s); team = r.blue_team if s == "blue" else r.red_team
            out |= {f"{t}_role_{x}": ratio(("role", p, x)) for p, x in zip(pl, ROLES)}
            out |= {f"{t}_champ_{x}": ratio(("champ", p, c)) for p, c, x in zip(pl, ch, ROLES)}
            out[f"{t}_coop_pl"] = sum(ratio(("coop_pl", *q)) for q in pairs(pl)) + UNSEEN * (10 - len(pairs(pl)))
            out[f"{t}_coop_ch"] = sum(ratio(("coop_ch", *q)) for q in pairs(ch)) + UNSEEN * (10 - len(pairs(ch)))
            out[f"{t}_side"] = ratio(("side", team, s))
            if t == "a": apl, ach = pl, ch
        out["vs_pl"] = sum(ratio(("vs_pl", p, q)) for p, q in product(apl, pl))  # pl, ch are now team B's
        out["vs_ch"] = sum(ratio(("vs_ch", c, d)) for c, d in product(ach, ch))
        return out

    rows, g, it = [], 0, list(G.itertuples(index=False))
    if train is not None:
        for r in it:
            if r.game_id in train: add(r)
    for r in P.itertuples(index=False):
        while train is None and g < len(it) and it[g].date < r.start: add(it[g]); g += 1   # strictly earlier than the series
        rows.append(row(r))
    return pd.concat([P[["game_id"]], pd.DataFrame(rows)[COLS]], axis=1)


def source(keep):
    """The match records as build.py reads them: games with teams and a winner, duplicate records dropped.
    Of two records of one game, the one whose id is in keep (the panel's ids) stays, as build.py chose it."""
    pc, cc = ([f"{k}_{s}_{r}" for s in ("blue", "red") for r in ROLES] for k in ("pl", "ch"))
    df = pd.read_parquet(L.GAMES, columns=["tournament", "game_id", "date", "blue_team", "red_team", "winner", *pc, *cc])
    df = df[~df[["blue_team", "red_team", "winner"]].isna().any(axis=1)]
    df = df.assign(_o=~df.game_id.isin(keep)).sort_values(["date", "_o", "game_id"])
    if not df.winner.isin([1, 2]).all(): raise ValueError("winner must be 1 (blue) or 2 (red)")
    df = df[~df.duplicated(["tournament", "date", *cc], keep="first")]      # build.py: one game = one competition, time and draft
    names = [*pc, *cc]; df[names] = df[names].astype(object).where(df[names].notna(), None)
    return df.drop(columns=["tournament", "_o"]).reset_index(drop=True)


def main():
    con = Console(); P = pd.read_parquet(L.PANEL, columns=["game_id", "series", "a_blue"]); G = source(set(P.game_id))
    lost = ~P.game_id.isin(G.game_id)
    if lost.any(): raise ValueError(f"{int(lost.sum())} panel games are not in the match records: rerun build.py")
    F = features(G, P)
    if len(F) != len(P) or F[COLS].isna().any().any(): raise ValueError("features incomplete")
    F.to_parquet(OUT, index=False)
    con.print(f"[ratios] {len(F):,} panel games, {len(COLS)} features from {len(G):,} source games -> {OUT}")
    con.print(F[COLS].describe().T[["mean", "std", "min", "max"]].round(3))


if __name__ == "__main__":
    main()
