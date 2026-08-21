"""Team strength + player scoring projections.

The model is a transparent weighted heuristic, not a black box:

  team_score = 0.35*win_pct + 0.30*net_rating(scaled) + 0.20*star_power
             + 0.15*recent_form_or_baseline

Finals probability = softmax(team_score) over all teams.

Top-scorer projection per team = season PPG adjusted for:
  - teammate overlap (more high-usage teammates -> fewer shots each)
  - trades (arrivals compress usage, departures free it up)
"""

import numpy as np
import pandas as pd


def team_strength(teams: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    t = teams.copy()
    t["win_pct"] = t["w"] / (t["w"] + t["l"])

    # scale net rating into 0..1
    nr = t["net_rating"]
    t["net_scaled"] = (nr - nr.min()) / (nr.max() - nr.min() + 1e-9)

    # star power: sum of top-2 scorers' PPG per team, scaled 0..1
    top2 = (
        players.sort_values("pts", ascending=False)
        .groupby("team")["pts"]
        .apply(lambda s: s.head(2).sum())
    )
    team_key = t["team"].str.upper().str[:3] if t["team"].str.len().max() > 3 else t["team"]
    # map by abbreviation when team names are full names
    abbr_map = {name: name for name in top2.index}
    t["star_raw"] = t.apply(lambda r: _match_star(r["team"], top2), axis=1)
    sr = t["star_raw"].fillna(top2.mean())
    t["star_scaled"] = (sr - sr.min()) / (sr.max() - sr.min() + 1e-9)

    t["score"] = (
        0.35 * t["win_pct"]
        + 0.30 * t["net_scaled"]
        + 0.20 * t["star_scaled"]
        + 0.15 * t["win_pct"]  # proxy for form when game logs unavailable
    )
    return t.sort_values("score", ascending=False).reset_index(drop=True)


def _match_star(team_name: str, top2: pd.Series):
    """Match full team name to player-table team abbreviation."""
    up = team_name.upper()
    for abbr in top2.index:
        if abbr.upper() in up or up[:3] == abbr.upper()[:3]:
            return top2[abbr]
    return np.nan


def finals_probabilities(strength: pd.DataFrame, temperature: float = 12.0) -> pd.DataFrame:
    s = strength.copy()
    z = s["score"] * temperature
    z = z - z.max()
    p = np.exp(z)
    s["finals_prob"] = p / p.sum()
    return s[["team", "w", "l", "net_rating", "score", "finals_prob"]]


def trade_adjustments(players: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Adjust PPG expectations for roster moves.

    Departure from team T: remaining top scorers on T get +4% usage bump.
    Arrival to team T: existing top scorers on T get -5% (shots shared).
    """
    p = players.copy()
    p["adj_pts"] = p["pts"].astype(float)

    for _, tr in trades.iterrows():
        frm, to, player = tr["from_team"], tr["to_team"], tr["player"]
        # move the player
        p.loc[p["player"] == player, "team"] = to
        # departure bump on old team
        mask_from = (p["team"] == frm) & (p["player"] != player)
        top_from = p[mask_from].nlargest(3, "adj_pts").index
        p.loc[top_from, "adj_pts"] *= 1.04
        # arrival compression on new team
        mask_to = (p["team"] == to) & (p["player"] != player)
        top_to = p[mask_to].nlargest(3, "adj_pts").index
        p.loc[top_to, "adj_pts"] *= 0.95

    return p


def top_scorer_per_team(players: pd.DataFrame) -> pd.DataFrame:
    """Most likely leading scorer on each team after adjustments,
    with a simple confidence: gap to the #2 scorer."""
    rows = []
    for team, grp in players.groupby("team"):
        g = grp.sort_values("adj_pts", ascending=False)
        lead = g.iloc[0]
        second = g.iloc[1] if len(g) > 1 else None
        gap = lead["adj_pts"] - (second["adj_pts"] if second is not None else 0)
        rows.append(
            {
                "team": team,
                "projected_leader": lead["player"],
                "proj_ppg": round(float(lead["adj_pts"]), 1),
                "runner_up": second["player"] if second is not None else "-",
                "lead_margin": round(float(gap), 1),
            }
        )
    return pd.DataFrame(rows).sort_values("proj_ppg", ascending=False).reset_index(drop=True)
