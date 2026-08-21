"""Historical model fitting.

Instead of hand-picked weights, fit a logistic regression on every past
NBA season: features are each team's regular-season profile, the label is
whether that team won the championship. The fitted model then scores the
current season.

Live mode pulls every season through nba_api (from 1996-97, the earliest
season with advanced stats). Offline, a bundled SYNTHETIC demo history is
used so the pipeline always runs — clearly labeled, not real records.
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FEATURES = ["win_pct", "net_rating", "star_share"]


def fetch_all_seasons(start_year: int = 1996, end_year: int = 2025) -> pd.DataFrame:
    """Pull every season's team stats + champion labels via nba_api.
    Only works with internet + nba_api installed."""
    from nba_api.stats.endpoints import leaguedashteamstats

    rows = []
    for y in range(start_year, end_year):
        season = f"{y}-{str(y+1)[-2:]}"
        adv = leaguedashteamstats.LeagueDashTeamStats(
            season=season, measure_type_detailed_defense="Advanced"
        ).get_data_frames()[0]
        base = leaguedashteamstats.LeagueDashTeamStats(season=season).get_data_frames()[0]
        df = adv[["TEAM_NAME", "W", "L", "NET_RATING"]].copy()
        df.columns = ["team", "w", "l", "net_rating"]
        # star_share: top scorer's points as share of team points
        df["star_share"] = _star_share(base)
        df["season"] = season
        rows.append(df)
    hist = pd.concat(rows, ignore_index=True)
    champs = _champions()
    hist["champion"] = hist.apply(
        lambda r: int(champs.get(r["season"], "") == r["team"]), axis=1
    )
    hist["win_pct"] = hist["w"] / (hist["w"] + hist["l"])
    return hist


def _star_share(base_df: pd.DataFrame) -> float:
    # placeholder when player breakdown isn't fetched per team; league-avg constant
    return 0.22


def _champions() -> dict:
    """Season -> champion mapping, loaded from data/champions.csv so it's
    editable and auditable rather than hard-coded."""
    df = pd.read_csv(DATA_DIR / "champions.csv")
    return dict(zip(df["season"], df["team"]))


def load_history() -> pd.DataFrame:
    """Live history if possible, else bundled synthetic demo history."""
    try:
        return fetch_all_seasons()
    except Exception:
        df = pd.read_csv(DATA_DIR / "sample_history.csv")
        df["win_pct"] = df["w"] / (df["w"] + df["l"])
        return df


def fit_model(history: pd.DataFrame):
    """Logistic regression: team season profile -> champion (0/1).
    Returns (model, scaler_stats) or None if sklearn unavailable."""
    try:
        from sklearn.linear_model import LogisticRegression
    except Exception:
        return None

    X = history[FEATURES].values.astype(float)
    y = history["champion"].values.astype(int)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    Xs = (X - mu) / sd
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(Xs, y)
    return model, (mu, sd)


def score_current(model_pack, teams: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Apply the fitted model to the current season -> finals probabilities."""
    t = teams.copy()
    t["win_pct"] = t["w"] / (t["w"] + t["l"])
    # star_share for current season from player table
    shares = []
    for _, r in t.iterrows():
        team_players = players[players["team"].apply(lambda a: a.upper() in r["team"].upper() or r["team"].upper()[:3] == a.upper()[:3])]
        if len(team_players):
            shares.append(team_players["pts"].max() / max(team_players["pts"].sum(), 1e-9))
        else:
            shares.append(0.22)
    t["star_share"] = shares

    model, (mu, sd) = model_pack
    X = t[FEATURES].values.astype(float)
    Xs = (X - mu) / sd
    # log-odds -> softmax keeps the model's learned separation between teams,
    # where normalizing saturated probabilities would flatten it
    logits = model.decision_function(Xs)
    z = np.exp(logits - logits.max())
    t["finals_prob"] = z / z.sum()
    return t.sort_values("finals_prob", ascending=False).reset_index(drop=True)
