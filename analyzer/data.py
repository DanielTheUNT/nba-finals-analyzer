"""Data loading.

Tries to pull live season data with `nba_api` (pip install nba_api).
If that fails (no internet, package missing), falls back to the bundled
sample CSVs in data/ so the app always runs.
"""

from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_player_stats(season: str = "2025-26") -> pd.DataFrame:
    """Per-player season averages: PTS, REB, AST, MIN, GP, TEAM."""
    try:
        from nba_api.stats.endpoints import leaguedashplayerstats

        raw = leaguedashplayerstats.LeagueDashPlayerStats(
            season=season, per_mode_detailed="PerGame"
        ).get_data_frames()[0]
        df = raw[
            ["PLAYER_NAME", "TEAM_ABBREVIATION", "GP", "MIN", "PTS", "REB", "AST", "USG_PCT"]
            if "USG_PCT" in raw.columns
            else ["PLAYER_NAME", "TEAM_ABBREVIATION", "GP", "MIN", "PTS", "REB", "AST"]
        ].copy()
        df.columns = [c.lower() for c in df.columns]
        df = df.rename(columns={"player_name": "player", "team_abbreviation": "team"})
        df["source"] = "nba_api"
        return df
    except Exception:
        df = pd.read_csv(DATA_DIR / "sample_players.csv")
        df["source"] = "sample"
        return df


def load_team_stats(season: str = "2025-26") -> pd.DataFrame:
    """Per-team season profile: wins, losses, off/def rating, net rating."""
    try:
        from nba_api.stats.endpoints import leaguedashteamstats

        raw = leaguedashteamstats.LeagueDashTeamStats(
            season=season, measure_type_detailed_defense="Advanced"
        ).get_data_frames()[0]
        df = raw[["TEAM_NAME", "W", "L", "OFF_RATING", "DEF_RATING", "NET_RATING"]].copy()
        df.columns = ["team", "w", "l", "off_rating", "def_rating", "net_rating"]
        df["source"] = "nba_api"
        return df
    except Exception:
        df = pd.read_csv(DATA_DIR / "sample_teams.csv")
        df["source"] = "sample"
        return df


def load_trades() -> pd.DataFrame:
    """Mid-season roster moves. Each row shifts usage/scoring expectations:
    a star arriving raises a team's ceiling; a departure redistributes shots
    to remaining players (modeled in metrics.trade_adjustments)."""
    return pd.read_csv(DATA_DIR / "trades.csv")
