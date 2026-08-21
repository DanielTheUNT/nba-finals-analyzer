"""NBA Finals Analyzer — run: python main.py

1. Finals probability: logistic regression fit on ALL past seasons
   (falls back to a weighted heuristic if scikit-learn is unavailable)
2. Leading scorer per team: CURRENT season averages, adjusted for
   teammates and trades
"""

from analyzer import data, metrics, history


def main():
    players = data.load_player_stats()
    teams = data.load_team_stats()
    trades = data.load_trades()

    if players["source"].iloc[0] == "sample":
        print("NOTE: nba_api unavailable -> bundled SAMPLE current-season data (fictional).")
    hist = history.load_history()
    hist_kind = "live nba_api history" if "DEMO" not in str(hist["season"].iloc[0]) else "SYNTHETIC demo history"
    print(f"Finals model training data: {hist_kind} "
          f"({hist['season'].nunique()} seasons, {len(hist)} team-seasons)\n")

    model_pack = history.fit_model(hist)

    print("=" * 62)
    print("FINALS WIN PROBABILITY")
    if model_pack:
        print("(logistic regression fit on all seasons: win%, net rating, star share)")
        print("=" * 62)
        probs = history.score_current(model_pack, teams, players)
        for _, r in probs.iterrows():
            bar = "#" * int(r["finals_prob"] * 60)
            print(f"{r['team']:<26} {r['w']:>2}-{r['l']:<2} net {r['net_rating']:>5.1f}  "
                  f"{r['finals_prob']*100:5.1f}%  {bar}")
    else:
        print("(scikit-learn missing -> weighted heuristic fallback)")
        print("=" * 62)
        strength = metrics.team_strength(teams, players)
        probs = metrics.finals_probabilities(strength)
        for _, r in probs.iterrows():
            bar = "#" * int(r["finals_prob"] * 60)
            print(f"{r['team']:<26} {r['w']:>2}-{r['l']:<2} net {r['net_rating']:>5.1f}  "
                  f"{r['finals_prob']*100:5.1f}%  {bar}")

    adjusted = metrics.trade_adjustments(players, trades)
    leaders = metrics.top_scorer_per_team(adjusted)

    print()
    print("=" * 62)
    print("PROJECTED LEADING SCORER PER TEAM")
    print("(current-season averages, trade/teammate adjusted)")
    print("=" * 62)
    for _, r in leaders.iterrows():
        print(f"{r['team']:<5} {r['projected_leader']:<18} {r['proj_ppg']:>5.1f} ppg   "
              f"(next: {r['runner_up']}, +{r['lead_margin']})")

    if len(trades):
        print("\nTrades factored in:")
        for _, t in trades.iterrows():
            print(f"  - {t['player']}: {t['from_team']} -> {t['to_team']} ({t['date']})")


if __name__ == "__main__":
    main()
