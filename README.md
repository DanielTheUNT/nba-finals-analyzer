# NBA Finals Analyzer

Predicts which NBA team is most likely to win the Finals and projects the
leading scorer on every team.

- **Finals prediction** — a logistic regression **fit on every past NBA
  season**: each team-season's profile (win%, net rating, star scoring
  share) is a training row, labeled by whether that team won the title.
  The fitted model scores the current season, and log-odds go through a
  softmax to become league-wide probabilities.
- **Scorer projection** — **current-season averages** per player,
  adjusted for context: a traded-away teammate bumps remaining scorers'
  usage (+4%), an arriving star compresses existing scorers' shots
  (−5%). Top adjusted PPG per team is the projected leader, with the
  margin to the runner-up as a confidence signal.

## Data

| Mode | Current season | Historical training |
|---|---|---|
| Live (`nba_api` + internet) | Real season averages | All seasons since 1996-97 |
| Offline fallback | Bundled sample CSV (fictional players) | Bundled synthetic demo seasons |

Champions are mapped in `data/champions.csv` (real, editable). The
offline demo history is **synthetic and clearly labeled** — it exists so
the pipeline always runs; numbers it produces are illustrative only.
Trades live in `data/trades.csv` and are applied at runtime.

## Run it

```
pip install -r requirements.txt
python main.py
```

If scikit-learn is missing, the app falls back to a transparent weighted
heuristic (35% win%, 30% net rating, 20% star power, 15% form).

## Structure

```
analyzer/data.py      # current-season loaders (nba_api or CSV fallback)
analyzer/history.py   # all-seasons fetch, logistic regression fit, scoring
analyzer/metrics.py   # heuristic fallback + trade adjustments
main.py               # prints the full report
data/                 # champions map, trades, sample/demo data
```

## Honest limitations

Injuries aren't modeled, playoff matchups aren't simulated, and the
historical star-share feature uses a league-average constant in live
fetch mode (per-team breakdown is a listed next step). Champion labels
currently cover 2014-15 onward — extend `data/champions.csv` for deeper
history.
