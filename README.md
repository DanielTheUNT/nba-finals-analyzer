# NBA Finals Analyzer

A Flask web application that models NBA championship probability and projects
each team's leading scorer, built on 2025–26 regular-season data.

## Live demo

A static render of this app is hosted on GitHub Pages:
**https://DanielTheUNT.github.io/nba-finals-analyzer-web/**

(GitHub Pages serves static files only, so the live link is the Flask app's
rendered output. Run the steps below to use the live Flask server locally.)

## Features

- **Championship probability** — each team is scored on winning percentage,
  net rating, and scoring balance, then normalized across the league with a
  softmax.
- **Projected leading scorer** — ranks each roster by season points per game,
  with the margin over the second option as a confidence signal.
- Clean, server-rendered tables via Jinja2 templates.

## Run it

```
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000

## Project structure

```
app.py               # Flask app + model (probability, scorer projection)
templates/index.html # Jinja2 template
static/style.css     # styling
data/teams.csv       # 2025-26 team records + net ratings
data/players.csv     # 2025-26 player scoring averages
```

## Data

Team records, net ratings, and player scoring averages reflect the 2025–26
NBA regular season. To update, edit the CSVs in `data/` — the app recomputes
on the next request.

## Note

This is a heuristic model for exploration and learning, not betting advice.
Injuries and playoff matchups are not modeled.
