"""NBA Finals Analyzer — Flask application.

Serves a champion-probability model and per-team scoring projections
built on 2025-26 regular-season data.

Run locally:
    pip install -r requirements.txt
    python app.py
    # open http://127.0.0.1:5000
"""

import csv
import math
from pathlib import Path
from flask import Flask, render_template

app = Flask(__name__)
DATA = Path(__file__).parent / "data"


def load_teams():
    with open(DATA / "teams.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["w"], r["l"], r["net_rating"] = int(r["w"]), int(r["l"]), float(r["net_rating"])
        r["win_pct"] = r["w"] / (r["w"] + r["l"])
    return rows


def load_players():
    with open(DATA / "players.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["ppg"] = float(r["ppg"])
    return rows


def star_share(abbr, players):
    tp = [p for p in players if p["team"] == abbr]
    total = sum(p["ppg"] for p in tp) or 1
    top = max((p["ppg"] for p in tp), default=0)
    return top / total


def finals_probabilities(teams, players):
    """Weighted champion-profile score -> softmax over the field.

    Features that past champions share: winning percentage, net rating,
    and a balanced (not over-concentrated) scoring distribution.
    """
    nets = [t["net_rating"] for t in teams]
    nmin, nmax = min(nets), max(nets)
    shares = [star_share(t["abbr"], players) for t in teams]
    smin, smax = min(shares), max(shares)

    def nscale(x): return (x - nmin) / (nmax - nmin + 1e-9)
    def sscale(x): return (x - smin) / (smax - smin + 1e-9)

    scored = []
    for t, sh in zip(teams, shares):
        score = 0.45 * t["win_pct"] + 0.40 * nscale(t["net_rating"]) + 0.15 * sscale(sh)
        scored.append({**t, "score": score, "star_share": sh})

    T = 9.0
    mx = max(s["score"] * T for s in scored)
    exps = [math.exp(s["score"] * T - mx) for s in scored]
    tot = sum(exps)
    for s, e in zip(scored, exps):
        s["prob"] = e / tot
    return sorted(scored, key=lambda s: s["prob"], reverse=True)


def leading_scorers(teams, players):
    out = []
    name_by_abbr = {t["abbr"]: t["team"] for t in teams}
    for t in teams:
        tp = sorted([p for p in players if p["team"] == t["abbr"]],
                    key=lambda p: p["ppg"], reverse=True)
        if not tp:
            continue
        lead = tp[0]
        nxt = tp[1] if len(tp) > 1 else None
        out.append({
            "team": name_by_abbr[t["abbr"]],
            "abbr": t["abbr"],
            "leader": lead["player"],
            "ppg": lead["ppg"],
            "runner_up": nxt["player"] if nxt else "—",
            "margin": round(lead["ppg"] - nxt["ppg"], 1) if nxt else lead["ppg"],
        })
    return sorted(out, key=lambda x: x["ppg"], reverse=True)


@app.route("/")
def index():
    teams = load_teams()
    players = load_players()
    probs = finals_probabilities(teams, players)
    scorers = leading_scorers(teams, players)
    return render_template("index.html", probs=probs, scorers=scorers,
                           max_prob=probs[0]["prob"])


if __name__ == "__main__":
    app.run(debug=True)
