[NBA-SOURCE-README.md](https://github.com/user-attachments/files/31342078/NBA-SOURCE-README.md)
# NBA Prop Analyzer

An interactive prop research tool for the 2025–26 NBA season. Search any player
across all 30 teams, set a stat line, and get hit rates, home/away splits, edge
detection against the book line, and a full game log.

**Live site:** https://DanielTheUNT.github.io/nba-finals-analyzer-web/

## What it does

- **Player search** — type-ahead search across every NBA roster. Search by name
  or by team code (e.g. `LAL`, `POR`) to pull up a full roster.
- **Hit rates** — percentage of games clearing the line across Last 5, Last 10,
  full season, and home/away splits, each with sample size and average.
- **Edge detection** — compares the player's season average to the posted line
  and flags an OVER edge, UNDER edge, or no edge.
- **Verdict** — a PASS / LEAN OVER / LEAN UNDER call based on whether season and
  recent-form hit rates agree.
- **Game log** — 30 games with opponent, venue, minutes, the stat value, and a
  HIT / MISS result per game.
- **Opponent filter** — narrow every split to games against one team.
- Distribution summary (high / median / low) and a team injury panel.

## Data

Player names, teams, and season scoring averages reflect the 2025–26 NBA season.
**Game-by-game logs are simulated** — generated from each player's real season
averages using a seeded normal distribution with a small home-court adjustment,
so a given player's log stays consistent across page loads.

This means the splits and hit rates are statistically plausible but are not real
box scores. The distinction is stated on the page itself. To use real game logs,
swap the `gameLog()` function for a call to a stats API such as
[`nba_api`](https://github.com/swar/nba_api).

## Tech

Single-file vanilla JavaScript — no build step, no dependencies, no backend.
Runs entirely client-side, which is what lets it host as a static site on
GitHub Pages.

## Project structure

```
index.html    # entire app: UI, player database, analysis engine, styling
```

## Note

Built as a portfolio project for exploring sports data and statistical
presentation. **Not betting advice.**
