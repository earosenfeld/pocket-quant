# inst_score mechanism study (research only, no default changes)

A follow-up to the 2026-06-11 look-ahead audit: once the institutional-flow signal
(`inst_score`) was being measured honestly (signals lagged ≥1 day, true SEC
filing-date visibility, full turnover costs), three descriptive questions were run
against it. None license a default change on their own — see "Actionable?" below.

Universe: the same 29-ticker research universe used across this repo's
protocol-gated experiments. Method: every trading day where a ticker's combined
`inst_score` crosses the production BUY threshold counts as a "BUY-gate crossing";
entry is the next trading day; forward returns are compared against an
unconditional baseline over the same universe (not a market-wide average).

## Q1 — Does the edge decay with filing age?

No. Bucketing ~30k crossings by calendar days since the freshest contributing
filing's true visibility date, the *freshest* bucket (0–5 days old) has the worst
or near-worst forward excess return at every horizon (5d/20d/60d), while the
31–45 and >45-day buckets carry the strongest 20d/60d excess. This contradicts the
naive "hot filing → hot signal" assumption behind the existing 90-day decay
window — there's no evidence for tightening that window.

## Q2 — NEW positions vs. INCREASED positions

Decomposing crossings by the direction of the freshest contributing filing event:
**INCREASED** (an existing holder adding to a position) carries the strongest
60-day excess return, meaningfully ahead of **NEW** (a first-time position),
which has a smaller edge that decays faster. **HELD** (an unchanged filing
keeping an old score alive) is the one clearly negative-edge bucket. Plausible
story: the market prices in the legible "new name on the filing" signal faster
than "an existing holder is doubling down," leaving the latter underpriced for
longer — but this is a descriptive split, not a validated lever.

## Q3 — BUY threshold sensitivity

Swept the global `inst_score` BUY threshold (0.02–0.05) through the mandatory
5-gate promotion protocol (deflated Sharpe at the family's honest cumulative
`n_trials`, walk-forward confirmation, MaxDD/Sharpe floors). Result: tightening
the threshold produces a small, monotonic improvement in 30-year excess Sharpe
and deflated-Sharpe z-score, but **none of the 6 tested values clears the
protocol** — every one fails the deflated-Sharpe gate at the family's honest
trial count. This extends an earlier finding (per-ticker threshold overrides all
failed the same protocol) to the global threshold: threshold-tuning on this
signal appears exhausted as a source of edge at the current sample size.

## Actionable?

No config or default changed as a result of this study. Q1/Q2 are interesting,
safe-to-share research findings — they motivate (but do not by themselves
justify) two untested follow-up hypotheses: an INCREASED-only vs. NEW-only BUY
variant, and a shortened signal-decay window. Either would need to clear the
full 5-gate protocol before touching a default, per this repo's promotion rules.
