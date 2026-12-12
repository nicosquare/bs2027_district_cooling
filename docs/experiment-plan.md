# Experiment plan (DRAFT, for approval)

The paper reports only results from this plan. Runs made before it are
pilot runs: they debugged the simulator and set the ranges below, and are
not reported as findings.

## Rules

1. **Frozen code.** Final runs start only after the OEL and study code are
   merged. Each results folder records the OEL and study commit hashes. A
   code change after that means rerunning every affected experiment.
2. **Plan before runs.** Every case, seed and range below goes into
   `configs/scenarios.toml` before any final run (spec: "Seeds and scenario
   files are written before any policy runs").
3. **Many instances, not one.** Every result is a distribution over days or
   weeks and seeds. Each is reported with its mean and its spread (for
   example, the 5th to 95th percentile). A single week or event day appears
   only as an illustrative figure.

## Experiment A: incentive gap over the season

Question: what does a firm cut every evening cost the plant, and what is it
worth to the grid?

- Period: June-September (122 days), tank carried between days.
- Firm cut 1.5 MW, 18:00-22:00, every evening; time-of-use ratios 1.1, 1.3
  and 1.5.
- Forecast error 0, 5, 10, 20 % at 24 h; 3 seeds; margins 0-2,000 kW.
- Penalty as in `[penalty]`, all four capacity values.
- Same design as the pilot; rerun once on the frozen code. 103 runs, about
  30 min on the node.

## Experiment B: demand-response events

Question: how large a margin keeps an event promise, and how much does the
warning time matter?

- Event days: **every day of the season** as a single event (122 cases), and
  **every run of 3 consecutive days** as repeated events (120 cases). This
  replaces the single chosen evening of the pilot.
- Each case runs from 2 days before the first event to 1 day after the
  last; the tank starts empty.
- Warning 24 h (day-ahead) and 6 h (noon); forecast error 0, 5, 10, 20 %;
  3 seeds; margins 0, 500, 1,000, 1,500, 2,000 kW.
- Reported per margin: share of event days with no missed hour, mean and
  95th percentile of the shortfall (kWh), extra electricity bill per event.
- Heat sensitivity: the same on the 2 hottest weeks (from 8 August) with
  +1.8 °C on dry-bulb (`[weeks] heat_offset_c`).
- Size: 242 cases x 2 warnings x 46 = about 22,000 runs, about 5 h on the
  node with 16 workers.

## Experiment C: controller comparison (scenarios 1-3 and 6)

Question: how close does each controller get to the perfect forecast, and
under which conditions is a simple rule enough?

- Test weeks: **all 17 full weeks of June-September**, not one ordinary week.
  19-25 August and the heat week (8-14 August, +1.8 °C) stay as illustrative
  figures and as the stress case.
- Tariffs: flat; time-of-use 1.1, 1.3, 1.5; time-of-use with a demand charge.
- Controllers: RB-TS, RB-T, RB-L, RB-P (time-of-use only), perfect forecast,
  MPC (error 0, 5, 10, 20 %, 3 seeds), surrogate.
- Surrogate split: trained on MPC runs from alternate weeks, tested on the
  other weeks, then the roles are swapped (two folds), so every week is
  tested once by a model that never saw it.
- Reported: gap to the perfect forecast (mean and spread over weeks), the
  spec's metrics, and the complexity table.
- Sensitivity, one factor at a time (spec list), on all 17 weeks with
  perfect forecast, RB-TS and MPC at 10 % error.

## Decisions for the user (recommendation first)

1. Event days: every day of the season (recommended), or 30 random days
   drawn with a fixed seed (6x cheaper, less complete).
2. Margins for experiment B: 5 values, 0-2,000 kW in 500 kW steps
   (recommended), or all 8 pilot values (about 8 h instead of 5 h).
3. Seeds: 3 (recommended; the pilot spread between seeds was small next to
   the spread between days), or 5.
4. Test weeks for experiment C: all 17 season weeks (recommended), or one
   week per month.
5. Surrogate split: alternate weeks with two folds (recommended), or train
   on May and October and test on June-September (different season, harder
   test).
