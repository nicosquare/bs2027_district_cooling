# Experiment plan (approved 12 December 2026)

The paper reports only results from this plan. Runs made before it are
pilot runs: they debugged the simulator and set the ranges below, and are
not reported as findings.

## Rules

1. **Frozen code.** Final runs start only after the the library and study code are
   merged. Each results folder records the the library and study commit hashes. A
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
  +1.8 °C on dry-bulb (`[weeks] heat_offset_c`) at constant dew point. The
  load model keeps its TMY calibration, so the heat is not scaled away (peak
  11,807 RT). Forecasts there are capped at the plant's 12,000 RT instead of
  the 11,000 RT design peak (PROVISIONAL).
- Size: 242 cases x 2 warnings x 46 = about 22,000 runs, about 5 h on the
  node with 16 workers.
- Scoring fix (17 December): the extra energy cost is billed from the run
  start, warm-up included; before, cooling stored before the event day was
  free (as in experiment C before 15 December). The 13 December run is
  superseded; missed hours, shortfall and rebound do not change.
- Cooling left in the tank at the end of a run is credited at the no-tank
  plant's kWh per RTh and the flat price (decided 17 December); rows keep
  the uncredited cost (`extra_cost_raw_aed`) and the end state
  (`end_soc_rth`).
- Rule (17 December): RB-E on the same cases, warnings and margins (no
  forecast, 2,420 runs): idle until the warning, then charge at 3,000 RT;
  in event hours discharge the least that holds the plant at the cap minus
  the margin, judged on the hour's measured load. `--rule`.
- Surrogate (17 December, library): gradient-boosted trees imitating MPC with
  an exact forecast on every TMY case, warning and margin (about 2,400 runs),
  with event features (hours to the next announced event hour, in-event flag,
  cut + margin); two folds by alternate weeks of the first event day. Tested
  on the same jobs as MPC (heat cases never in training), with the rules'
  staging. `--train-surrogate`, then `--surrogate`.

## Experiment C: controller comparison (scenarios 1-3 and 6)

Question: how close does each controller get to the perfect forecast, and
under which conditions is a simple rule enough?

- Test weeks: **all 17 full weeks of June-September**, not one ordinary week.
  19-25 August and the heat week (8-14 August, +1.8 °C) stay as illustrative
  figures and as the stress case.
- Tariffs: flat; time-of-use 1.1, 1.3, 1.5; and three demand-charge variants
  on the flat energy price (added 12 December):
  1. own-peak charge: per kW of the month's highest kW at any hour (structure
     of Southern California Edison's TOU-8 facilities-related demand charge);
  2. grid-peak charge: per kW of the month's highest kW in the 18:00-22:00
     window, after Oman's cost-reflective tariff. Oman bills the mean kW in
     the 3 highest system-demand hours of the year, unknown in advance;
     decided 14 December to keep a known window and monthly billing (one-week
     runs cannot score 3 hours a year; experiment B covers unknown hours) and
     to state both differences in the paper;
  3. both together.
  Rates (decided 12 December): both charges at the capacity value / 12 per
  kW-month, low and high (32.1 and 63.2 AED/kW-month), so the variants
  compare structures, not actual bills. The CPUC decision on SCE's rates
  (D.22-08-001) and Oman's tariff are cited for the structures only.
- MPC handles demand charges from the peak metered so far in each billing
  period (library). Each scored week is its own billing period, at the
  monthly rate x 7 x 12 / 365 (PROVISIONAL, 14 December).
- Set-up decided 14 December (`configs/scenarios.toml` [comparison]): weeks
  start 1 June (17 weeks) plus the heat week, 2 warm-up days from an empty
  tank; perfect forecast at MIP gap 1e-4, 900 s limit (flagged when hit); MPC at most 60 s per hourly solve (15 December);
  rules get the same best chiller staging as the no-tank plant; one free
  parameter per rule, set to the best mean saving over the 17 weeks and 4
  tariffs (RB-TS night-charge ceiling 10,000 RT, no SOC floor; RB-L set point
  8,000 RT); the rest of that grid is the rules' sensitivity.
- Scenario-based (SAA) MPC, approved 14 December, run separately
  (`--scenario-mpc`): 10 load paths drawn with the true error spread, a
  shared first hour; on the six demand-charge tariffs, flat and time-of-use
  1.3; errors 5, 10, 20 %, 3 seeds; all 18 weeks (1,296 runs). Experiment B's
  events stay with deterministic MPC (a chance-constrained version is future
  work).
- Scoring (15 December): energy is billed from the start of the 2 warm-up
  days, demand charges over the scored week only. Why: scoring only the week
  let a controller fill the tank for free in the warm-up and beat the perfect
  forecast.
- Controllers: RB-TS, RB-T, RB-L, RB-P (time-of-use only), perfect forecast,
  MPC (error 0, 5, 10, 20 %, 3 seeds), surrogate.
- Surrogate split: trained on MPC runs from alternate weeks, tested on the
  other weeks, then the roles are swapped (two folds), so every week is
  tested once by a model that never saw it.
- Surrogate set-up (decided 16 December; `configs/scenarios.toml`
  [surrogate], library): gradient-boosted trees imitating MPC with an exact
  forecast; flat, time-of-use 1.3 and the grid-peak charge at the low rate;
  TMY weeks only; tested on the same forecasts (0-20 %, 3 seeds) as MPC, with
  the rules' chiller staging (510 runs). `--train-surrogate`, then
  `--surrogate`.
- Reported: gap to the perfect forecast (mean and spread over weeks), the
  spec's metrics, and the complexity table.
- Sensitivity, one factor at a time (spec list), on all 17 weeks with
  perfect forecast, RB-TS and MPC at 10 % error. Includes the peak window
  12:00-18:00, DEWA's stated summer peak period (added 14 December); that
  run uses every controller of experiment C (`--window 12 18`, 16 December),
  since it costs little.
- Sensitivity design (approved 16 December; `configs/scenarios.toml`
  [sensitivity], `--sensitivity VARIANT`): tariffs flat, time-of-use 1.3 and
  the grid-peak charge at the low rate; 18 variants: tank 7,500 / 22,500 RT-h,
  design peak 9,350 / 11,550 RT (+5 % only: at +15 % the no-tank plant cannot
  meet the peak), chiller and auxiliary kW/RT +-15 %, round-trip efficiency
  0.8 / 0.7, tank loss 0.04 / 0.16 %/h, windows 16-20, 20-24, 18-20, 17-23,
  time-of-use ratios 1.2 and 2.0. Initial tank level is not varied: every run
  starts 2 days early from an empty tank.

## Decisions (approved 12 December 2026)

1. Event days: every day of the season (not 30 random days).
2. Margins for experiment B: 0-2,000 kW in 500 kW steps.
3. Seeds: 3.
4. Test weeks for experiment C: all 17 season weeks.
5. Surrogate split: alternate weeks, two folds.
