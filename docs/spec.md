# BS2027 study spec: control of district-cooling thermal storage

Draft 2026-12-06. Full paper due **15 January 2027**. Source plan:
`oel/papers/oel-bs2027-eenergy2027-publication-strategy.md` (BS2027 section).

## Question

Under which cooling-load, price, forecast and storage conditions do predictive
policies beat threshold control of a district-cooling plant with chilled-water
storage? "No material benefit" is a valid result.

## What OEL already has

- Weather: PVGIS TMY fetch with a local cache (`weather.tmy`), seeded weather
  sampling, cloud-event overlays.
- Demand: weather-driven cooling demand in RT (`demand`). The built-in
  synthetic generator models one small commercial building (cooling capped
  at 38 kW electric, office occupancy) and is not used; the district load
  model lives in this repo (decision 7).
- Tariff: `DistrictCoolingTariff` (rate per RT-hour) and the electricity price
  inputs in `simulator.pricing`.
- Solvers: Pyomo + HiGHS (required), Gurobi optional.

Missing: the plant, storage, controllers, replay and metrics below.

## Plant (fixed capacities, hourly step)

Representative Gulf plant, not a calibrated twin of the visited facility.
Sizing follows a published Tabreed Abu Dhabi design (6 x 2,000 RT chillers,
15,000 RT-h chilled-water storage); location and tariff are Dubai.

| Component | Model | Value |
|---|---|---|
| Cooling load | Hourly RT from Dubai TMY: base + dry-bulb above 24 C + wet-bulb above the indoor wet-bulb, daily swing scaled around each day's mean; scaled to the design peak (decisions 7, 9) | peak ~11,000 RT (plant loading varied in sensitivity); annual load factor 0.43; summer daily load factor 0.88 (0.80/0.95 in sensitivity) |
| Chillers | 6 identical fixed-speed water-cooled centrifugal units; electric kW = capacity x rated kW/RT x f(T_wb) x f(PLR); EnergyPlus-style curves, temperature factor from hourly outdoor wet-bulb (TMY dry-bulb + humidity, known per hour so the MILP stays linear), part-load curve convex piecewise-linear; integer staging; min PLR 0.19 (decision 9) | 6 x 2,000 RT, rated 0.56 kW/RT at standard conditions (ASHRAE 90.1 minimum); curves from EnergyPlus 26.2 Carrier 19FA; chilled water 3.9 C; tower approach 3.9 K |
| Auxiliaries | Chilled-water pumps and cooling towers as kW per RT produced, plus a fixed base | 0.15 kW/RT + base; calibration check: annual plant total near Tabreed's fleet average of ~0.81 kWh/RTh |
| Chilled-water tank | Energy state in RT-h; charge/discharge limits; hourly loss fraction; SOC bounds | 15,000 RT-h at the plant (site visit), 0.08 %/h standing loss (upper bound), round-trip efficiency 0.90 on charge (0.80 / 0.70 in sensitivity; ASHRAE figure of merit, Homan et al. 1996); size varied in sensitivity |
| Electricity | DEWA: 38 fils/kWh top slab + 6 fils fuel surcharge = 0.44 AED/kWh flat (real case). Hypothetical TOU and demand-charge variants built around it, labelled hypothetical (UAE has no commercial TOU) | confirmed on DEWA's tariff calculator (Commercial, Electricity) 2026-12-06: top slab 0.380 + fuel surcharge 0.060 AED/kWh; 5 % VAT excluded (recoverable for businesses) |
| DR event | Window with a cap on plant electric kW | 2-4 h, cap at 70 % of baseline |

Balance each hour: `chiller production + tank discharge - tank charge + unmet = load`.
Unmet cooling is allowed in replay and reported, never hidden.

## Controllers

All controllers see the same plant and are replayed by the same simulator.

1. **Rule-based family** (review 2). Windows and set points fixed from the
   site-visit description, then a small grid sensitivity for each:
   - **RB-TS, time + SOC** (main industrial baseline): charge at night until
     the tank is full; discharge in the afternoon peak window while SOC is
     above a floor; chillers cover the rest.
   - **RB-T, time only**: fixed charge and discharge windows, no SOC logic.
   - **RB-L, load-limiting**: discharge when load exceeds a chiller set point
     (peak shaving); charge when load is below it and the tank is not full.
   - **RB-P, price-threshold**: charge below a price level, discharge above
     another (only meaningful under TOU).
2. **Perfect forecast**: the same MILP as MPC, solved once over the whole
   evaluation period with the true load, weather and prices known in
   advance. It is the best any controller could do on this plant model:
   an upper reference, not deployable (review 1 asked for this definition;
   the paper states it explicitly).
3. **MPC**: the same MILP on a 24-48 h receding horizon with forecasts,
   re-solved hourly; apply the first hour.
4. **Surrogate** (in scope): a policy fitted to MPC decisions, mapping hour,
   SOC and forecast features to the tank action, with chiller staging
   following the remaining load. Trained on MPC runs from training weeks,
   evaluated on separate weeks. Defined as a policy approximation, not a
   plant surrogate.

Forecasts: perfect, and noisy (multiplicative AR(1) error on load only,
seeded, levels 5/10/20 % at 24 h ahead; weather and published prices are
known; `configs/scenarios.toml`).

## Scenarios

Seeds and scenario files are written before any policy runs. The full
experiment plan, with the ranges and the number of instances, is in
`docs/experiment-plan.md` (approved 12 December 2026).

1. Ordinary summer week, flat tariff.
2. Ordinary summer week, time-of-use tariff (+ demand charge variant).
3. Extreme-heat week (hottest TMY week + temperature offset).
4. Single DR event.
5. Repeated DR events on consecutive days (depletion and rebound).
6. Forecast error sweep on 2 and 4.

Sensitivity (one factor at a time): initial SOC, tank size, plant loading,
DR timing and duration, rated chiller kW/RT and auxiliary kW/RT (each
±15 %), and price variability (TOU peak/off-peak ratio swept from 1, flat,
to strong). The efficiency runs test whether the controller ranking holds
when the plant-efficiency assumptions move.

Storage configurations (review 1): tank effective capacity follows the
chilled-water ΔT (design 9-10 °C per the Saudi guideline; low-ΔT cases
reduce usable RT-h) and thermal loss levels (low/design/high, i.e. good
vs. degraded stratification and insulation). Each configuration changes
how efficient the storage is, not only how large.

Test-case definition follows BOPTEST's style (review 2; Blum et al. 2021,
[doi:10.1080/19401493.2021.1986574](https://doi.org/10.1080/19401493.2021.1986574)):
each case fixes the plant, the evaluation period, the price scenario and
the forecast-uncertainty level, and every controller is scored by the same
KPI code. BOPTEST itself is not used (it has building, not district-cooling
plant, test cases).

## Metrics

kW/RT (plant and chiller-only), cost per RT-h, total kWh by component,
peak kW, energy shifted (vs. no-storage replay), DR reduction and sustained
duration, rebound kW after the event, unmet RT-h, tank throughput and cycles,
controller runtime.

Complexity vs. performance (review 2): for each controller also report the
inputs it needs (clock, SOC, load measurement, forecasts, prices), the
number of tuned parameters, and runtime, next to its gap to the perfect
forecast. This answers when a simple rule is near-optimal enough.

Regime map (review 1): from the sensitivity grid, a table or shallow
decision tree of which controller is preferred (within a set gap to the
best) as a function of price variability, plant loading, tank size and
forecast error. Using these labelled cases to train a selector is future
work. Negative prices do not occur under UAE tariffs and are out of scope.

## Code split

OEL (`oel/`, branch `feature/district-cooling`, one PR per item, tested):

- `open_energy_lab/district_cooling/plant.py`: chiller group, tank,
  auxiliaries, one-step transition and full replay.
- `open_energy_lab/district_cooling/controllers.py`: rule-based family, MILP
  (perfect forecast and MPC share one Pyomo model), forecast-error model.
- `open_energy_lab/district_cooling/metrics.py`: the metrics above.
- A helper to scale a weather-driven RT profile to a design peak.

This repo:

- `configs/`: plant parameters, tariffs, scenarios, seeds.
- `src/bs2027_district_cooling/`: run scripts and figure code.
- `results/` (gitignored) and figures for the paper.

## Milestones

| By | Deliverable |
|---|---|
| 13 Dec | Plant + tank + replay + metrics in OEL (PR 1); Dubai demand profile |
| 20 Dec | Rule-based family and perfect-forecast MILP (PR 2); scenario 1-2 results |
| 27 Dec | MPC with forecast error (PR 3); all scenarios |
| 3 Jan | Surrogate policy (PR 4); evaluated on held-out weeks |
| 8 Jan | Sensitivity runs, regime map; figures frozen |
| 15 Jan | Paper submitted |

Compute: MILPs are small (6 chillers x 48 h); HiGHS, at most 10 threads per
solve and 4 solves in parallel on the shared server.

## Decisions (2026-12-06)

1. Sizing: Tabreed-like, 6 x 2,000 RT and 15,000 RT-h
   ([Meinhardt: Tabreed plants 1 & 2](https://meinhardtgroup.com/portfolio-item/tabreed-district-cooling-plant/)).
2. Location and tariff: Dubai TMY with DEWA flat 0.44 AED/kWh
   ([DEWA slab tariff](https://dewa.gov.ae/en/consumer/billing/slab-tariff);
   fuel surcharge 0.060 AED/kWh read on the DEWA
   [tariff calculator](https://dewa.gov.ae/en/consumer/billing/tariff-calculator)
   on 2026-12-06; a plant's monthly use is far above the 6,000 kWh top-slab
   threshold, so 0.38 is effectively its marginal and average rate).
   The Industrial category gives the same result: 0.230 up to 10,000 kWh,
   0.380 above, same surcharge; at 5,000,000 kWh/month (about one summer
   month of this plant) the calculator gives 2,198,500 AED before VAT, an
   average of 0.4397 AED/kWh. So 0.44 AED/kWh holds whichever category a
   plant is billed under.
   TOU and demand charge are hypothetical variants.
3. Threshold rule: time + SOC as the main baseline, plus time-only,
   load-limiting and price-threshold variants (abstract review 2).
4. Surrogate: in scope from the start.
5. Water: not modelled. Cooling-tower water scales with cooling produced,
   which is nearly equal across controllers (they shift it in time), and
   many Gulf plants use treated sewage effluent rather than mains water.
   Stated as a limitation in the paper.

6. Chiller efficiency: weather-dependent, so night charging can gain from
   lower condensing temperatures, the mechanism the Saudi guideline gives
   for storage
   ([EXPRO District Cooling Design Guideline, EPM-KEM-GL-000003 Rev 002, 2021, §6.6 item 1](https://www.expro.gov.sa/api/uploads/District%20Cooling%20Design%20Guideline.pdf);
   it gives no kW/RT values). Rated 0.56 kW/RT at full load for
   water-cooled centrifugal chillers of 600 tons or more, the ASHRAE 90.1-2025
   minimum (Table 6.8.1-3, "Liquid-Chilling Packages", size >= 600 tons:
   Path A <= 0.560 kW/ton full load and <= 0.500 IPLV.IP; Path B <= 0.585 and
   <= 0.380; read in ASHRAE's read-only viewer, 2026-12-06, row "Liquid-cooled, electrically operated, centrifugal"). Footnote a:
   centrifugal requirements are adjusted for nonstandard rating conditions
   (§6.4.1.2.1), which supports the weather-dependent factor. Same values
   in 90.1-2019 ([LBNL reproduction](https://buildings.lbl.gov/sites/default/files/2023-03/School%20Chiller%20Replacement%20Package%20v1.2%201-31-23.pdf)).
   Annual plant-total target near 0.81 kWh/RTh, computed from Tabreed's
   own reports: 2,151 GWh electricity for 2.66 bn RTh in 2024
   ([2024 Integrated Annual Report](https://tabreed-drupal-web.azurewebsites.net/sites/default/files/2025-04/2024_Annual_Integrated_Report_En.pdf),
   business model page). The 2.66 bn RTh is consumption billed at customer
   meters (the report's volume table), although the business model page
   labels it "Cooling Produced"; production is higher by network losses, so
   0.81 per RTh billed is slightly pessimistic per RTh produced. For 2023:
   2,036.6 GWh for 2.52 bn RTh, total energy intensity 3.02 MJ/RTh (0.84 kWh/RTh) including fuel
   ([2023 ESG Report](https://tabreed-drupal-web.azurewebsites.net/sites/default/files/2024-07/Tabreed-ESG-Report-2023.pdf),
   energy table). This is a fleet average over all plants, auxiliaries and
   operations, so it bounds a single modern plant only loosely. The guideline also recommends fixed-speed chillers
   at full load with storage absorbing the mismatch, which supports integer
   staging.

## Decisions (2026-12-07)

7. Cooling load: no published hourly load profile of a Gulf district-cooling
   plant was found, so the shape is modelled and calibrated to published
   annual and daily statistics.
   - Model: constant base + temperature and humidity terms above a balance
     point, times a daily shape that is a weighted sum of an office and a
     residential schedule (office share is a sweep knob); scaled to the
     design peak. Scaling multiplies every hour by one constant: it fixes
     the size only, and the hottest TMY hour sets it.
   - Annual load factor ~0.43 (full-load hours ~3,700-4,000 relative to
     the peak): Qatar "District Cooling Service Provider" rows give 3,690 h
     (2020), 3,959 h (2021) and 3,902 h (2022), peak/connected load
     0.54-0.55
     ([Qatar Open Data, district cooling plant characteristics](https://www.data.gov.qa/explore/dataset/district-cooling-plant-characteristics-by-economic-activity/);
     units are not defined there, 2023 is out of line and only provider
     rows are used). Cross-check: Tabreed's 2.66 bn RTh over 1.166 M RT
     connected is 2,280 h, about 4,150 h relative to a peak of 0.55 x
     connected ([2024 Integrated Annual Report](https://tabreed-drupal-web.azurewebsites.net/sites/default/files/2025-04/2024_Annual_Integrated_Report_En.pdf)).
   - Peak timing and season: Qatar electricity load peaks 1-4 pm in
     summer, summer demand more than 2.5 x winter, cooling about half of
     summer demand, daily load factor 0.89-0.91 in every month
     ([Bayram et al. 2018, J. Clean. Prod. 183](https://doi.org/10.1016/j.jclepro.2018.02.084)).
     This is total electricity, not district cooling.
   - The daily swing has no source and is a sensitivity dimension (daily
     load factor e.g. 0.80 / 0.88 / 0.95, or the office share).
   - Stated assumption: Qatar evidence is taken as representative of
     Dubai.
   - Not used: the hourly Qatar cooling series in
     [Alghool et al. 2020](https://doi.org/10.1016/j.dib.2020.105541) is
     estimated, not measured. The
     [Abu Dhabi Cooling Load Manual](https://www.doe.gov.ae/-/media/Project/DOE/Department-Of-Energy/Media-Center-Publications/2026/July/CoolingLoadManual-eng.pdf)
     gives building design rules only (design wet-bulb 29.4 °C at 0.4 %
     for Abu Dhabi, used to check the chiller curve).
   - Still open: whether the PNNL prototype office and apartment schedules
     are citable as published; otherwise a plain daily-swing parameter
     replaces the two-schedule mix. A building-mix module in OEL is
     optional, after PR 3.
8. Wet-bulb: from TMY dry-bulb and relative humidity with
   [Stull 2011](https://doi.org/10.1175/JAMC-D-11-0143.1), added to OEL in
   a small PR. Condenser water = wet-bulb + cooling-tower approach is an
   assumption that still needs a source for the approach value.

## Decisions (2026-12-08, PROVISIONAL, for review)

Values and their sources live in `configs/plant.toml`; results in
`notebooks/dubai_inputs.ipynb`.

9. Inputs as built on `feature/dubai-inputs`:
   - Weather: PVGIS 5.3 TMY for Dubai (25.20 N, 55.27 E) through OEL,
     rotated from UTC to local clock hours; humidity 7-100 %, inside Stull's
     fit range.
   - Load: the two-schedule mix of decision 7 is replaced by a plain
     daily-swing parameter. The PNNL prototype schedules are published
     ([scorecards](https://www.energycodes.gov/sites/default/files/2023-10/PNNL_Prototype_Scorecards.xlsx))
     but weather alone already puts ~95 % of summer peaks at 13:00-16:00,
     and an occupancy mix did not flatten the day while its weight would
     have no source. Driver = dry-bulb above 24 C (PNNL cooling set point)
     + wet-bulb above the wet-bulb at 24 C / 50 % (50 % has no source).
     Calibrated base 3.50 K and swing 0.466 give annual load factor 0.43,
     summer daily load factor 0.88, 3,767 full-load hours, 96 % of summer
     peaks at 13:00-16:59.
   - Chiller curves: EnergyPlus 26.2 `datasets/Chillers.idf`,
     "ElectricEIRChiller Carrier 19FA 5651kW/5.50COP/Vanes", the largest
     fixed-speed water-cooled centrifugal in the dataset
     ([file](https://github.com/NREL/EnergyPlus/blob/v26.2.0/datasets/Chillers.idf)).
     Its EIR(T) equals 1.000 at the AHRI point where the rated 0.56 kW/RT
     applies; its EIR(PLR) quadratic, normalised, gives the part-load curve;
     min PLR 0.19 from the same object (was 0.3 without a source). Dubai
     condenser water exceeds the fitted 29.44 C in 23 % of hours, and
     3.9 C chilled water is below the fitted 4.44 C: the polynomial is
     extrapolated (decided 8 Dec). Bound: clamping to the fitted range, as
     EnergyPlus does, caps the factor at 1.03 instead of 1.13 and gives
     0.703 instead of 0.714 kWh/RTh; rerun the storage savings clamped
     once the controllers exist.
   - Chilled-water supply 3.9 C
     ([EXPRO guideline §6.3](https://www.expro.gov.sa/api/uploads/District%20Cooling%20Design%20Guideline.pdf));
     tower approach 3.9 K, the EnergyPlus autosize default
     ([Input Output Reference 26.2](https://bigladdersoftware.com/epx/docs/26-2/input-output-reference/group-condenser-equipment.html)),
     held constant.
   - Sourced 8 Dec (weakly, still PROVISIONAL where marked):
     auxiliaries 0.15 kW/RT, between the 0.128 (production) and 0.198 (with distribution pumps) kW/RT of
     [Hajiah et al. 2006, sec. 3.1.5](https://lsta.lt/files/events/18_hajiah.pdf), a Kuwait district-cooling study; tank flow limits
     3,000 RT = 25 % of chiller capacity, own assumption: a full tank empties in 5 h, longer than the
     4 h peak window (Berbari slide 13 dropped 28 Dec 2026, no published source); tank loss lowered from 0.5 %/h to 0.08 %/h (~2 %/day):
     wall gains are "less than a couple percent of the tank capacity"
     ([Homan et al. 1996](https://doi.org/10.1080/10789669.1996.10391341));
     indoor 24 C / 50 % from Dubai Municipality Green Building
     Regulations Art. 501.03, read from a secondary copy (PROVISIONAL until
     checked against the official document).
   - Annual check without storage: 0.714 kWh/RTh (chillers 0.564,
     auxiliaries 0.150) vs Tabreed's 0.81, 12 % below; not tuned. Decided
     8 Dec: auxiliary base stays 0. The model is a realistic new plant to
     experiment with, not a reproduction of Tabreed's fleet (network
     losses, older plants); savings reported in AED and %, with the
     ~455 kW base that would close the gap stated once.

Still to fix when coding: the exact temperature and part-load curve
coefficients (EnergyPlus 26.2 chiller dataset, the version of the
Engineering Reference cited for the curve form), then check the
annual plant total against ~0.81.

10. Framing and PR 2 scope (2026-12-08):
    - Flat-tariff result: with Dubai's nearly flat summer wet-bulb, night
      charging gains no chiller efficiency, so storage loses 1.4 % energy
      at round-trip efficiency 0.9; a perfect-forecast MILP on a July week
      gives a tank value of ~0 at a flat price, 0.11 % at a 1.1 peak/night
      ratio, 0.65 % at 1.2 and 2.5 % at 1.5 (break-even ~1/eta). Station
      check (`scripts/station_wet_bulb.py`): Dubai International
      July-August 2021-2025 wet-bulb 26.5-28.5 C over the day, about 1 K
      higher in the afternoon than at night
      ([NOAA ISD](https://doi.org/10.1175/2011BAMS3015.1), station
      41194099999, Stull's formula). The TMY is ~2 K too low in the
      afternoon. Station shape: night chiller factor 1.5 % below the
      afternoon, break-even 0.985/eta = 1.09 (TMY: 1.12); the flat-tariff
      result holds. Main runs stay on the TMY; a station-shaped
      sensitivity adds the station-minus-TMY mean offset per local hour to
      the July-August wet-bulb in the chiller factor only (load stays on
      the TMY calibration), `station_shaped` in `station.py`.
    - Sources: primary only (official documents, data, peer-reviewed);
      official web pages only when they are the primary publication
      (e.g. tariffs), with access date and saved copy; no press for numbers.
    - Paper argument (incentive gap): operator loss under the flat tariff
      against the grid's capacity value of MW moved out of DEWA's peak.
      DEWA Annual Statistics Booklet 2025 and Sustainability Report 2025
      (copies in data/): peak 10,763 MW (2024) and 11,391 MW (2025), firm
      capacity 14,819 MW, 3,860 MW solar; monthly peaks ~5.2 GW (Jan) to
      ~11.4 GW (Jul-Aug); no peak hour; DEWA owns 56 % of Empower. Peak
      window 12:00-17:00 is our PROVISIONAL assumption (Saudi system peak
      13:00-17:00 in the paper below), with a net-load window (demand
      minus solar) as sensitivity. Capacity value framed as avoided future
      capacity (DEWA plan: 20 GW firm by 2030). Capacity value: gas
      peaker, about USD 110-210/kW-yr from
      [EIA AEO2026](https://www.eia.gov/outlooks/aeo/assumptions/pdf/EMM_Assumptions.pdf)
      and [Lazard 2026](https://www.lazard.com/media/kcfconhf/lazards-lcoeplus_vf.pdf)
      at 8 % over 30 years, down to ~60 in sensitivity. Precedents:
      [Saudi ToU 2006](https://direct.ksu.edu.sa/bitstreams/70def61e-85d1-437f-89fa-68c5e4f6b018/download),
      [ADDC peak tariff](https://www.addc.ae/en-US/business/Pages/RatesAndTariffs2023.aspx).
    - Incentive-gap results (`scripts/incentive_gap.py`, 2026-12-09):
      June-September (all within ~7 % of DEWA's 2025 annual peak), 122
      one-day MILPs, window 12:00-17:00. Firm cut (every window hour of
      the season) at the flat tariff, eta 0.9: operator loss Z 19-27
      AED/kW-yr (1.5 MW: 37,148 AED/yr, 0.49 % of energy cost); largest
      firm cut ~1.94 MW (discharge limit). Grid value Y: peaker capex x
      CRF + fixed O&M at Lazard's 7.7 % WACC (p. 8) over 30 years (p. 28):
      105-206 USD/kW-yr = 385-757 AED/kW-yr at the 3.6725 peg
      (PROVISIONAL, central bank page not reachable by script). Y/Z ~15-40.
      Time-of-use sweep: at eta 0.9 the operator cuts 1 MW at ratio 1.1
      and the full firm 1.94 MW from 1.3; eta 0.8 needs 1.5; eta 0.7 is
      not firm at 1.5. ADDC's 36.6/27 fils (1.36) is in range. Station-
      shaped wet-bulb: Z ~10 % lower, same conclusions.
    - Second instrument, a demand-response contract: minimum payment =
      the operator's firm-cut cost (~19-27 AED/kW-yr at eta 0.9) plus a
      forecast margin. Abu Dhabi's DoE targets 200 MW of contracted DR
      capacity by 2030 (80 MW by 2027), valued against new-entry cost
      ([DR Policy 2024](https://www.doe.gov.ae/-/media/Project/DOE/Department-Of-Energy/Media-Center-Publications/Demand-Response-Policy---Final.pdf)
      sections 3.1.1, 1.5.3;
      [DR Regulations 2024](https://www.doe.gov.ae/-/media/Project/DOE/Department-Of-Energy/Media-Center-Publications/Demand-Response-Regulations.pdf)
      section 4.1.1(c)); no payment rate published. Tabreed took part in a
      DoE demand response project with thermal storage
      ([Integrated Report 2024](https://tabreed-drupal-web.azurewebsites.net/sites/default/files/2025-04/2024_Annual_Integrated_Report_En.pdf),
      p. 47). DEWA's DSM Strategy 2050 targets energy (TWh), with no DR
      programme (Sustainability Report 2025, p. 35).
    - Net-load window (`scripts/net_load_window.py`, 2026-12-09,
      PROVISIONAL): Qatar's August 2016 demand shape
      ([Bayram et al. 2018](https://doi.org/10.1016/j.jclepro.2018.02.084),
      Fig. 10(b), read by eye) scaled to 11,391 MW, minus 3,160 MW PV
      (Solar Park 3,860 MW less 700 MW CSP with storage, DEWA
      Sustainability Report 2025 p. 46), PV from the TMY with pvlib
      (fixed 25 deg, 14 % losses, PROVISIONAL). Net peak moves from 14:00
      to 19:00; best 5-h window 18:00-23:00, also with 3,960 and 5,960 MW
      PV. Incentive gap by window (1.5 MW firm cut, eta 0.9): 37,148 AED
      (12-17), 32,614 (14-19), 30,458 (16-21), 29,730 (18-23); firm cut
      from ratio 1.3 in every window. Main runs keep 12-17 and report the
      others.
    - Main window 18:00-22:00 (2026-12-09, PROVISIONAL): net load within
      ~4 % of its 19:00 peak; 4-h length is our choice. Firm cut at the
      flat tariff, eta 0.9: 11-16 AED/kW-yr (1.5 MW: 22,124 AED/yr);
      largest firm cut 2.02 MW; grid value 25-70x the operator's cost.
      Time-of-use: 1.6 MW mean cut at ratio 1.1, full firm cut from 1.3
      (eta 0.8: 1.5). Station-shaped wet-bulb: operator cost ~7 % higher.
    - DEWA peak period (2026-12-14): DEWA's "Peak Load" page says demand is
      highest 12:00-18:00 in summer
      ([DEWA](https://www.dewa.gov.ae/en/about-us/sustainability/lets-make-this-summer-green/peak-load),
      article of 2015, before most of the Solar Park; copy in data/). This
      corrects "no peak hour" above. Decided: 18:00-22:00 stays the main
      window; 12:00-18:00 runs as a sensitivity.
    - Storage value is always measured against the same MILP without a
      tank, so optimal staging (~0.4 % on the July week) is not credited
      to storage.
