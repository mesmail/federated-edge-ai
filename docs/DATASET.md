# Dataset documentation

## Status: all experimental results use SYNTHETIC data

Every number in `results/` was produced by `fedge.data.simulator`. **No real building
measurements were used.** The data is a controllable testbed for comparing training regimes. It
is not evidence of how the system would perform in a real building.

## Synthetic generator (`fedge/data/simulator.py`)

### Channels (10-minute cadence)

| Channel | Unit | Model (engineering assumption unless cited) |
|---|---|---|
| `temp` | °C | First-order relaxation. dT/dt = k_leak·(T_out − T) + k_people·occ + k_hvac·(T_set − T)·[HVAC on] |
| `humidity` | %RH | Tracks outdoor RH (inversely coupled to outdoor temperature), lowered while HVAC runs, raised by occupancy |
| `co2` | ppm | Mass balance. dC/dt = G·occ/V − ACH·(C − 420). G = 0.018 m³/h per person, close to the ≈0.0052 L/s sedentary-adult figure used in ventilation practice (Persily & de Jonge, 2017) |
| `power` | kW | base + per-occupant load + HVAC load × (0.6 + 0.08·\|T_out − T_set\|) |
| `occupancy` | people | Poisson(capacity × schedule shape × daily factor) |

Outdoor temperature is a diurnal sinusoid plus an AR(1) weather term. Additive Gaussian sensor
noise is applied per channel and scaled by a per-building noise factor. Occupancy is treated as an
exact count (for example from a people counter). A PIR-only node would instead see a coarser
motion proxy.

### Buildings and non-IID structure
- There are four building types: office, residential, retail and lab. Client *k* gets type *k* mod 4.
  The types differ in schedule (residential occupancy wraps midnight), capacity, setpoint, base
  and HVAC load, volume and ventilation rates.
- Each building also draws random climate (outdoor mean ± 3 °C, amplitude, RH), scale (log-normal,
  σ = 0.3) and sensor-noise level.
- `heterogeneity` *h* scales **all** type offsets and random deviations. *h* = 0 gives identical
  office profiles (only the random seed differs). *h* = 1 gives the default spread.
- Partitions:
  - `natural`: one building per client, which is non-IID in features, schedules and scale.
  - `iid`: the windows of all buildings are pooled per split and dealt uniformly across clients.

### Anomalies (labels per timestep; a window is anomalous if any of its steps is)

| Type | Mechanism | Duration |
|---|---|---|
| `hvac_failure` | HVAC forced off while scheduled, so temperature, humidity, power and CO₂ react through the dynamics | 2–6 h, during occupied hours |
| `ventilation_failure` | Ventilation reduced to 15%, so CO₂ accumulates | 2–6 h, during occupied hours |
| `equipment_left_on` | Extra load of 50–100% of (base + HVAC) kW | 2–8 h, any time |
| `sensor_stuck` | One channel frozen at its value at event start | 2–6 h |
| `sensor_drift` | Linear calibration drift (temp +2–4 °C or CO₂ +300–700 ppm) | 2–6 h |

Events are placed by a Poisson process, 1.5 per day by default, and **only in the test segment**
unless `train_contamination > 0`. Events do not overlap. Missing readings are dropped
independently at 1% per sensor channel and forward-filled.

### Splits
Each building is split chronologically 60/20/20 into train, validation and test over 28 days. Windows
never cross a boundary. Validation is anomaly-free, so thresholds are calibrated without labels.

### Known limitations of the synthetic data
- The dynamics are deliberately simple (single thermal zone, no solar gain, no thermal mass of
  structure, no control-loop oscillation). Real buildings show richer normal behaviour, which
  makes anomaly detection harder.
- Anomalies are injected, sharply bounded and labelled exactly. Real fault labels are rare,
  ambiguous and delayed.
- The window-level anomaly prevalence in test is high (~0.33, because a 2-hour window inherits any
  overlapping event step). This inflates precision relative to realistic low-prevalence
  deployments. Prefer FPR and ROC-AUC, which do not depend on prevalence, when interpreting.
- `sensor_stuck` at a plausible value is close to undetectable by construction during stable
  periods. Its low recall is expected and is reported separately.
- The parameters were chosen by the author to be physically plausible. They were **not** fitted to
  any real building.

## Public datasets considered (not yet incorporated)

| Dataset | Content | Licence status | Suitability |
|---|---|---|---|
| CASAS smart-home datasets (Cook et al., 2013), e.g. Zenodo records for Aruba/Cairo/Milan/Tulum | Event streams from PIR motion, door and ambient temperature sensors in real homes | The Zenodo record for the Aruba/Cairo/Milan/Tulum release states **CC BY 4.0** (checked 2026-12-10). Each record must be checked individually. | Good for occupancy and temperature on residential nodes and for natural non-IID by home. No power or CO₂. Event-based, so it needs resampling. |
| Building Data Genome Project 2 (Miller et al., 2020) | 3,053 hourly energy meters from 1,636 non-residential buildings, plus weather | Not confirmed: the repository's own page does not state a licence name (GitHub reports "other"), and a third-party paper (BuildingsBench) describes it as MIT. **Must be confirmed from the LICENSE file before use.** | Good for power and energy across many buildings. Hourly only. No indoor environmental data. |

Neither dataset is committed to this repository. The next step is a loader that maps a public
dataset onto the same `BuildingSeries` interface, so all experiments can be re-run on real data
unchanged (see `docs/METHODOLOGY.md`, Future work).

## References
- Cook, D., Crandall, A., Thomas, B., & Krishnan, N. (2013). CASAS: A smart home in a box. *IEEE Computer*, 46(7), 62–69.
- Miller, C. et al. (2020). The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition. *Scientific Data*, 7, 368.
- Persily, A., & de Jonge, L. (2017). Carbon dioxide generation rates for building occupants. *Indoor Air*, 27(5).
