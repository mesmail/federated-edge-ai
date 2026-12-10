"""Synthetic smart-building sensor simulator.

ALL DATA PRODUCED HERE IS SYNTHETIC. It is generated from simple, documented
first-order models (see docs/DATASET.md) and must never be described as real
building measurements.

Each simulated building emits five channels at a fixed cadence:

==========  ======  ===================================================
channel     unit    model
==========  ======  ===================================================
temp        degC    first-order thermal relaxation (HVAC, leakage, people)
humidity    %RH     outdoor-coupled, occupancy-driven, HVAC dehumidifies
co2         ppm     mass balance: occupant generation vs. ventilation
power       kW      base + per-occupant + HVAC load (temperature-dependent)
occupancy   people  Poisson draw from a building-type schedule
==========  ======  ===================================================

Anomalies are injected *into the dynamics* (HVAC failure, ventilation
failure, equipment left on) or *into the sensor path* (stuck sensor,
calibration drift), so that physically coupled channels react consistently.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

CHANNELS: tuple[str, ...] = ("temp", "humidity", "co2", "power", "occupancy")
BUILDING_TYPES: tuple[str, ...] = ("office", "residential", "retail", "lab")
ANOMALY_TYPES: tuple[str, ...] = (
    "hvac_failure",
    "ventilation_failure",
    "equipment_left_on",
    "sensor_stuck",
    "sensor_drift",
)
OUTDOOR_CO2_PPM = 420.0


@dataclass
class BuildingProfile:
    building_id: int
    building_type: str
    capacity: float  # peak occupants
    open_hour: float
    close_hour: float
    weekend_activity: float  # fraction of weekday occupancy on weekends
    setpoint_c: float
    outdoor_mean_c: float
    outdoor_amp_c: float
    outdoor_rh: float
    base_kw: float
    kw_per_person: float
    hvac_kw: float
    volume_m3: float
    vent_rate_on: float  # air changes per hour, HVAC on
    vent_rate_off: float
    noise_scale: float  # multiplies per-channel sensor noise


# Reference profile shared by all buildings at heterogeneity = 0.
_REFERENCE = dict(
    capacity=40.0, open_hour=8.0, close_hour=18.0, weekend_activity=0.1, setpoint_c=23.0,
    outdoor_mean_c=27.0, outdoor_amp_c=4.0, outdoor_rh=75.0, base_kw=6.0, kw_per_person=0.15,
    hvac_kw=12.0, volume_m3=1500.0, vent_rate_on=1.5, vent_rate_off=0.3, noise_scale=1.0,
)

# Type-specific offsets (applied scaled by heterogeneity). Engineering
# assumptions chosen to give qualitatively different operating regimes.
_TYPE_OFFSETS = {
    "office": {},
    "residential": dict(capacity=-34.0, open_hour=9.0, close_hour=0.0, weekend_activity=1.1,
                        setpoint_c=2.0, base_kw=-5.0, hvac_kw=-9.0, volume_m3=-1200.0,
                        vent_rate_on=-0.7, kw_per_person=0.05),
    "retail": dict(capacity=40.0, open_hour=2.0, close_hour=4.0, weekend_activity=1.3,
                   setpoint_c=-1.0, base_kw=6.0, hvac_kw=10.0, volume_m3=2500.0),
    "lab": dict(capacity=-25.0, open_hour=-1.0, close_hour=2.0, weekend_activity=0.3,
                setpoint_c=-2.0, base_kw=18.0, kw_per_person=0.3, hvac_kw=8.0, vent_rate_on=4.0,
                vent_rate_off=1.5),
}

_NOISE_STD = dict(temp=0.15, humidity=1.0, co2=15.0, power=0.3)


def sample_profile(building_id: int, heterogeneity: float, rng: np.random.Generator) -> BuildingProfile:
    """Draw a building profile. ``heterogeneity`` in [0, inf) scales all deviations."""
    h = float(heterogeneity)
    btype = BUILDING_TYPES[building_id % len(BUILDING_TYPES)] if h > 0 else "office"
    p = dict(_REFERENCE)
    for k, v in _TYPE_OFFSETS[btype].items():
        p[k] += h * v
    # Per-building random deviations (climate, scale, sensor quality).
    p["outdoor_mean_c"] += h * rng.normal(0, 3.0)
    p["outdoor_amp_c"] = max(0.5, p["outdoor_amp_c"] + h * rng.normal(0, 1.5))
    p["outdoor_rh"] = float(np.clip(p["outdoor_rh"] + h * rng.normal(0, 10), 30, 95))
    p["setpoint_c"] += h * rng.normal(0, 0.8)
    scale = float(np.exp(h * rng.normal(0, 0.3)))
    for k in ("capacity", "base_kw", "hvac_kw", "volume_m3"):
        p[k] = max(p[k] * scale, 0.1 * _REFERENCE[k])
    p["noise_scale"] = float(np.exp(h * rng.normal(0, 0.3)))
    p["open_hour"] %= 24
    p["close_hour"] %= 24
    p["weekend_activity"] = float(np.clip(p["weekend_activity"], 0.0, 1.5))
    return BuildingProfile(building_id=building_id, building_type=btype, **p)


@dataclass
class AnomalyEvent:
    kind: str
    start: int  # timestep index (inclusive)
    end: int  # timestep index (exclusive)
    channel: str | None = None  # for sensor faults
    magnitude: float = 0.0


@dataclass
class BuildingSeries:
    """One building's synthetic time series. ``values`` may contain NaN (missing)."""

    profile: BuildingProfile
    values: np.ndarray  # (T, C) float32, NaN = missing reading
    labels: np.ndarray  # (T,) int8, 1 = inside an anomaly event
    events: list[AnomalyEvent] = field(default_factory=list)
    step_minutes: int = 10
    synthetic: bool = True  # always True for this generator

    def meta(self) -> dict:
        return {"profile": asdict(self.profile), "events": [asdict(e) for e in self.events],
                "synthetic": self.synthetic, "step_minutes": self.step_minutes}


def _occupancy_shape(hour: np.ndarray, weekday: np.ndarray, prof: BuildingProfile) -> np.ndarray:
    """Expected fraction of capacity present, in [0, 1]."""
    o, c = prof.open_hour, prof.close_hour
    if c <= o:  # schedule wraps midnight (e.g. residential 17:00 -> 08:00)
        in_sched = (hour >= o) | (hour < c)
        dist_o = (hour - o) % 24
        dist_c = (c - hour) % 24
    else:
        in_sched = (hour >= o) & (hour < c)
        dist_o = hour - o
        dist_c = c - hour
    ramp = np.clip(np.minimum(dist_o, dist_c) / 1.5, 0, 1)  # 1.5 h ramp in/out
    shape = np.where(in_sched, 0.15 + 0.85 * ramp, 0.03)
    if prof.building_type == "residential":
        shape = np.where(in_sched, 0.6 + 0.4 * ramp, 0.15)
    weekend = weekday >= 5
    return np.where(weekend, shape * prof.weekend_activity, shape).clip(0, 1)


def _plan_events(segment: tuple[int, int], rate_per_day: float, steps_per_day: int,
                 rng: np.random.Generator, hours: np.ndarray, occ_shape: np.ndarray) -> list[AnomalyEvent]:
    lo, hi = segment
    days = (hi - lo) / steps_per_day
    n = rng.poisson(rate_per_day * days) if rate_per_day > 0 else 0
    events: list[AnomalyEvent] = []
    occupied = np.where(occ_shape > 0.3)[0]
    for _ in range(n * 4):  # rejection sampling to avoid overlaps
        if len(events) >= n:
            break
        kind = ANOMALY_TYPES[rng.integers(len(ANOMALY_TYPES))]
        dur = int(rng.uniform(2, 6) * steps_per_day / 24)  # 2-6 hours
        if kind == "equipment_left_on":
            dur = int(rng.uniform(2, 8) * steps_per_day / 24)
        if kind in ("hvac_failure", "ventilation_failure"):
            # Only meaningful while the building is in use.
            cand = occupied[(occupied >= lo) & (occupied < hi - dur)]
            if len(cand) == 0:
                continue
            start = int(rng.choice(cand))
        else:
            if hi - dur <= lo:
                continue
            start = int(rng.integers(lo, hi - dur))
        end = start + dur
        if any(start < e.end + steps_per_day // 12 and end > e.start - steps_per_day // 12 for e in events):
            continue
        ev = AnomalyEvent(kind=kind, start=start, end=end)
        if kind == "sensor_stuck":
            ev.channel = str(rng.choice(["temp", "humidity", "co2", "power"]))
        elif kind == "sensor_drift":
            ev.channel = str(rng.choice(["temp", "co2"]))
            ev.magnitude = float(rng.uniform(2.0, 4.0) if ev.channel == "temp" else rng.uniform(300, 700))
        elif kind == "equipment_left_on":
            ev.magnitude = float(rng.uniform(0.5, 1.0))  # fraction of (base+hvac) added
        events.append(ev)
    return sorted(events, key=lambda e: e.start)


def simulate_building(
    building_id: int,
    days: int,
    step_minutes: int,
    heterogeneity: float,
    rng: np.random.Generator,
    anomaly_segments: list[tuple[tuple[int, int], float]] | None = None,
    missing_rate: float = 0.01,
) -> BuildingSeries:
    """Simulate one building.

    Args:
        anomaly_segments: list of ``((start, end), events_per_day)``; events are
            placed only inside these timestep ranges (e.g. the test split).
    """
    prof = sample_profile(building_id, heterogeneity, rng)
    steps_per_day = 24 * 60 // step_minutes
    T = days * steps_per_day
    dt_h = step_minutes / 60.0
    t = np.arange(T)
    hour = (t * dt_h) % 24
    day = t // steps_per_day
    start_weekday = int(rng.integers(7))
    weekday = (day + start_weekday) % 7

    occ_shape = _occupancy_shape(hour, weekday, prof)
    daily_factor = rng.uniform(0.7, 1.1, size=days)[day]
    occupancy = rng.poisson(prof.capacity * occ_shape * daily_factor).astype(np.float64)
    hvac_sched = occ_shape > 0.1

    # Outdoor weather: diurnal cycle + slow AR(1) weather anomaly.
    weather = np.zeros(T)
    for i in range(1, T):
        weather[i] = 0.995 * weather[i - 1] + rng.normal(0, 0.08)
    t_out = prof.outdoor_mean_c + prof.outdoor_amp_c * np.sin(2 * np.pi * (hour - 9) / 24) + weather
    rh_out = np.clip(prof.outdoor_rh - 1.5 * (t_out - prof.outdoor_mean_c), 20, 100)

    events: list[AnomalyEvent] = []
    for seg, rate in anomaly_segments or []:
        events += _plan_events(seg, rate, steps_per_day, rng, hour, occ_shape)
    labels = np.zeros(T, dtype=np.int8)
    hvac_fail = np.zeros(T, bool)
    vent_fail = np.zeros(T, bool)
    extra_load = np.zeros(T)
    for ev in events:
        labels[ev.start:ev.end] = 1
        if ev.kind == "hvac_failure":
            hvac_fail[ev.start:ev.end] = True
        elif ev.kind == "ventilation_failure":
            vent_fail[ev.start:ev.end] = True
        elif ev.kind == "equipment_left_on":
            extra_load[ev.start:ev.end] = ev.magnitude * (prof.base_kw + prof.hvac_kw)

    # Physical state integration (explicit Euler at the sampling cadence).
    temp = np.empty(T)
    co2 = np.empty(T)
    temp[0] = prof.setpoint_c
    co2[0] = OUTDOOR_CO2_PPM + 50
    hvac_on = hvac_sched & ~hvac_fail
    k_hvac, k_leak, k_people = 1.2, 0.15, 0.02 * 40 / max(prof.capacity, 1)
    # Sedentary adult exhales ~0.018 m3/h CO2 (ASHRAE 62.1 basis): ppm*m3/h per person.
    gen_ppm_m3 = 0.018 * 1e6
    for i in range(1, T):
        on = hvac_on[i - 1]
        dT = (k_leak * (t_out[i - 1] - temp[i - 1]) + k_people * occupancy[i - 1]
              + (k_hvac * (prof.setpoint_c - temp[i - 1]) if on else 0.0))
        temp[i] = temp[i - 1] + dt_h * dT
        ach = prof.vent_rate_on if on else prof.vent_rate_off
        if vent_fail[i - 1]:
            ach *= 0.15
        dC = gen_ppm_m3 * occupancy[i - 1] / prof.volume_m3 - ach * (co2[i - 1] - OUTDOOR_CO2_PPM)
        co2[i] = max(OUTDOOR_CO2_PPM, co2[i - 1] + dt_h * dC)
    humidity = np.clip(
        rh_out - np.where(hvac_on, 18.0, 4.0) + 0.08 * occupancy * 40 / max(prof.capacity, 1), 15, 100)
    power = (prof.base_kw + prof.kw_per_person * occupancy
             + hvac_on * prof.hvac_kw * (0.6 + 0.08 * np.abs(t_out - prof.setpoint_c))
             + extra_load)

    true = np.stack([temp, humidity, co2, power, occupancy], axis=1)
    noise = np.zeros_like(true)
    for j, ch in enumerate(CHANNELS[:4]):
        noise[:, j] = rng.normal(0, _NOISE_STD[ch] * prof.noise_scale, size=T)
    meas = true + noise
    meas[:, 3] = np.maximum(meas[:, 3], 0)

    # Sensor-path faults operate on the measured signal.
    for ev in events:
        if ev.kind == "sensor_stuck" and ev.channel:
            j = CHANNELS.index(ev.channel)
            meas[ev.start:ev.end, j] = meas[ev.start, j]
        elif ev.kind == "sensor_drift" and ev.channel:
            j = CHANNELS.index(ev.channel)
            meas[ev.start:ev.end, j] += np.linspace(0, ev.magnitude, ev.end - ev.start)

    # Missing readings (independent dropouts on sensor channels).
    if missing_rate > 0:
        mask = rng.random((T, 4)) < missing_rate
        meas[:, :4][mask] = np.nan

    return BuildingSeries(profile=prof, values=meas.astype(np.float32), labels=labels,
                          events=events, step_minutes=step_minutes)
