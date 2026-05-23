import numpy as np
import pandas as pd

# ─────────────────────────────────────────────
# PILLAR CONFIG — add a new pillar type here
# ─────────────────────────────────────────────
PILLAR_CONFIGS = {
    "Metro Rail": {
        "material": "Reinforced Concrete",
        "axial_load_range": (800, 4500),     # kN
        "lateral_load_range": (20, 180),     # kN
        "vibration_range": (2, 45),          # Hz
        "temperature_range": (15, 45),       # °C
        "strain_range": (150, 2800),         # microstrain
        "displacement_range": (0, 20),       # mm
        "failure_strain_threshold": 2500,    # microstrain
        "failure_load_ratio": 0.85,          # axial/capacity
        "capacity_kN": 5000,
        "description": "Elevated/underground rail support under dynamic train loads"
    },
    "Bridge": {
        "material": "Prestressed Concrete",
        "axial_load_range": (1000, 8000),
        "lateral_load_range": (50, 400),
        "vibration_range": (1, 30),
        "temperature_range": (5, 50),
        "strain_range": (200, 3500),
        "displacement_range": (0, 35),
        "failure_strain_threshold": 3000,
        "failure_load_ratio": 0.88,
        "capacity_kN": 9000,
        "description": "Highway/rail bridge pier under traffic and scour effects"
    },
    "Building Column": {
        "material": "Steel / RC",
        "axial_load_range": (300, 3000),
        "lateral_load_range": (5, 100),
        "vibration_range": (0.5, 20),
        "temperature_range": (10, 40),
        "strain_range": (100, 2000),
        "displacement_range": (0, 15),
        "failure_strain_threshold": 1800,
        "failure_load_ratio": 0.80,
        "capacity_kN": 3500,
        "description": "High-rise structural column under gravity and seismic loads"
    },
    "Mining Pillar": {
        "material": "Coal / Rock",
        "axial_load_range": (500, 6000),
        "lateral_load_range": (10, 250),
        "vibration_range": (1, 60),
        "temperature_range": (20, 60),
        "strain_range": (300, 5000),
        "displacement_range": (0, 50),
        "failure_strain_threshold": 4500,
        "failure_load_ratio": 0.90,
        "capacity_kN": 7000,
        "description": "Underground mine support pillar under overburden pressure"
    },
    "Offshore": {
        "material": "Marine Steel",
        "axial_load_range": (2000, 12000),
        "lateral_load_range": (100, 800),
        "vibration_range": (0.1, 15),
        "temperature_range": (2, 35),
        "strain_range": (200, 4000),
        "displacement_range": (0, 60),
        "failure_strain_threshold": 3500,
        "failure_load_ratio": 0.85,
        "capacity_kN": 14000,
        "description": "Offshore platform leg under wave, wind and corrosion effects"
    }
}


def generate_pillar_data(pillar_type: str, n_pillars: int = 5,
                         hours: int = 8760, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic time-series sensor data for a given pillar type.
    Includes gradual degradation and failure events.
    """
    np.random.seed(seed)
    cfg = PILLAR_CONFIGS[pillar_type]
    records = []

    for pillar_id in range(1, n_pillars + 1):
        # Each pillar has a unique degradation rate
        degradation_rate = np.random.uniform(0.00005, 0.0002)
        base_axial = np.random.uniform(*cfg["axial_load_range"])

        for t in range(0, hours, 6):  # every 6 hours
            # Time-based degradation factor
            degrade = 1 + degradation_rate * t

            # Sinusoidal + noise patterns (day/night cycles, train schedules)
            day_cycle = np.sin(2 * np.pi * t / 24)
            week_cycle = np.sin(2 * np.pi * t / (24 * 7))

            axial_load = min(
                base_axial * degrade + 200 * day_cycle + np.random.normal(0, 50),
                cfg["capacity_kN"]
            )
            lateral_load = (
                np.random.uniform(*cfg["lateral_load_range"]) +
                30 * abs(day_cycle) + np.random.normal(0, 5)
            )
            vibration = (
                np.random.uniform(*cfg["vibration_range"]) +
                5 * abs(day_cycle) + np.random.normal(0, 1)
            )
            temperature = (
                np.mean(cfg["temperature_range"]) +
                10 * day_cycle + 5 * week_cycle + np.random.normal(0, 1)
            )
            strain = (
                cfg["strain_range"][0] +
                (axial_load / cfg["capacity_kN"]) *
                (cfg["strain_range"][1] - cfg["strain_range"][0]) * degrade +
                np.random.normal(0, 30)
            )
            displacement = (
                (axial_load / cfg["capacity_kN"]) *
                cfg["displacement_range"][1] * degrade +
                np.random.normal(0, 0.5)
            )

            # ── Physics-based safety factor ──────────────────────────────
            # Based on: load ratio + strain ratio + lateral effect
            load_ratio = axial_load / cfg["capacity_kN"]
            strain_ratio = strain / cfg["failure_strain_threshold"]
            lateral_ratio = lateral_load / (cfg["lateral_load_range"][1] * 1.2)

            safety_factor = max(
                0.1,
                2.5 - 1.8 * load_ratio - 0.4 * strain_ratio - 0.3 * lateral_ratio
                + np.random.normal(0, 0.05)
            )

            # Binary failure flag: SF < 1.0 = failure
            failure = 1 if safety_factor < 1.0 else 0

            # Risk level
            if safety_factor >= 2.0:
                risk = "Safe"
            elif safety_factor >= 1.5:
                risk = "Monitor"
            elif safety_factor >= 1.0:
                risk = "Warning"
            else:
                risk = "Critical"

            records.append({
                "pillar_id": f"{pillar_type[:3].upper()}-P{pillar_id:02d}",
                "pillar_type": pillar_type,
                "timestamp": pd.Timestamp("2024-01-01") + pd.Timedelta(hours=t),
                "hour": t,
                "axial_load_kN": round(axial_load, 2),
                "lateral_load_kN": round(lateral_load, 2),
                "vibration_hz": round(vibration, 2),
                "temperature_c": round(temperature, 2),
                "strain_microstrain": round(strain, 2),
                "displacement_mm": round(displacement, 2),
                "load_ratio": round(load_ratio, 4),
                "safety_factor": round(safety_factor, 4),
                "failure": failure,
                "risk_level": risk
            })

    return pd.DataFrame(records)


def get_all_pillars_summary(n_pillars: int = 3, hours: int = 8760) -> pd.DataFrame:
    """Generate data for all pillar types combined."""
    frames = []
    for ptype in PILLAR_CONFIGS:
        df = generate_pillar_data(ptype, n_pillars=n_pillars, hours=hours)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
