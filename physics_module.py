import numpy as np
import torch
import torch.nn as nn

# ─────────────────────────────────────────────
# PHYSICS EQUATIONS PER PILLAR TYPE
# These are the governing failure criteria used
# as hard constraints in the PINN loss function
# ─────────────────────────────────────────────

class PhysicsModule:
    """
    Each pillar type has a compute_physics_residual() method.
    The PINN penalizes the model when it violates these equations.
    """

    @staticmethod
    def mohr_coulomb(normal_stress, shear_stress, cohesion=2.5, friction_angle=35.0):
        """
        Mohr-Coulomb failure criterion — used for Mining and RC pillars
        τ = c + σ * tan(φ)
        Residual = shear_stress - (c + normal_stress * tan(phi))
        """
        phi_rad = np.radians(friction_angle)
        tau_limit = cohesion + normal_stress * np.tan(phi_rad)
        return shear_stress - tau_limit  # < 0 = safe, > 0 = failure

    @staticmethod
    def euler_buckling(axial_load, elastic_modulus=30e6, moment_of_inertia=0.02,
                       length=10.0, end_condition=1.0):
        """
        Euler critical buckling load — used for Building Columns and Bridge
        P_cr = π² * E * I / (K * L)²
        Residual = axial_load - P_cr
        """
        k_length = end_condition * length
        p_cr = (np.pi ** 2 * elastic_modulus * moment_of_inertia) / (k_length ** 2)
        return axial_load - p_cr  # > 0 = buckling risk

    @staticmethod
    def fatigue_damage(stress_amplitude, n_cycles, stress_limit=300.0, slope=3.0):
        """
        Miner's Rule for fatigue — used for Metro Rail and Offshore
        D = Σ(n/N) where N = (S_limit / S_amp)^slope
        Residual = D - 1.0 (damage > 1 = failure)
        """
        n_to_failure = (stress_limit / (stress_amplitude + 1e-6)) ** slope
        damage = n_cycles / n_to_failure
        return damage - 1.0  # > 0 = fatigue failure

    @staticmethod
    def scour_depth_effect(water_velocity, pier_width=1.5, scour_coeff=2.0):
        """
        Bridge pier scour — HEC-18 simplified formula
        y_s = K * y_1 * Fr^0.43
        Returns normalized scour depth as failure indicator
        """
        froude = water_velocity / np.sqrt(9.81 * pier_width)
        scour = scour_coeff * pier_width * (froude ** 0.43)
        normalized = scour / (pier_width * 3.0)  # normalize to pillar width × safety factor
        return normalized - 1.0  # > 0 = critical scour

    @staticmethod
    def wave_force(wave_height, wave_period, diameter=1.2, water_depth=30.0,
                   cd=1.0, cm=2.0, rho=1025.0):
        """
        Morison equation — used for Offshore pillars
        F = 0.5 * Cd * ρ * D * u|u| + Cm * ρ * π/4 * D² * du/dt
        Returns force in kN
        """
        omega = 2 * np.pi / wave_period
        u_max = (wave_height / 2) * omega / np.tanh(omega * water_depth / 9.81 ** 0.5 + 1e-6)
        drag_force = 0.5 * cd * rho * diameter * u_max ** 2
        inertia_force = cm * rho * np.pi / 4 * diameter ** 2 * u_max * omega
        total_force = (drag_force + inertia_force) / 1000  # kN
        return total_force


# Physics residual per pillar type — used in PINN loss
PHYSICS_RESIDUAL_MAP = {
    "Metro Rail": "fatigue",
    "Bridge": "scour",
    "Building Column": "buckling",
    "Mining Pillar": "mohr_coulomb",
    "Offshore": "wave_force"
}


def compute_physics_residual(pillar_type: str, row: dict) -> float:
    """
    Given a pillar type and a data row, compute the physics residual.
    Used as the physics loss term in PINN training.
    """
    p = PhysicsModule()
    eq = PHYSICS_RESIDUAL_MAP.get(pillar_type, "fatigue")

    if eq == "fatigue":
        amp = row.get("strain_microstrain", 500) * 0.1  # convert to stress estimate
        cycles = row.get("hour", 1000) / 6  # readings → cycles
        return p.fatigue_damage(amp, cycles)

    elif eq == "buckling":
        load = row.get("axial_load_kN", 1000)
        return p.euler_buckling(load)

    elif eq == "mohr_coulomb":
        normal = row.get("axial_load_kN", 1000) / 100
        shear = row.get("lateral_load_kN", 50) / 100
        return p.mohr_coulomb(normal, shear)

    elif eq == "scour":
        vel = row.get("lateral_load_kN", 100) / 50  # proxy for water velocity
        return p.scour_depth_effect(vel)

    elif eq == "wave_force":
        h = row.get("displacement_mm", 2.0) * 0.5  # proxy for wave height
        return p.wave_force(h, wave_period=8.0)

    return 0.0
