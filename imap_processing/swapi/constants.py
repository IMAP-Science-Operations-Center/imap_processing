"""Constants for SWAPI processing."""

from enum import Enum

from scipy import constants

NUM_PACKETS_PER_SWEEP = 12
NUM_ENERGY_STEPS = 72
SWEEP_CADENCE_SECONDS = 12.0

# Revised SWAPI ESA k-factor (E_beam = k |V|) from high-resolution SIMION
# simulations (Q ~ 1.89 eV/V at theta = 0). Used by the forward model for
# ESA energies, passband normalization and central-speed conversions.
SIMION_K_FACTOR = 1.89
# Nominal k-factor; L2's esa_energy was written with it and has to be divided
# by it to recover the ESA voltage.
NOMINAL_K_FACTOR = 1.93

PROTON_CHARGE_C = constants.e
PROTON_MASS_KG = constants.proton_mass
ALPHA_PARTICLE_MASS_KG = constants.physical_constants["alpha particle mass"][0]
HELIUM_PLUS_MASS_KG = ALPHA_PARTICLE_MASS_KG + constants.electron_mass
BOLTZMANN_CONSTANT_J_PER_K = constants.k
METERS_PER_KILOMETER = 1_000


class Species(Enum):
    """
    Ion species whose SWAPI response is modeled.

    Parameters
    ----------
    mass_kg : float
        Ion mass in kg.
    charge_e : int
        Ion charge in elementary charges.

    Attributes
    ----------
    mass_kg : float
        Ion mass in kg.
    charge_c : float
        Ion charge in C.
    mass_per_charge : float
        Ion mass per charge in proton masses per elementary charge.
    """

    mass_kg: float
    charge_c: float
    mass_per_charge: float

    PROTON = (PROTON_MASS_KG, 1)
    ALPHA = (ALPHA_PARTICLE_MASS_KG, 2)
    HELIUM_PLUS = (HELIUM_PLUS_MASS_KG, 1)

    def __init__(self, mass_kg: float, charge_e: int) -> None:
        self.mass_kg = mass_kg
        self.charge_c = charge_e * PROTON_CHARGE_C
        self.mass_per_charge = mass_kg / PROTON_MASS_KG / charge_e
