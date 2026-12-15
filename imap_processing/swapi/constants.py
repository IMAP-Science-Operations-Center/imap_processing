"""Constants for SWAPI processing."""

from enum import Enum

from scipy.constants import e, electron_mass, physical_constants, proton_mass

NUM_PACKETS_PER_SWEEP = 12
NUM_ENERGY_STEPS = 72
SWEEP_CADENCE_SECONDS = 12.0
# count accumulation time at the end of each ESA step, in seconds
SWAPI_LIVETIME = 0.145

# Revised SWAPI ESA k-factor (E_beam = k |V|) from high-resolution SIMION
# simulations (Q ~ 1.89 eV/V at theta = 0). Used by the forward model for
# ESA energies, passband normalization and central-speed conversions.
SIMION_K_FACTOR = 1.89
# Nominal k-factor; L2's esa_energy was written with it and has to be divided
# by it to recover the ESA voltage.
NOMINAL_K_FACTOR = 1.93

# Raw MACRO_RUNNING value indicating the gain test macro is running
MACRO_RUNNING_GAIN_TEST_VALUE = 5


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
    """

    mass_kg: float
    charge_c: float

    PROTON = (proton_mass, 1)
    ALPHA = (physical_constants["alpha particle mass"][0], 2)
    # singly ionized helium: an alpha particle plus one electron
    HELIUM_PLUS = (physical_constants["alpha particle mass"][0] + electron_mass, 1)

    def __init__(self, mass_kg: float, charge_e: int) -> None:
        self.mass_kg = mass_kg
        self.charge_c = charge_e * e
