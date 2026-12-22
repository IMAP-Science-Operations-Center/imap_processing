"""Bitwise flagging."""

from enum import IntFlag


class FlagNameMixin(IntFlag):
    """Modifies flags for Python versions < 3.11."""

    @property
    def name(self) -> str:
        """
        Override the default name property to handle combined flags.

        Returns
        -------
        combined_name : str
            The combined name of the individual flags.
        """
        if self._name_ is not None:
            return self._name_

        members = [member for member in self.__class__ if member & self == member]
        return "|".join(str(m).split(".", 1)[-1] for m in members if m != 0x0)


class CommonFlags(FlagNameMixin):
    """Common quality flags."""

    NONE = 0x0
    INF = 2**0  # bit 0, Infinite value
    NEG = 2**1  # bit 1, Negative value


class ENAFlags(FlagNameMixin):
    """Common ENA flags."""

    BADSPIN = 2**2  # bit 2, Bad spin


class ImapDEOutliersUltraFlags(FlagNameMixin):
    """IMAP Ultra flags."""

    NONE = CommonFlags.NONE
    FOV = 2**0  # bit 0
    PHCORR = 2**1  # bit 1
    COINPH = 2**2  # bit 2 # Event validity
    INVALID_ENERGY = 2**3  # bit 3
    DURINGREPOINT = 2**4  # bit 4 # event during a repointing
    BACKTOF = 2**5  # bit 5 # Back TOF outlier
    AUXOUTLIER = 2**6  # bit 6 # Event time is outside of aux dataset range.


class ImapHkUltraFlags(FlagNameMixin):
    """IMAP Ultra flags."""

    NONE = CommonFlags.NONE
    INF = CommonFlags.INF  # bit 0
    NEG = CommonFlags.NEG  # bit 1
    BADSPIN = ENAFlags.BADSPIN  # bit 2
    FLAG1 = 2**3  # bit 3


class ImapAttitudeUltraFlags(FlagNameMixin):
    """IMAP Ultra flags."""

    NONE = CommonFlags.NONE
    SPINRATE = 2**0  # bit 0
    AUXMISMATCH = 2**1  # bit 1 # aux packet does not match Universal Spin Table
    SPINPHASE = 2**2  # bit 2 # spin phase flagged by Universal Spin Table
    SPINPERIOD = 2**3  # bit 3 # spin period flagged by Universal Spin Table


class ImapRatesUltraFlags(FlagNameMixin):
    """IMAP Ultra Rates flags."""

    NONE = CommonFlags.NONE
    HIGHRATES = 2**0  # bit 0
    FIRSTSPIN = 2**1  # bit 1
    LASTSPIN = 2**2  # bit 2
    PARTIALSPIN = 2**2  # bit 2


class ImapDEScatteringUltraFlags(FlagNameMixin):
    """IMAP Ultra Scattering flags."""

    NONE = CommonFlags.NONE
    ABOVE_THRESHOLD = 2**0  # bit 0
    NAN_PHI_OR_THETA = 2**1  # bit 1


class ImapPSETUltraFlags(FlagNameMixin):
    """IMAP Ultra Rates flags."""

    NONE = CommonFlags.NONE
    EARTH_FOV = 2**0  # bit 0


class ImapInstrumentUltraFlags(FlagNameMixin):
    """IMAP Ultra flags using other instruments."""

    NONE = CommonFlags.NONE


class ImapLoFlags(FlagNameMixin):
    """IMAP Lo flags."""

    NONE = CommonFlags.NONE
    INF = CommonFlags.INF  # bit 0
    NEG = CommonFlags.NEG  # bit 1
    BADSPIN = ENAFlags.BADSPIN  # bit 2
    FLAG2 = 2**3  # bit 3


class HitFlags(
    FlagNameMixin,
):
    """Hit flags."""

    NONE = CommonFlags.NONE
    INF = CommonFlags.INF  # bit 0
    NEG = CommonFlags.NEG  # bit 1
    FLAG3 = 2**2  # bit 2


class SWAPIFlags(
    FlagNameMixin,
):
    """SWAPI flags."""

    NONE = CommonFlags.NONE
    INF = CommonFlags.INF  # bit 0
    NEG = CommonFlags.NEG  # bit 1
    SWP_PCEM_COMP = 2**2  # bit 2
    SWP_SCEM_COMP = 2**3  # bit 3
    SWP_COIN_COMP = 2**4  # bit 4
    OVR_T_ST = 2**5  # bit 5
    UND_T_ST = 2**6  # bit 6
    PCEM_CNT_ST = 2**7  # bit 7
    SCEM_CNT_ST = 2**8  # bit 8
    PCEM_V_ST = 2**9  # bit 9
    PCEM_I_ST = 2**10  # bit 10
    PCEM_INT_ST = 2**11  # bit 11
    SCEM_V_ST = 2**12  # bit 12
    SCEM_I_ST = 2**13  # bit 13
    SCEM_INT_ST = 2**14  # bit 14
    PCEM_RATE_MITIGATION_ST = (
        2**15
    )  # bit 15: PCEM voltage dipping mode is active, so CEM voltage
    # is lowered to protect CEM from high counts
    SCEM_RATE_MITIGATION_ST = (
        2**16
    )  # bit 16: SCEM voltage dipping mode is active, so CEM voltage
    # is lowered to protect CEM from high counts
    MACRO_RUNNING = 2**17  # bit 17: Gain Test macro is running, so CEM voltages
    # are varying and not optimized


class SWAPIIALiRTFlags(FlagNameMixin):
    """SWAPI I-ALiRT quality flags, from the SWP_IAL packet status bits."""

    NONE = CommonFlags.NONE
    INVALID = 2**0  # bit 0, I_ALIRT_STATUS is INVALID (not in HVSCI)
    PCEM_RATE_MITIGATION = 2**1  # bit 1, PCEM countrate mitigation monitor ACTIVE
    SCEM_RATE_MITIGATION = 2**2  # bit 2, SCEM countrate mitigation monitor ACTIVE
    MACRO_RUNNING = 2**3  # bit 3, current running macro is not NO_MACRO


class GLOWSL1bFlags(FlagNameMixin):
    """Glows L1b flags."""

    NONE = CommonFlags.NONE
    IS_CLOSE_TO_UV_SOURCE = 2**0  # Is the bin close to a UV source.
    IS_INSIDE_EXCLUDED_REGION = 2**1  # Is the bin inside an excluded sky region.
    IS_EXCLUDED_BY_INSTR_TEAM = 2**2  # Is the bin excluded by the instrument team.
    IS_SUSPECTED_TRANSIENT = 2**3  # Is the bin a suspected transient.


class SweL1bFlags(FlagNameMixin):
    """SWE L1b flags."""

    NONE = CommonFlags.NONE
    INF = CommonFlags.INF
    NEG = CommonFlags.NEG
    LAST_CAL_INTERVAL = (
        2**2
    )  # bit 2, counter values extrapolated using last two cal entries


class ImapHiL1bDeFlags(FlagNameMixin):
    """IMAP Hi L1B Direct Event CCSDS packet quality flags."""

    NONE = CommonFlags.NONE
    PACKET_FULL = 2**0  # bit 0, packet contained 664 events (max capacity)
    BAD_ESA_VOLTAGE = 2**1  # bit 1, ESA voltage didn't match any esa_energy_step
    BADSPIN = ENAFlags.BADSPIN  # bit 2, packet contained events from an invalid spin
    BAD_DETECTOR_VOLTAGE = (
        2**3
    )  # bit 3, detector HV deviated from the pointing's reference voltages


class ImapHiL1bDeEventFlags(FlagNameMixin):
    """IMAP Hi L1B Direct Event per-event quality flags."""

    NONE = CommonFlags.NONE
    FLYBACK = 2**0  # bit 0, event occurred during the ESA voltage flyback
    END_OF_ESA_STEP = 2**1  # bit 1, event in the last 30 ms of the ESA step


class ImapCodiceL1aFlags(FlagNameMixin):
    """IMAP CoDICE quality flags for gain test and MCP operation."""

    NONE = CommonFlags.NONE
    GAIN_TEST = 2**0  # bit 0, Gain test in progress
    MCP_CURRENT = 2**1  # bit 1, MCP current mitigation was active. Not implemented yet.
    # Skip bit 2 because it's already used for PRELIMINARY_MAG in L3.
    MISSING_HK = 2**3  # Bit 3, HK data is missing for this event.
    NO_RTS_DATA = 2**4  # Bit 4, No RTS data for this event.
    # RTS packets are only created when there is an RTS running so we do
    # Not expect to have RTS data for every event.
