"""The IFS control forecast of one init as hourly forcing, in the units of the ERA5 stores.

The store ifs_ens_control_2024.zarr (deep_lst/preprocessing/ifs_ens/extraction.py) keeps the
values as the source gives them, at the leads 0, 3, ... 144 h. The model reads hourly ERA5 and
ERA5-Land. Three steps turn one forecast into such a series, on the hours init ... init + 144:

1. Units of the stores: temperatures °C -> K, precipitation mm -> m. Radiation is J m-2 in both.
2. Accumulated variables (ssrd, strd, tp) are totals since the init. The total of the 3 hours
   that end at lead L is value(L) - value(L - 3). A negative difference is rounding of the
   source (GRIB packing: at most 4096 J m-2 for ssrd, 0.008 mm for tp, measured on 2024
   inits over Africa) and is set to 0.
3. The 3-hourly values are filled back to hourly with deep_lst/preprocessing/
   forcing_disaggregation.py, as for the degraded ERA5 of arm A': instantaneous variables
   linear between the leads, so the hours init + 1 and init + 2 lie between lead 0 (the
   forecast's own initial state) and lead 3; 3-hour totals shared among their hours, ssrd by
   the sun's height.

The init must lie on the 3-hour grid (00 and 12 UTC do), so that the leads are the stamps of
the disaggregation.
"""

import numpy as np

from deep_lst.preprocessing.forcing_disaggregation import (
    ACCUMULATED,
    INSTANTANEOUS,
    SOLAR_WEIGHTED,
    STEP_HOURS,
    disaggregate_accumulated,
    disaggregate_instantaneous,
)

KELVIN_OFFSET = 273.15
CELSIUS_VARIABLES = ("t2m", "d2m", "stl1", "stl2", "skt")
MILLIMETRE_VARIABLES = ("tp",)


def to_store_units(values, variable):
    """Values in the units of the IFS store -> the units of the ERA5 and ERA5-Land stores."""
    values = np.asarray(values, dtype=np.float64)
    if variable in CELSIUS_VARIABLES:
        return values + KELVIN_OFFSET
    if variable in MILLIMETRE_VARIABLES:
        return values / 1000.0
    return values


def step_totals(run_totals):
    """Totals since the init -> the total of the step that ends at each lead.

    Args:
        run_totals: (..., n_leads), lead 0 first, one step between two leads.

    Returns:
        (..., n_leads). NaN at lead 0, which ends no step; negative differences set to 0.
    """
    run_totals = np.asarray(run_totals, dtype=np.float64)
    totals = np.full(run_totals.shape, np.nan)
    totals[..., 1:] = np.maximum(np.diff(run_totals, axis=-1), 0.0)
    return totals


def hourly_forcing(lead_values, variable, init_hour, weights=None):
    """One forecast of one variable -> hourly values on init_hour ... init_hour + last lead.

    Args:
        lead_values: Values at the leads 0, 3, 6, ... in the units of the IFS store.
            (..., n_leads)
        variable: Name of the variable (as in the ERA5 stores).
        init_hour: T1H index of the init; a multiple of 3.
        weights: shortwave_weights of the same cells for the hours init_hour ... init_hour +
            last lead, (..., n_hours); needed for ssrd, not used otherwise.

    Returns:
        (..., n_hours) in the units of the ERA5 stores, n_hours = 3 * (n_leads - 1) + 1.
        Position 0 is the init: the value of lead 0 for an instantaneous variable, NaN for an
        accumulated one.
    """
    if init_hour % STEP_HOURS != 0:
        raise ValueError(f"init hour {init_hour} is not on the {STEP_HOURS}-hour grid of the leads")
    physical = to_store_units(lead_values, variable)
    n_hours = STEP_HOURS * (physical.shape[-1] - 1) + 1
    if variable in INSTANTANEOUS:
        return disaggregate_instantaneous(physical, init_hour, n_hours)
    if variable in ACCUMULATED:
        totals = step_totals(physical)
        if variable not in SOLAR_WEIGHTED:
            return disaggregate_accumulated(totals, init_hour, n_hours)
        if weights is None:
            raise ValueError(f"{variable!r} is shared among the hours by the sun's height and needs weights")
        return disaggregate_accumulated(totals, init_hour, n_hours, weights)
    raise ValueError(f"{variable!r} is neither in INSTANTANEOUS nor in ACCUMULATED")
