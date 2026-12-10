"""Reader of the IFS ENS control forecasts (deep_lst/preprocessing/ifs_ens).

Values are stored as the source returns them: temperatures in degree Celsius, radiation and
precipitation accumulated since the initialisation (see the README next to the store).
"""

from deep_lst.stores.forecast_cube import ForecastCubeReader
from deep_lst.stores.time_axis import T1H


class IfsEnsControlReader(ForecastCubeReader):
    """Control member, initialisations at 00 and 12 UTC of 2024, leads 0 to 144 h every 3 h."""

    MODALITY_ID = "ifs_ens_control_2024"
    TIME_GRID = T1H
