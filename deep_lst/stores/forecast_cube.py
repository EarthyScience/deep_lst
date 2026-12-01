"""Reader of a forecast store: one struct array data[time, step, lat, lon] per store.

A forecast store has the layout of a product store (deep_lst/stores/cube.py) with one more
dimension, the lead time:

    data      (time, step, lat, lon)  one struct field per variable, sharded along time
    step      (n_leads,)              lead time in hours
    lat, lon  coordinates of the cell centres
    _indices  one row (0, time index) per written initialisation

The time index is the initialisation of the forecast on the time axis of the store. The valid
time of lead step[k] is the time index plus step[k] hours. Everything the reader returns has a
lead axis before the variable axis.
"""

import numpy as np
import zarr

from deep_lst.stores.cube import CubeReader


class ForecastCubeReader(CubeReader):
    """Reads a (time, step, lat, lon) forecast store with plain zarr.

    Subclasses set the same class attributes as for CubeReader.

    Attributes:
        lead_hours: Lead time of every position along the step dimension, in hours. (n_leads,)
    """

    def __init__(self, store):
        super().__init__(store)
        self.lead_hours = zarr.open_array(str(self.store / "step"), mode="r")[:]

    def get_data_single(self, spatial_idx, time_idx):
        """All lead times of one cell and one initialisation.

        Returns:
            float32 array (n_leads, n_variables), NaN where the store has no value.
        """
        lat_index, lon_index = self.spatial_grid.rows_to_lat_lon_index(spatial_idx)
        stored = self.data_arr[int(time_idx), :, int(lat_index), int(lon_index)]
        return self.decode(np.asarray(stored))

    def get_data_multi(self, indices):
        """All lead times for several (spatial index, time index) pairs.

        Returns:
            float32 array (n, n_leads, n_variables) in the order of the pairs.
        """
        indices = np.asarray(indices, dtype=np.int64).reshape(-1, 2)
        lat_index, lon_index = self.spatial_grid.rows_to_lat_lon_index(indices[:, 0])
        leads = np.arange(self.lead_hours.size)
        stored = self.data_arr.vindex[indices[:, 1, None], leads[None, :], lat_index[:, None], lon_index[:, None]]
        return self.decode(stored)

    def get_data_series(self, spatial_indices, time_start, time_stop):
        """All lead times of several cells over a range of initialisations.

        Returns:
            float32 array (n_cells, time_stop - time_start, n_leads, n_variables).
        """
        spatial_indices = np.asarray(spatial_indices, dtype=np.int64)
        lat_index, lon_index = self.spatial_grid.rows_to_lat_lon_index(spatial_indices)
        leads = np.arange(self.lead_hours.size)
        n_steps = time_stop - time_start
        shape = (spatial_indices.size, n_steps, leads.size, len(self.variables))
        series = np.empty(shape, dtype=np.float32)
        for block_start, block_stop in self.shard_blocks(time_start, time_stop):
            steps = np.arange(block_start, block_stop)
            stored = self.data_arr.vindex[
                steps[:, None, None], leads[None, None, :], lat_index[None, :, None], lon_index[None, :, None]
            ]
            decoded = self.decode(stored)  # (steps, cells, leads, variables)
            series[:, block_start - time_start : block_stop - time_start] = decoded.swapaxes(0, 1)
        return series

    def spatial_chunks(self):
        """The grid cut along the inner chunks of the store, as CubeReader.spatial_chunks."""
        n_lat, n_lon = self.spatial_grid.shape
        chunk_lat, chunk_lon = self.data_arr.chunks[2:]
        rectangles = []
        for lat_start in range(0, n_lat, chunk_lat):
            for lon_start in range(0, n_lon, chunk_lon):
                lat_slice = slice(lat_start, min(lat_start + chunk_lat, n_lat))
                lon_slice = slice(lon_start, min(lon_start + chunk_lon, n_lon))
                rectangles.append((lat_slice, lon_slice))
        return rectangles

    def get_data_box(self, lat_slice, lon_slice, time_start, time_stop, variables=None):
        """Values of a rectangle of cells over a range of initialisations.

        Returns:
            float32 array (time_stop - time_start, n_leads, n_lat, n_lon, n_variables).
        """
        stored = self.data_arr[time_start:time_stop, :, lat_slice, lon_slice]
        return self.decode(stored, variables)
