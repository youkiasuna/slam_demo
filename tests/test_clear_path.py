import numpy as np

from mapping.occupancy import OCCUPIED, FREE, GridSpec, MapperParams, OccupancyMapper
from nav.live_mapper import clear_driven_path


def test_clear_driven_path_only_near_path():
    spec = GridSpec(0.05, (-1.0, -1.0), (40, 40))
    m = OccupancyMapper(spec, MapperParams())
    m.logodds[:] = m.params.occupied_threshold + 1.0
    records = [(None, None, np.array([0.0, 0.0]), 0.0, 0.0), (None, None, np.array([0.3, 0.0]), 0.3, 1.0)]
    clear_driven_path(m, records, 0.10)
    g = m.grid()
    cell = lambda x, y: g[int((y + 1.0) / 0.05), int((x + 1.0) / 0.05)]
    assert cell(0.01, 0.01) == FREE and cell(0.31, 0.01) == FREE
    assert cell(0.01, 0.31) == OCCUPIED and cell(-0.5, 0.0) == OCCUPIED
    before = m.grid()
    clear_driven_path(m, records, 0.0)
    assert np.array_equal(before, m.grid())
