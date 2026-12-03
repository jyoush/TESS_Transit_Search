import numpy as np

from analysis.persisting.examine import shape, source_offsets

PERIOD, EPOCH, DURATION = 2.0, 1.0, 0.1


def test_source_is_found_on_the_sky_whatever_way_each_sector_is_turned():
    """A neighbour 20 arcseconds east dims by 1% of the light, in two sectors whose
    detector columns point east and north."""
    time = np.concatenate([np.arange(0, 20, 0.002), np.arange(100, 120, 0.002)])
    sector = np.repeat([1, 2], len(time) // 2)
    dimmed = np.abs((time - EPOCH + PERIOD / 2) % PERIOD - PERIOD / 2) < DURATION / 2
    east = -20 / 21 * 0.01 * dimmed  # the photocentre moves away from the source, in pixels
    lc = dict(time=time, sector=sector, column=np.where(sector == 1, east, 0),
              row=np.where(sector == 2, east, 0))
    to_sky = 21 * np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]]])
    offsets = source_offsets(lc, (PERIOD, EPOCH, DURATION), to_sky) / 0.01
    assert np.allclose(offsets, [[20, 0], [20, 0]])


def test_shape_tells_a_box_from_a_v():
    time = np.arange(0, 40, 0.002)
    x = np.abs((time - EPOCH + PERIOD / 2) % PERIOD - PERIOD / 2)
    box = dict(time=time, flux=1 - 0.01 * (x < DURATION / 2))
    v = dict(time=time, flux=1 - 0.01 * np.clip(1 - x / (DURATION / 2), 0, 1))
    assert shape(box, PERIOD, EPOCH, DURATION)[1] > 0.85
    assert shape(v, PERIOD, EPOCH, DURATION)[1] < 0.1
    assert abs(shape(v, PERIOD, EPOCH, DURATION)[0] - DURATION * 24) < 0.2
