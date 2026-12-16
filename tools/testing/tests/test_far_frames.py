"""The reader of a stage's frame record, as `far_under_median` applies it (FARFRAME-1)."""

import pytest

from pluralis.testing.reference import far_under_median


@pytest.mark.unit
@pytest.mark.assertion("FARFRAME-1")
@pytest.mark.parametrize(
    ("cosines", "median", "deviation", "far"),
    [
        ([0.996, 0.7106, 0.997, 0.994, 0.94, 0.995, 0.93, 0.997, 0.996, 0.995, 0.996], 0.995, 0.001, (1, 6)),
        ([0.9997, 0.9996, 0.9998, 0.9997, 0.9897, 0.9996, 0.9998, 0.9997, 0.9997], 0.9997, 0.0001, (4,)),
    ],
    ids=["far-frames-either-side-of-sixty", "a-tails-narrow-spread"],
)
def test_a_frame_more_than_sixty_deviations_under_its_stages_median_is_named(cosines, median, deviation, far):
    """The frames whose cosine sits more than 60 median absolute deviations under their stage's median, in order, and
    no other, with the median and the deviation the record keeps. In the first stage the deviation is 0.001 by hand, so
    0.7106 and 0.93, 284 and 65 deviations under, are named and 0.94, 55 under, is not; on the tail it is 0.0001, so a
    frame 0.01 under is named, which one distance in cosine for every stage, set for a stage of wider spread, would
    pass. A reader that names only the lowest frame, centres on the mean, scales by another spread or sets the distance
    at other than 55 to 65 deviations names other frames, and one that keeps another median or deviation misreports
    the stage."""
    found = far_under_median(cosines)
    assert found.frames == far
    # why: the deviation is a difference of two cosines near 1, which float64 rounds by about 1e-17
    assert (found.median, found.deviation) == pytest.approx((median, deviation), abs=1e-12)
