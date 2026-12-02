import pytest

from analytics.court import CourtCalibration
from synthetic import make_calibration


@pytest.fixture
def calib() -> CourtCalibration:
    return make_calibration()
