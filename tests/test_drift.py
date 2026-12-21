import numpy as np
import pytest
from src.monitoring import psi, drift_detected

def test_same_distribution():
    assert psi(np.arange(100),np.arange(100)) == 0

def test_zero_counts_finite():
    assert np.isfinite(psi([0]*50,[10]*50))
    assert psi([0]*50,[10]*50) > .2
    assert psi([0]*50,[-10]*50) > .2

def test_boundary():
    assert not drift_detected([0.19,.2],.2)
    assert drift_detected([np.nextafter(.2,1)],.2)

@pytest.mark.parametrize("current",[[],[np.nan]])
def test_bad_input(current):
    with pytest.raises(ValueError):
        psi([1,2],current)
