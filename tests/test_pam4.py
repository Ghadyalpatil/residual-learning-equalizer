import numpy as np

from rnc import pam4


def test_slicer_boundaries():
    y = np.array([-3.5, -2.01, -1.99, -0.01, 0.01, 1.99, 2.01, 9.0])
    assert pam4.slice_pam4(y).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]


def test_gray_adjacent_levels_differ_by_one_bit():
    for a in range(3):
        assert np.sum(pam4.GRAY_BITS[a] != pam4.GRAY_BITS[a + 1]) == 1


def test_ber_ser_noiseless():
    rng = np.random.default_rng(1)
    tx = pam4.random_symbols(1000, rng)
    assert pam4.ber(tx, tx) == 0.0 and pam4.ser(tx, tx) == 0.0


def test_adjacent_error_is_one_bit():
    tx = np.array([1]); rx = np.array([2])
    assert pam4.ber(tx, rx) == 0.5 and pam4.ser(tx, rx) == 1.0
