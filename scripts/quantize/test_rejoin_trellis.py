# SPDX-License-Identifier: Apache-2.0
"""dsv41q.exl3.rejoin_trellis (CPU only): a gate/up trellis stored as S output-channel slices [S, in/16, out/(16 S), 16K]
comes back as the unsplit [in/16, out/16, 16K], tile for tile; a 3D trellis passes through untouched.
  python3 -m pytest scripts/quantize/test_rejoin_trellis.py -q
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dsv41q.exl3 import rejoin_trellis  # noqa: E402


def split(t, s):
    """The channel split as a drinkme pack stores it: slice r holds tile columns [r n, (r + 1) n)."""
    n = t.shape[1] // s
    return torch.stack([t[:, r * n:(r + 1) * n] for r in range(s)])


@pytest.mark.parametrize("s, k", [(2, 3), (2, 2), (3, 4)])
def test_split_then_rejoin_is_the_original(s, k):
    t = torch.randint(-2**15, 2**15, (20, 18, 16 * k), dtype=torch.int16)      # 320 x 288 weights, 18 = 2 x 9 = 3 x 6
    j = rejoin_trellis(split(t, s))
    assert j.shape == t.shape and j.is_contiguous() and torch.equal(j, t)


def test_real_shape_tiles_land_in_their_columns():
    t = torch.arange(320 * 144 * 48, dtype=torch.int32).view(320, 144, 48).to(torch.int16)
    h = split(t, 2)
    assert list(h.shape) == [2, 320, 72, 48]                                  # Avifenesh's w1 / w3 at K3
    j = rejoin_trellis(h)
    assert torch.equal(j[:, :72], h[0]) and torch.equal(j[:, 72:], h[1]) and torch.equal(j, t)


def test_a_plain_reshape_is_not_the_inverse():
    t = torch.randint(-2**15, 2**15, (320, 144, 48), dtype=torch.int16)
    assert not torch.equal(split(t, 2).reshape(320, 144, 48), t)


def test_3d_passes_through():
    t = torch.randint(-2**15, 2**15, (144, 320, 48), dtype=torch.int16)      # a w2 trellis
    assert rejoin_trellis(t) is t
