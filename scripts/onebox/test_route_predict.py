"""Pure parts of route_predict.py on synthetic data (CPU): python3 -m pytest scripts/onebox/test_route_predict.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import route_predict as rp  # noqa: E402


def test_gate_scores_match_the_official_selection():
    torch.manual_seed(0)
    x, w, b = torch.randn(5, 16), torch.randn(8, 16), torch.randn(8)
    ref = torch.nn.functional.softplus(x @ w.T).sqrt() + b              # sqrtsoftplus, temp 1
    assert torch.allclose(rp.gate_scores(x, w, b, "sqrtsoftplus", 1.0), ref, atol=1e-5)
    assert torch.allclose(rp.gate_scores(x, w, b, "sigmoid", 2.0), (x @ w.T / 2.0).sigmoid() + b, atol=1e-5)


def test_static_resident_ranks_share_per_byte():
    prior = [[0.9, 0.1, 0.5], [0.2, 0.8, 0.05]]
    sizes = [[10, 10, 10], [10, 30, 10]]
    res = rp.static_resident(prior, sizes, 30)
    # per byte: L0e0 .09, L0e2 .05, L1e1 .0267, L1e0 .02, L0e1 .01 -> L0e0 + L0e2 (20), L1e1 (30) does not fit, L1e0 (30)
    assert res[0].tolist() == [True, False, True]
    assert res[1].tolist() == [True, False, False]
    res = rp.static_resident(prior, sizes, 50)                # now L1e1 fits after L0e0 + L0e2
    assert res[1].tolist() == [False, True, False] and res[0].tolist() == [True, False, True]


def test_score_counts_recall_coverage_and_waste():
    actual = torch.tensor([[0, 1], [2, 3]])                 # k = 2, N = 2
    pred = torch.tensor([[1, 4, 5, 6, 7, 8, 9, 10] + list(range(11, 27)),
                         [3, 2, 0, 6, 7, 8, 9, 10] + list(range(11, 27))])
    resident = torch.zeros(32, dtype=torch.bool)
    resident[0] = True                                       # expert 0 is cached
    size = torch.full((32,), 100, dtype=torch.int64)
    sc = rp.Score()
    sc.add(pred, actual, resident, size)
    r = sc.report(tokens=2, k=2)
    # real ids 0,1,2,3; misses 1,2,3 (0 is resident)
    assert sc.miss == 3 and r["miss_rate"] == 0.75
    # @6: row0 guesses 1,4,5,6,7,8 -> hits 1; row1 guesses 3,2,0,6,7,8 -> hits 2,3: 3 of 4 real ids
    assert r["recall"][6] == 0.75
    assert r["miss_coverage"][6] == 1.0                      # misses 1,2,3 all guessed
    # waste @6: row0 4,5,6,7,8 (5 not resident, unused) + row1 6,7,8 (0 is resident, not waste) = 8 x 100 B / 2 tokens
    assert sc.waste_bytes[6] == 800


def test_score_valid_mask_and_short_guess():
    actual = torch.tensor([[0, 1], [2, 3], [4, 5]])
    prev = torch.tensor([[9, 9], [0, 1], [2, 5]])
    resident = torch.zeros(16, dtype=torch.bool)
    size = torch.ones(16, dtype=torch.int64)
    sc = rp.Score()
    sc.add(prev, actual, resident, size, valid=torch.tensor([False, True, True]))
    r = sc.report(tokens=3, k=2)
    assert sc.n == 4                                          # the first row is dropped
    assert r["recall"] == {}                                  # a 2-wide guess has no @6 or wider
    assert sc.hit == {m: 0 for m in rp.M_LIST}


def test_prev_position_masks_sequence_starts():
    actual = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]])
    prev, valid = rp.prev_position(actual, [0, 2, 4])
    assert prev[1].tolist() == [1, 2] and prev[3].tolist() == [5, 6]
    assert valid.tolist() == [False, True, False, True]


def test_add_union_counts_repeats_once():
    actual = torch.tensor([[0, 1], [2, 3]])
    a = torch.tensor([[1, 5, 6], [2, 7, 8]])
    b = torch.tensor([[5, 9, 10], [3, 2, 11]])               # 5 and 2 repeat across the two guesses
    resident = torch.zeros(16, dtype=torch.bool)
    resident[0] = True
    size = torch.full((16,), 10, dtype=torch.int64)
    sc = rp.Score()
    sc.add_union([a, b], actual, resident, size, 12)
    r = sc.report(tokens=2, k=2)
    assert r["recall"][12] == 0.75 and r["miss_coverage"][12] == 1.0          # 1, 2, 3 found; 0 is resident
    # waste: row0 {5,6,9,10} (1 used), row1 {7,8,11} (2,3 used) -> 7 records x 10 B
    assert sc.waste_bytes[12] == 70
