import pytest

import plan


def test_topology_at_512_matches_spec():
    patch, n = plan.plan_topology([512, 512])
    assert patch == [512, 512] and n == 7
    feats, strides = plan.features_and_strides(n)
    assert feats == [32, 64, 128, 256, 512, 512, 512, 512]
    assert strides == [1] + [2] * 7


def test_topology_pads_to_divisible():
    patch, n = plan.plan_topology([510, 500])
    assert all(p % 2 ** n == 0 for p in patch) and all(p >= s for p, s in zip(patch, [510, 500]))
    assert min(patch) / 2 ** n >= 4


def test_batch_size_rule():
    hw = 512 * 512
    assert plan.batch_size_for(5 * hw, hw) == 2          # minimum 2
    assert plan.batch_size_for(80 * hw, hw) == 4         # 5% of 80 images
    assert plan.batch_size_for(79 * hw, hw) == 3


def _cases(n_specimens=7, per=2):
    cases, spec = [], {}
    for s in range(n_specimens):
        for j in range(per):
            c = f"vol{s * per + j:03d}"
            cases.append(c)
            spec[c] = f"mouse{s}"
    return cases, spec


def test_splits_grouped_disjoint_and_cover():
    cases, spec = _cases()
    test = ["vol000", "vol001"]                          # all of mouse0
    tv, te, folds = plan.make_splits(cases, spec, test, 5, seed=1)
    assert te == test and set(tv) == set(cases) - set(test)
    vals = [c for f in folds for c in f["val"]]
    assert sorted(vals) == sorted(tv)
    for f in folds:
        assert {spec[c] for c in f["val"]}.isdisjoint({spec[c] for c in f["train"]})
    assert plan.make_splits(cases, spec, test, 5, seed=1) == (tv, te, folds)   # deterministic


def test_splits_reject_bad_input():
    cases, spec = _cases()
    with pytest.raises(ValueError, match="specimens of the test set"):
        plan.make_splits(cases, spec, ["vol000"], 5)       # mouse0 half in test
    with pytest.raises(ValueError, match="too few"):
        plan.make_splits(cases, spec, ["vol000", "vol001", "vol002", "vol003"], 6)
    with pytest.raises(ValueError, match="no entry"):
        plan.make_splits(cases + ["vol999"], spec, [], 5)
    with pytest.raises(ValueError, match="not found"):
        plan.make_splits(cases, spec, ["nope"], 5)
