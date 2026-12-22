"""step3_quiet.near (v3.3): the samples around every spot, a block of spots at a time. All at once, a loose pair of
fly-overs near busy airports needed more than 14 GB (100,000 spots with thousands of samples each)."""
import numpy as np
import pytest
import step3_quiet
from scipy.spatial import cKDTree


@pytest.mark.parametrize("n", [0, 1, 4, 5, 13])
def test_near_is_the_whole_query_in_blocks(n):
    r = np.random.default_rng(0)
    tree = cKDTree(r.uniform(0, 10, (400, 3)))
    spots = r.uniform(0, 10, (n, 3))
    asked = []

    class Tree:
        def query_ball_point(self, x, radius):
            asked.append(len(x))
            return tree.query_ball_point(x, radius)

    got = list(step3_quiet.near(Tree(), spots, 1.5, block=4))
    assert [i for i, _ in got] == list(range(n)) and sum(asked) == n and max(asked, default=0) <= 4
    for (_, idx), want in zip(got, tree.query_ball_point(spots, 1.5) if n else []):
        assert idx.dtype == np.int64 and idx.tolist() == want                   # the same samples in the same order
