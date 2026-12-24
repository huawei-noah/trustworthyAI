"""
Regression test for castle.algorithms.pc.pc.orient.

The orientation rules used to be applied to an edge that an earlier rule
had already directed in the same sweep, which cleared both cpdag[i, j] and
cpdag[j, i] and silently removed the edge from the output.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from castle.algorithms.pc.pc import orient


def test_orient_keeps_all_skeleton_edges():
    # skeleton and separation sets returned by find_skeleton on a sample of
    # 500 points; the separation sets are not consistent with any DAG, so
    # the rules disagree about the direction of 2 - 3.
    skeleton = np.array([[0, 1, 0, 1, 0],
                         [1, 0, 1, 0, 1],
                         [0, 1, 0, 1, 0],
                         [1, 0, 1, 0, 0],
                         [0, 1, 0, 0, 0]])
    sep_set = {(0, 4): [2], (3, 4): [2], (0, 2): [1, 3],
               (1, 3): [0, 2], (2, 4): [1, 3]}

    cpdag = orient(skeleton, sep_set)

    # orientation must not add or remove adjacencies
    np.testing.assert_array_equal((cpdag + cpdag.T) != 0, skeleton != 0)
    # the collider 0 -> 1 <- 4 is still there
    assert cpdag[0, 1] == 1 and cpdag[1, 0] == 0
    assert cpdag[4, 1] == 1 and cpdag[1, 4] == 0
