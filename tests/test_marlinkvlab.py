import unittest
from fractions import Fraction as F

from marlinkvlab.core import (
    clustered_embeddings,
    drift_chain_census,
    line_embeddings,
    mixture,
    mixture_census,
    nearest,
    onehot_embeddings,
    onehot_noise_census,
    parabola_embeddings,
    projection_shift_census,
    recall_census,
    register_need,
    shifted,
    soft_project,
    speedup,
    tree_slot_census,
    two_bridge_census,
    two_hop_accuracy_from_projection,
    two_hop_census,
)


class TestTwoHop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = two_hop_census(4)

    def test_total(self):
        self.assertEqual(self.c["total"], 262144)

    def test_no_memory_identity(self):
        # P(R2[a]=R2[R1[a]]) = 1/n + (1-1/n)/n = 7/16 for n=4
        self.assertEqual(self.c["none"], F(7, 16))

    def test_raw_slot_equals_none(self):
        self.assertEqual(self.c["raw_slot"], self.c["none"])
        self.assertEqual(self.c["pair_raw_slot"], self.c["pair_none"])

    def test_projection_alone_solves_two_hop_not_pair(self):
        self.assertEqual(self.c["proj_inplace"], F(1))
        self.assertEqual(self.c["pair_proj_inplace"], F(7, 16))

    def test_both_components_solve_pair(self):
        self.assertEqual(self.c["proj_slot"], F(1))
        self.assertEqual(self.c["pair_proj_slot"], F(1))

    def test_synergy_pair(self):
        # each component alone gains 0 on the pair query over none/raw,
        # together they gain 9/16
        base = self.c["pair_none"]
        self.assertEqual(self.c["pair_raw_slot"] - base, 0)
        self.assertEqual(self.c["pair_proj_inplace"] - base, 0)
        self.assertEqual(self.c["pair_proj_slot"] - base, F(9, 16))

    def test_swap_flip_identities(self):
        self.assertEqual(self.c["swap_slot_flip"], F(3, 4))  # 1 - 1/n
        self.assertEqual(self.c["swap_prompt_flip_with_slot"], F(0))
        self.assertEqual(self.c["swap_prompt_flip_no_slot"], F(3, 4))


class TestProjection(unittest.TestCase):
    def test_line_shift_threshold(self):
        emb = line_embeddings(6)
        rows = projection_shift_census(emb, [(F(1, 2), F(1, 2)), (F(3, 4), F(3, 4))])
        self.assertEqual(rows[0][1], 6)   # s=1/2 still exact (tie -> self for b<5? checked by census)
        self.assertLess(rows[1][1], 6)

    def test_parabola_more_robust(self):
        s = (F(3, 4), F(3, 4))
        line_ok = projection_shift_census(line_embeddings(6), [s])[0][1]
        parab_ok = projection_shift_census(parabola_embeddings(6), [s])[0][1]
        self.assertGreater(parab_ok, line_ok)

    def test_accuracy_identity(self):
        self.assertEqual(two_hop_accuracy_from_projection(6, F(1, 2)), F(7, 12))
        self.assertEqual(two_hop_accuracy_from_projection(4, F(0)), F(1, 4))

    def test_clustered_merge(self):
        emb = clustered_embeddings(3, F(1, 8))
        ok_small = projection_shift_census(emb, [(F(1, 16), F(0))])[0][1]
        ok_big = projection_shift_census(emb, [(F(1, 4), F(0))])[0][1]
        self.assertEqual(ok_small, 6)
        self.assertLess(ok_big, 6)

    def test_mixture_line_threshold(self):
        rows = mixture_census(line_embeddings(5), [F(2, 5), F(3, 5)])
        # alpha<1/2: hard projection never recovers b on the line
        self.assertEqual(rows[0][1], 0)
        self.assertGreater(rows[1][1], rows[0][1])

    def test_soft_project_exact_point(self):
        emb = parabola_embeddings(5)
        self.assertEqual(soft_project(emb, emb[3], p=2), 3)
        self.assertEqual(nearest(emb, shifted(emb, 2, (F(0), F(0)))), 2)

    def test_mixture_vector(self):
        emb = line_embeddings(3)
        self.assertEqual(mixture(emb, 2, 0, F(3, 4)), (F(3, 2), F(0)))


class TestOneHotNoise(unittest.TestCase):
    def test_sign_pattern_only(self):
        # magnitude irrelevant: same census for s=1 by construction;
        # fraction strictly decreases with dimension
        fr2, _, _ = onehot_noise_census(2)
        fr4, _, _ = onehot_noise_census(4)
        fr8, _, _ = onehot_noise_census(8)
        self.assertGreater(fr2, fr4)
        self.assertGreater(fr4, fr8)

    def test_onehot_geometry(self):
        emb = onehot_embeddings(3)
        self.assertEqual(nearest(emb, (F(2), F(0), F(0))), 0)


class TestChains(unittest.TestCase):
    def test_drift_short_chain_exact(self):
        acc, _ = drift_chain_census(5, F(1, 16), 2)
        self.assertEqual(acc, F(1))

    def test_drift_long_chain_degrades(self):
        short, _ = drift_chain_census(5, F(1, 4), 2)
        long, _ = drift_chain_census(5, F(1, 4), 12)
        self.assertLess(long, short)

    def test_recall_latest_always(self):
        acc, _ = recall_census(4, 6, 1, 5)
        self.assertEqual(acc, F(1))

    def test_recall_more_slots_not_worse(self):
        a1, _ = recall_census(4, 8, 1, 0)
        a4, _ = recall_census(4, 8, 4, 0)
        self.assertGreaterEqual(a4, a1)
        self.assertLess(a4, F(1))  # plateau: evicted value may not recur

    def test_two_bridge_one_slot(self):
        acc, tot = two_bridge_census(3)
        self.assertEqual(tot, 59049)
        self.assertEqual(acc, F(5, 9))


class TestTreesAndCost(unittest.TestCase):
    def test_register_need(self):
        self.assertEqual(register_need(None), 1)
        self.assertEqual(register_need((None, None)), 2)
        self.assertEqual(register_need(((None, None), None)), 2)
        self.assertEqual(register_need(((None, None), (None, None))), 3)

    def test_tree_census_totals(self):
        rows = tree_slot_census(6)
        totals = {m: tot for m, _, tot in rows}
        self.assertEqual(totals[2], 1)
        self.assertEqual(totals[3], 2)
        self.assertEqual(totals[4], 5)
        self.assertEqual(totals[5], 14)

    def test_speedup_exact(self):
        # 24 / (5*3/4 + 4/20) = 24 / (79/20) = 480/79
        self.assertEqual(speedup(24, 4, F(3, 4), F(1, 20)), F(480, 79))
        self.assertGreater(speedup(24, 1, F(3, 4), F(1, 20)),
                           speedup(24, 8, F(3, 4), F(1, 20)))


if __name__ == "__main__":
    unittest.main()
