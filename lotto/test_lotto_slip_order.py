"""Verify partial-slip optimization against a directly enumerable draw pool."""
from itertools import combinations, permutations
import random
import unittest
from unittest.mock import patch

import numpy as np

from lotto_coverage import balance_five_game_slips


class SlipOrderTests(unittest.TestCase):
    def test_each_slip_orders_prefixes_by_exact_prize_draw_count(self):
        rng = random.Random(1254)
        numbers = range(1, 13)
        tickets = [rng.sample(numbers, 6) for _ in range(10)]
        draws = list(combinations(numbers, 6))
        lower = np.array([sum(1 << (n - 1) for n in draw) for draw in draws], dtype=np.uint32)
        upper = np.array([0], dtype=np.uint32)
        with patch("lotto_coverage._draw_halves", return_value=[(lower, upper)]):
            order, review = balance_five_game_slips(tickets)

        winners = [
            {index for index, draw in enumerate(draws) if len(set(ticket).intersection(draw)) >= 3}
            for ticket in tickets
        ]

        def prefix_counts(group):
            covered = set()
            counts = []
            for i in group:
                covered.update(winners[i])
                counts.append(len(covered))
            return counts

        self.assertEqual(sorted(order), list(range(10)))
        for slip_index, group in enumerate((order[:5], order[5:])):
            counts = prefix_counts(group)
            self.assertEqual(counts, review["prize_draws_by_prefix"][slip_index])
            self.assertEqual(counts[-1], review["prize_draws_per_slip"][slip_index])
            original = sorted(group)
            self.assertEqual(prefix_counts(original), review["before_ordering_prize_draws_by_prefix"][slip_index])
            # Independently score all 120 orders; retain the first order in a tie.
            best = max(permutations(original), key=lambda p: prefix_counts(p)[1:4])
            self.assertEqual(list(best), group)
        self.assertNotEqual(review["prize_draws_by_prefix"], review["before_ordering_prize_draws_by_prefix"])


if __name__ == "__main__":
    unittest.main()
