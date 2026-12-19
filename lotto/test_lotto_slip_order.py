"""Verify partial-slip optimization against a directly enumerable draw pool."""
from itertools import combinations, permutations
import random
import unittest
from unittest.mock import patch

import numpy as np

from lotto_coverage import balance_five_game_slips


class SlipOrderTests(unittest.TestCase):
    def test_each_slip_orders_prefixes_by_exact_prize_draw_count(self):
        rng = random.Random(1255)
        numbers = range(1, 13)
        tickets = [rng.sample(numbers, 6) for _ in range(10)]
        draws = list(combinations(numbers, 6))
        lower = np.array([sum(1 << (n - 1) for n in draw) for draw in draws], dtype=np.uint32)
        upper = np.array([0], dtype=np.uint32)
        with patch("lotto_coverage._draw_halves", return_value=[(lower, upper)]):
            order, review = balance_five_game_slips(tickets)

        winners = [
            {index for index, draw in enumerate(draws) if len(set(ticket).intersection(draw)) >= 5}
            for ticket in tickets
        ]

        def prefix_counts(group):
            covered = set()
            counts = []
            for i in group:
                covered.update(winners[i])
                counts.append(len(covered))
            return counts

        def split_score(group):
            first = set(group)
            second = set(range(10)) - first
            counts = [len(set.union(*(winners[i] for i in side))) for side in (first, second)]
            return min(counts), sum(counts)

        self.assertEqual(sorted(order), list(range(10)))
        self.assertEqual(review["prize_draws_minimum_main_hits"], 5)
        self.assertEqual(split_score(order[:5]), max(map(split_score, combinations(range(10), 5))))
        for slip_index, group in enumerate((order[:5], order[5:])):
            jackpot_draws = set(draws).intersection(tuple(sorted(tickets[i])) for i in group)
            self.assertEqual(len(jackpot_draws), review["jackpot_draws_per_slip"][slip_index])
            self.assertEqual(len(jackpot_draws), 5)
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
