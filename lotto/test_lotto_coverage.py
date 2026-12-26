"""Exact portfolio coverage, including dependence between overlapping tickets."""
from functools import partial
from math import comb
import unittest
from unittest.mock import patch

import numpy as np
import lotto_portfolio as portfolio
from lotto_coverage import coverage
from lotto_selection import select_weekly_portfolio
from test_lotto_portfolio import make_history


class CoverageTests(unittest.TestCase):
    def test_one_ticket_matches_hypergeometric_probability(self):
        result = coverage([[1, 21, 22, 23, 24, 45]])
        self.assertEqual(result["total_outcomes"], 8_145_060)
        self.assertEqual(result["set_count"], 1)
        for k in range(3, 7):
            favorable = sum(comb(6, h) * comb(39, 6 - h) for h in range(k, 7))
            self.assertEqual(result["hit_counts"][str(k)], favorable)
            self.assertEqual(result["hit_probabilities"][str(k)], favorable / 8_145_060)
        self.assertEqual(result["random_probabilities"], result["hit_probabilities"])

    def test_two_disjoint_tickets_count_shared_prize_draws_once(self):
        result = coverage([[1, 2, 3, 4, 5, 6], [40, 41, 42, 43, 44, 45]])
        for k in range(3, 7):
            single = sum(comb(6, h) * comb(39, 6 - h) for h in range(k, 7))
            intersection = comb(6, 3) ** 2 if k == 3 else 0
            self.assertEqual(result["hit_counts"][str(k)], 2 * single - intersection)
            # Two uniform purchases without replacement. Given that the first misses,
            # one fewer losing ticket is available for the second choice.
            total = result["total_outcomes"]
            random_chance = single / total + ((total - single) / total) * (single / (total - 1))
            self.assertAlmostEqual(result["random_probabilities"][str(k)], random_chance)

    def test_distinct_tickets_with_five_shared_numbers(self):
        result = coverage([[45, 44, 23, 22, 21, 1], [45, 44, 23, 22, 21, 2]])
        # Pick c of the five shared numbers, u of the two unique numbers,
        # and the rest from the 38 numbers outside both tickets.
        for k in range(3, 7):
            favorable = 0
            for c in range(6):
                for u in range(3):
                    if c + u <= 6 and c + min(u, 1) >= k:
                        favorable += comb(5, c) * comb(2, u) * comb(38, 6 - c - u)
            self.assertEqual(result["hit_counts"][str(k)], favorable)

    def test_fifteen_tickets_include_the_entire_third_slip(self):
        # The best game matches the shared numbers plus at most one of the 15 alternatives.
        result = coverage([[1, 2, 3, 4, 5, n] for n in range(6, 21)])
        self.assertEqual(result["set_count"], 15)
        for k in range(3, 7):
            favorable = sum(
                comb(5, shared) * comb(15, alternatives) * comb(25, 6 - shared - alternatives)
                for shared in range(6) for alternatives in range(7 - shared)
                if shared + (alternatives > 0) >= k
            )
            self.assertEqual(result["hit_counts"][str(k)], favorable)

    def test_invalid_tickets(self):
        ticket = [1, 2, 3, 4, 5, 6]
        cases = [[], [ticket, ticket[::-1]], [ticket[:-1]], [[1, 2, 3, 4, 5, 5]],
                 [[0, 2, 3, 4, 5, 6]], [[1, 2, 3, 4, 5, 46]], [[1, 2, 3, 4, 5, 5.5]],
                 [[True, 2, 3, 4, 5, 6]], ["123456"],
                 [[1, 2, 3, 4, 5, n] for n in range(6, 22)]]
        for batch in cases:
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                coverage(batch)

    def test_uniform_ten_ticket_candidate_is_selected_by_exact_coverage(self):
        history = make_history(1)
        batches = []
        for seed in (207, 207, 219):
            generate = partial(portfolio.generate_prediction_sets, calculate_scores=lambda _: {}, random_seed=seed)
            selected, evidence = select_weekly_portfolio(history, generate, set_count=10)
            self.assertEqual(evidence["selected"], "shared_pairs")
            candidate = evidence["compared"]["shared_pairs"]
            tickets = selected[portfolio.NUMBER_COLUMNS].values.tolist()
            self.assertEqual(tickets, candidate["tickets"])
            self.assertEqual(len({tuple(sorted(ticket)) for ticket in tickets}), 10)
            self.assertTrue(all(len(set(ticket)) == 6 for ticket in tickets))
            self.assertEqual(set().union(*tickets), set(range(1, 46)))
            self.assertEqual(candidate["coverage"]["hit_counts"],
                             {"3": 1_875_065, "4": 113_500, "5": 2_350, "6": 10})
            slips = candidate["five_game_slips"]
            self.assertEqual(slips["partitions_checked"], 126)
            self.assertEqual(sorted(slips["source_game_order"]), list(range(1, 11)))
            self.assertEqual(slips["distinct_numbers_per_slip"],
                             [len(set().union(*group)) for group in (tickets[:5], tickets[5:])])
            self.assertEqual(slips["prize_draws_per_slip"], [1_175, 1_175])
            if not batches:
                exact = [coverage(group)["hit_counts"]["5"] for group in (tickets[:5], tickets[5:])]
                self.assertEqual(slips["prize_draws_per_slip"], exact)
                self.assertEqual(exact[0], exact[1])
                original = [row for _, row in sorted(zip(slips["source_game_order"], tickets))]
                self.assertEqual(slips["original_prize_draws_per_slip"],
                                 [coverage(group)["hit_counts"]["5"] for group in (original[:5], original[5:])])
            self.assertEqual(selected.attrs["weekly_review"]["selection_policy"], "shared_pairs_uniform")
            batches.append(tickets)
        self.assertEqual(batches[0], batches[1])
        self.assertNotEqual(batches[0], batches[2])

    def test_shared_pairs_requires_ten_tickets(self):
        history = make_history(1)
        generate = partial(portfolio.generate_prediction_sets, calculate_scores=lambda _: {})
        _, evidence = select_weekly_portfolio(history, generate, set_count=5)
        self.assertNotIn("shared_pairs", evidence["compared"])

    def test_equal_jackpot_counts_are_decided_by_five_hit_outcomes(self):
        history = make_history(2)
        screened = portfolio.generate_prediction_sets(history, calculate_scores=lambda _: {}, set_count=3)
        screened[portfolio.NUMBER_COLUMNS] = np.array([
            [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 7, 8], [9, 10, 11, 12, 13, 14],
        ])
        cluster = screened.rename(columns={"조합점수": "종합점수"})
        cluster[portfolio.NUMBER_COLUMNS] = np.array([
            [1, 2, 3, 4, 5, 6], [1, 2, 3, 7, 8, 9], [1, 2, 3, 10, 11, 12],
        ])
        with patch("lotto_selection.generate_cluster", return_value=cluster):
            _, evidence = select_weekly_portfolio(history, lambda *args, **kwargs: screened, set_count=3)
        counts = {name: info["coverage"]["hit_counts"] for name, info in evidence["compared"].items()}
        self.assertEqual(counts["screened"]["6"], 3)
        self.assertEqual(counts["cluster"]["6"], 3)
        self.assertGreater(counts["screened"]["3"], counts["cluster"]["3"])
        self.assertLess(counts["screened"]["5"], counts["cluster"]["5"])
        self.assertEqual(evidence["selected"], "cluster")

    def test_nonuniform_model_is_compared_with_the_uniform_ten_game_baseline(self):
        history = make_history(1)
        generate = partial(portfolio.generate_prediction_sets, calculate_scores=lambda _: {})
        _, report = portfolio.review_probabilities(history, lambda _: {})
        report["selected_strength"] = 1.0
        report["effective_methods"] = ["signal"]
        probabilities = np.linspace(0.08, 2 * (6 / 45) - 0.08, 45)
        with patch.object(portfolio, "review_probabilities", return_value=(probabilities, report)):
            selected, evidence = select_weekly_portfolio(history, generate, set_count=10)
        self.assertEqual(evidence["screened_policy"], "top_distinct_whole_tickets")
        self.assertEqual(evidence["screened_selected_strength"], 1.0)
        self.assertEqual(evidence["screened_effective_methods"], ["signal"])
        self.assertEqual(evidence["screened_inclusion_estimates"], probabilities.tolist())
        self.assertEqual(evidence["selected"], "shared_pairs")
        compared = evidence["compared"]
        self.assertEqual(compared["shared_pairs"]["coverage"]["hit_counts"]["5"], 2_350)
        self.assertLess(compared["screened"]["coverage"]["hit_counts"]["5"], 2_350)
        self.assertEqual(evidence["selected_strength"], 0.0)
        self.assertEqual(evidence["effective_methods"], [])
        review = selected.attrs["weekly_review"]
        self.assertEqual(review["version"], "shared_pairs_uniform")
        selection = review["combination_selection"]
        self.assertEqual(selection["objective"], "at_least_one_ticket_with_six_main_hits")
        self.assertEqual(selection["secondary_objective"], "at_least_one_ticket_with_five_or_more_main_hits")
        self.assertEqual(selection["uniform_exact_six_probability"], 10 / comb(45, 6))
        self.assertEqual(review["selected_strength"], 0.0)
        self.assertEqual(review["effective_methods"], [])
        self.assertEqual(review["inclusion_estimates"], [6 / 45] * 45)


if __name__ == "__main__":
    unittest.main()
