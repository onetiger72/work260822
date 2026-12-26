"""서로 다른 6/45 조합 묶음에서 한 장 이상 본번호 k개를 맞힐 정확한 확률."""
from functools import lru_cache, reduce
from itertools import combinations, permutations
from math import comb
from operator import or_

import numpy as np

from lotto_validation import strict_int


TOTAL_OUTCOMES = comb(45, 6)
TARGET_MAIN_HITS = 6
SECONDARY_MAIN_HITS = 5


@lru_cache(maxsize=14)
def _subset_masks(size, count):
    """각 절반에서 count개를 선택하는 모든 방법을 한 번만 열거한다."""
    bits = [1 << i for i in range(size)]
    return np.fromiter((sum(group) for group in combinations(bits, count)),
                       dtype=np.uint32, count=comb(size, count))


def _ticket_masks(tickets):
    masks = []
    for ticket in tickets:
        if isinstance(ticket, (str, bytes)):
            raise ValueError("each ticket requires six numbers")
        numbers = [strict_int(value) for value in ticket]
        if len(numbers) != 6 or len(set(numbers)) != 6 or not all(1 <= n <= 45 for n in numbers):
            raise ValueError("each ticket requires six distinct numbers in 1..45")
        masks.append(sum(1 << (n - 1) for n in numbers))
    if not 1 <= len(masks) <= 15 or len(set(masks)) != len(masks):
        raise ValueError("coverage requires 1 to 15 distinct tickets")
    return masks


def _draw_halves():
    for lower_count in range(7):
        yield _subset_masks(22, lower_count), _subset_masks(23, 6 - lower_count)


def _main_hits(lower, upper, mask):
    low_hits = np.bitwise_count(lower & (mask & ((1 << 22) - 1)))
    high_hits = np.bitwise_count(upper & (mask >> 22))
    return low_hits[:, None] + high_hits


def coverage(tickets):
    """공정 추첨에서 1~15게임의 3·4·5·6개 이상 적중 결과 수와 확률을 반환한다.

    1~22와 23~45에서 각각 k개와 6-k개를 뽑는 일곱 경우가 전체 추첨을
    정확히 한 번씩 센다. 같은 추첨에서 여러 장이 적중해도 최고 적중수만 센다.
    random_probabilities는 같은 장수의 서로 다른 균등 무작위 조합에 대한 평균이다.
    """
    masks = _ticket_masks(tickets)
    exact = np.zeros(7, dtype=np.int64)
    for lower, upper in _draw_halves():
        best = np.zeros((len(lower), len(upper)), dtype=np.uint8)
        for mask in masks:
            np.maximum(best, _main_hits(lower, upper, mask), out=best)
        exact += np.bincount(best.ravel(), minlength=7)

    hit_counts = {str(k): int(exact[k:].sum()) for k in range(3, 7)}
    random_probabilities = {}
    # 고정된 정답에 대해 구매 가능한 전체 묶음에서 모든 장이 기준 미달인 묶음을 뺀다.
    batch_count = comb(TOTAL_OUTCOMES, len(masks))
    for k in range(3, 7):
        winning_tickets = sum(comb(6, hits) * comb(39, 6 - hits) for hits in range(k, 7))
        losing_batches = comb(TOTAL_OUTCOMES - winning_tickets, len(masks))
        random_probabilities[str(k)] = (batch_count - losing_batches) / batch_count
    return {"set_count": len(masks), "total_outcomes": TOTAL_OUTCOMES, "hit_counts": hit_counts,
            "hit_probabilities": {k: count / TOTAL_OUTCOMES for k, count in hit_counts.items()},
            "random_probabilities": random_probabilities}


def balance_five_game_slips(tickets):
    """같은 수의 서로 다른 게임은 1등 확률이 같으므로 배치는 본번호 5개 이상으로 비교한다."""
    masks = _ticket_masks(tickets)
    if len(masks) != 10:
        raise ValueError("two five-game slips require ten games")

    # 서로 다른 게임마다 정확히 한 추첨 결과에서 1등이므로 1등 경우의 수는 게임 수다.
    # 두 번째 기준인 본번호 5개 이상은 한 추첨에서 여러 게임이 동시에 충족할 수 있다.
    # 한 번 센 뒤 각 용지와 적중 게임이 겹치는 결과 수를 바로 구할 수 있다.
    patterns = np.arange(1 << 10, dtype=np.uint16)
    frequencies = np.zeros(len(patterns), dtype=np.int64)
    for lower, upper in _draw_halves():
        winners = np.zeros((len(lower), len(upper)), dtype=np.uint16)
        for index, mask in enumerate(masks):
            qualifying = _main_hits(lower, upper, mask) >= SECONDARY_MAIN_HITS
            np.bitwise_or(winners, 1 << index, out=winners, where=qualifying)
        frequencies += np.bincount(winners.ravel(), minlength=len(patterns))

    all_games = (1 << 10) - 1

    @lru_cache(maxsize=None)
    def prize_draws(mask):
        return int(frequencies[(patterns & mask) != 0].sum())

    def winning_counts(first):
        first_mask = sum(1 << i for i in first)
        return prize_draws(first_mask), prize_draws(all_games ^ first_mask)

    def prefix_counts(group):
        mask = 0
        counts = []
        for i in group:
            mask |= 1 << i
            counts.append(prize_draws(mask))
        return counts

    original = tuple(range(5))
    first = original
    original_counts = best_counts = winning_counts(original)
    for four in combinations(range(1, 10), 4):
        # 1번 게임이 들어 있는 쪽을 첫 용지로 고정해 동일한 분할을 두 번 세지 않는다.
        candidate = (0, *four)
        counts = winning_counts(candidate)
        if (min(counts), sum(counts)) > (min(best_counts), sum(best_counts)):
            first, best_counts = candidate, counts
    groups = (first, tuple(i for i in range(10) if i not in first))
    # 한 게임의 경우의 수는 모두 같고 다섯 게임의 합집합은 순서와 무관하다.
    # permutations가 원래 순서로 시작하므로 완전히 동률일 때는 원래 순서를 유지한다.
    ordered_groups = [max(permutations(group), key=lambda row: prefix_counts(row)[1:4])
                      for group in groups]
    order = [*ordered_groups[0], *ordered_groups[1]]
    return order, {
        "objective": f"한 용지의 서로 다른 다섯 게임은 1등이 되는 추첨 결과가 다섯 가지다. "
                     f"본번호 {SECONDARY_MAIN_HITS}개 이상 적중하는 경우의 수로 두 용지 중 작은 값을 최대화하고 동률이면 합을 비교한다.",
        "partitions_checked": comb(9, 4),
        "total_outcomes": TOTAL_OUTCOMES,
        "jackpot_draws_per_slip": [len(group) for group in ordered_groups],
        "prize_draws_minimum_main_hits": SECONDARY_MAIN_HITS,
        "original_prize_draws_per_slip": list(original_counts),
        "prize_draws_per_slip": list(best_counts),
        "prefix_objective": f"앞에서 선택한 게임 수만큼 1등 추첨 결과가 있다. "
                            f"앞 2게임, 3게임, 4게임 순으로 본번호 {SECONDARY_MAIN_HITS}개 이상 맞히는 경우의 수를 최대화한다.",
        "before_ordering_prize_draws_by_prefix": [prefix_counts(group) for group in groups],
        "prize_draws_by_prefix": [prefix_counts(group) for group in ordered_groups],
        "source_game_order": [i + 1 for i in order],
        "distinct_numbers_per_slip": [
            reduce(or_, (masks[i] for i in group)).bit_count()
            for group in (order[:5], order[5:])
        ],
    }
