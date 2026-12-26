"""1등에 해당하는 추첨 경우의 수를 먼저 비교하고 동률이면 본번호 5개 이상을 비교한다."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from lotto import generate_prediction_sets as generate_cluster
from lotto_coverage import (SECONDARY_MAIN_HITS, TARGET_MAIN_HITS, TOTAL_OUTCOMES,
                            balance_five_game_slips, coverage)
from lotto_portfolio import NUMBER_COLUMNS, VERSION, portfolio_diagnostics


def describe_batch(batch, set_count):
    tickets = batch[NUMBER_COLUMNS].to_numpy()
    if len(batch) != set_count:
        raise ValueError(f"후보는 정확히 {set_count}세트여야 합니다.")
    return {
        "tickets": tickets.tolist(),
        "coverage": coverage(tickets),
        "overlap": portfolio_diagnostics(tickets),
    }


def generator_source_hashes():
    base = Path(__file__).resolve().parent
    sources = ("lotto.py", "로또 당첨번호 예측.py", "lotto_portfolio.py",
               "lotto_selection.py", "lotto_coverage.py")
    return {name: sha256((base / name).read_bytes()).hexdigest() for name in sources}


def _shared_pair_portfolio(weekly):
    """균등 10세트 후보. 앞 여섯 세트의 각 쌍에 번호 하나씩을 공유한다."""
    rng = np.random.default_rng(weekly["selection_seed"])
    numbers = iter(rng.permutation(np.arange(1, 46)).tolist())
    tickets = [[] for _ in range(10)]
    for left, right in combinations(range(6), 2):
        shared = next(numbers)
        tickets[left].append(shared)
        tickets[right].append(shared)
    for ticket in tickets:
        ticket.extend(next(numbers) for _ in range(6 - len(ticket)))
        ticket.sort()

    batch = pd.DataFrame(tickets, columns=NUMBER_COLUMNS)
    batch.insert(0, "세트", range(1, 11))
    batch["종합점수"] = 6 * 6 / 45
    selection = {
        "policy": "shared_pairs_uniform",
        "objective": "at_least_one_ticket_with_six_main_hits",
        "secondary_objective": "at_least_one_ticket_with_five_or_more_main_hits",
        "model": "uniform_6_of_45",
        "per_ticket_model_mass": [1 / TOTAL_OUTCOMES] * 10,
        "portfolio_model_exact_six_mass": 10 / TOTAL_OUTCOMES,
        "uniform_exact_six_probability": 10 / TOTAL_OUTCOMES,
    }
    batch.attrs["combination_selection"] = selection
    batch.attrs["weekly_review"] = {
        "version": selection["policy"], "history_sha256": weekly["history_sha256"],
        "target_draw": weekly["target_draw"], "selection_seed": weekly["selection_seed"],
        "selection_policy": selection["policy"], "combination_selection": selection,
        "selected_strength": 0.0, "effective_methods": [], "inclusion_estimates": [6 / 45] * 45,
        "portfolio_diagnostics": portfolio_diagnostics(tickets),
    }
    return batch


def _arrange_slips(batch, comparison):
    order, slip_review = balance_five_game_slips(comparison["tickets"])
    arranged = batch.iloc[order].reset_index(drop=True)
    arranged["세트"] = range(1, 11)
    combination = batch.attrs.get("combination_selection")
    if combination is not None:
        masses = combination["per_ticket_model_mass"]
        combination = {**combination, "per_ticket_model_mass": [masses[i] for i in order]}
        arranged.attrs["combination_selection"] = combination
        arranged.attrs["weekly_review"] = {**batch.attrs["weekly_review"], "combination_selection": combination}
    comparison["tickets"] = arranged[NUMBER_COLUMNS].to_numpy().tolist()
    comparison["five_game_slips"] = slip_review
    return arranged


def _select_base_portfolio(history, generate_screened, set_count):
    target = int(history["회차"].max()) + 1
    screened = generate_screened(history, target_draw=target, set_count=set_count)
    weekly = screened.attrs["weekly_review"]
    batches = {"screened": screened.rename(columns={"조합점수": "종합점수"})}
    if len(history) >= 2:
        batches["cluster"] = generate_cluster(history, set_count=set_count)
    if set_count == 10:
        batches["shared_pairs"] = _shared_pair_portfolio(weekly)
    comparisons = {name: describe_batch(batch, set_count) for name, batch in batches.items()}
    if "shared_pairs" in comparisons:
        comparisons["shared_pairs"]["construction"] = (
            "6게임의 각 쌍에 한 번호씩 공유하고 남은 30개 번호를 한 번씩 배치한다."
        )

    def priority(name):
        counts = comparisons[name]["coverage"]["hit_counts"]
        return counts[str(TARGET_MAIN_HITS)], counts[str(SECONDARY_MAIN_HITS)], name == "shared_pairs"

    selected = max(batches, key=priority)
    winner = batches[selected]
    if set_count == 10:
        winner = _arrange_slips(winner, comparisons[selected])
    winner_review = winner.attrs.get("weekly_review", {})
    evidence = {
        "objective": (f"한 게임이라도 본번호 {TARGET_MAIN_HITS}개를 모두 맞히는 추첨 경우의 수를 최대화한다. "
                      f"동률이면 본번호 {SECONDARY_MAIN_HITS}개 이상인 경우를 비교하고, "
                      "두 기준 모두 동률이면 shared_pairs, 그다음은 screened를 우선한다."),
        "assumption": "공정한 6/45 추첨에서 한 게임이라도 1등에 당첨될 확률은 서로 다른 조합 수를 8,145,060으로 나눈 값이다.",
        "selected": selected,
        "compared": comparisons,
        "screened_version": VERSION,
        "screened_policy": weekly["selection_policy"],
        "screened_selected_strength": weekly["selected_strength"],
        "screened_effective_methods": weekly["effective_methods"],
        "screened_inclusion_estimates": weekly["inclusion_estimates"],
        "selection_seed": weekly["selection_seed"],
        "selected_strength": winner_review.get("selected_strength"),
        "effective_methods": winner_review.get("effective_methods", []),
        "method_screening": weekly["method_screening"],
        "review_rounds": weekly["review_rounds"],
        "mean_brier_losses": weekly["mean_brier_losses"],
        "source_sha256": generator_source_hashes(),
    }
    return winner, evidence


def select_weekly_portfolio(history, generate_screened, set_count=15):
    """15게임은 기존 두 용지를 고정한 채 세 번째 용지의 배치만 비교한다."""
    if set_count != 15:
        return _select_base_portfolio(history, generate_screened, set_count)

    base, evidence = _select_base_portfolio(history, generate_screened, 10)
    # shared_pairs는 10게임의 6개·5개 이상 적중 상한을 모두 달성하고 동률 우선이다.
    # 이 구조에서는 앞 여섯 게임에 하나씩 전용 번호가 있고 마지막 네 게임은 서로 독립된 번호 묶음이다.
    tickets = base[NUMBER_COLUMNS].to_numpy().tolist()
    exposures = Counter(number for ticket in tickets for number in ticket)
    singletons = [next(n for n in ticket if exposures[n] == 1) for ticket in tickets[:6]]
    weekly = base.attrs["weekly_review"]
    # 첫 15게임 회차의 용지 순서에서 시작해, 매주 각 묶음에서 빠지는 번호의 위치를 순환한다.
    offset = (weekly["target_draw"] - 1256) % 6
    pairings = {
        "supplemented_triangle": [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5)],
        "supplemented_path": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
    }
    batches = {}
    comparisons = {}
    for name, pairs in pairings.items():
        rows = []
        for i, (left, right) in enumerate(pairs):
            numbers = [ticket[(offset + i) % 6] for ticket in tickets[6:]]
            rows.append(sorted([singletons[left], singletons[right], *numbers]))
        extra = pd.DataFrame(rows, columns=NUMBER_COLUMNS)
        extra["세트"] = range(11, 16)
        extra["종합점수"] = 6 * 6 / 45
        batches[name] = pd.concat([base, extra], ignore_index=True)
        comparisons[name] = describe_batch(batches[name], 15)

    def priority(name):
        hits = comparisons[name]["coverage"]["hit_counts"]
        return hits["6"], hits["5"], hits["3"]

    selected = max(comparisons, key=priority)
    winner = batches[selected]
    selection = {
        **weekly["combination_selection"], "policy": selected,
        "tertiary_objective": "at_least_one_ticket_with_three_or_more_main_hits",
        "per_ticket_model_mass": [1 / TOTAL_OUTCOMES] * 15,
        "portfolio_model_exact_six_mass": 15 / TOTAL_OUTCOMES,
        "uniform_exact_six_probability": 15 / TOTAL_OUTCOMES,
    }
    winner.attrs["combination_selection"] = selection
    winner.attrs["weekly_review"] = {
        **weekly, "version": selected, "selection_policy": selected,
        "combination_selection": selection, "portfolio_diagnostics": comparisons[selected]["overlap"],
    }
    base_review = {key: evidence[key] for key in ("objective", "selected", "compared")}
    return winner, {
        **evidence, "base_ten_games": base_review, "supplement_column_offset": offset,
        "selected": selected, "compared": comparisons,
        "objective": ("기존 1~10번 게임과 순서를 보존한다. 세 번째 용지의 두 후보를 포함한 "
                      "각 15게임에서 본번호 6개, 5개 이상, 3개 이상 적중하는 경우의 수를 차례로 비교한다."),
    }
