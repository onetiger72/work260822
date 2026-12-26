import tempfile
import unittest
import runpy
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from audit_predictions import audit, compare_saved_predictions
from test_lotto_portfolio import make_history


def dated_history(count):
    history = make_history(count)
    history["날짜"] = [(datetime(2002, 12, 7) + timedelta(weeks=i)).strftime("%Y%m%d")
                       for i in range(count)]
    return history


class AuditTests(unittest.TestCase):
    def test_main_audit_flag_routes_to_audit_without_running_generation(self):
        script = Path(__file__).resolve().parent / "로또 당첨번호 예측.py"
        with patch("sys.argv", [str(script), "--audit-only"]), patch("audit_predictions.audit") as review:
            runpy.run_path(str(script), run_name="__main__")
        review.assert_called_once()
        self.assertFalse(review.call_args.kwargs["offline"])

    def test_recounts_main_and_bonus_instead_of_trusting_saved_totals(self):
        history = dated_history(3)
        row = history.iloc[-1]
        numbers = [int(row[f"번호{i}"]) for i in range(1, 6)] + [int(row["보너스"])]
        predictions = pd.DataFrame([{"예측회차": 3, "세트": 1, "본번호일치수": 6,
                                     **{f"번호{i}": n for i, n in enumerate(numbers, 1)}}])
        report = compare_saved_predictions(history, predictions)[0]
        self.assertEqual(report["main_hits"], [5])
        self.assertEqual(report["bonus_hits"], [1])
        self.assertEqual(report["stored_evaluation_mismatches"][0]["correct"], 5)

    def test_five_game_slips_count_repeated_main_hits_and_preserve_missing_set_ids(self):
        history = dated_history(1)
        main = sorted(int(history.at[0, f"번호{i}"]) for i in range(1, 7))
        bonus = int(history.at[0, "보너스"])
        others = [n for n in range(1, 46) if n not in main and n != bonus]
        tickets = {
            15: main,
            11: others[:6],
            6: main[:5] + [bonus],
            5: [main[1], bonus] + others[:4],
            2: [main[0], main[1], main[2]] + others[:3],
            1: [main[0]] + others[:5],
        }
        predictions = pd.DataFrame([
            {"예측회차": 1, "세트": set_id, **{f"번호{i}": n for i, n in enumerate(ticket, 1)}}
            for set_id, ticket in tickets.items()
        ])
        first, second, third = compare_saved_predictions(history, predictions)[0]["five_game_slips"]
        self.assertEqual([first["slip"], second["slip"], third["slip"]], [1, 2, 3])
        self.assertEqual([g["set_id"] for g in first["games"]], [1, 2, 5])
        self.assertEqual([g["main_hits"] for g in first["games"]], [1, 3, 1])
        self.assertEqual(first["sum_main_hits"], 5)
        self.assertEqual(first["unique_main_numbers"], main[:3])
        self.assertEqual(first["unique_main_hits"], 3)
        self.assertEqual(first["bonus_hit_games"], 1)
        self.assertEqual([g["prize"] for g in first["games"]], ["낙첨", "5등", "낙첨"])
        self.assertEqual(second["games"], [{"set_id": 6, "matched_main_numbers": main[:5],
                                            "main_hits": 5, "bonus_hit": 1, "prize": "2등"}])
        self.assertEqual([(g["set_id"], g["main_hits"], g["prize"]) for g in third["games"]],
                         [(11, 0, "낙첨"), (15, 6, "1등")])
        from benchmark_audit import load_module
        app = load_module("slip_summary_test", Path(__file__).resolve().parent / "로또 당첨번호 예측.py")
        evaluated, draws = app.evaluate_prediction_history(predictions, history)
        output = StringIO()
        with redirect_stdout(output):
            app._print_new_evaluation_summary(evaluated, draws, history)
        self.assertIn("1장 게임별 본번호 적중 1번 1개, 2번 3개, 5번 1개", output.getvalue())
        self.assertIn("적중 합계 5개, 서로 다른 본번호 3개", output.getvalue())
        self.assertIn("2장 게임별 본번호 적중 6번 5개", output.getvalue())
        self.assertIn("3장 게임별 본번호 적중 11번 0개, 15번 6개", output.getvalue())

    def test_audit_checks_filled_actual_numbers_bonus_prize_and_status(self):
        history = dated_history(1)
        actual = sorted(int(history.at[0, f"번호{i}"]) for i in range(1, 7))
        bonus = int(history.at[0, "보너스"])
        wrong = next(n for n in range(1, 46) if n not in actual and n != bonus)
        predictions = pd.DataFrame([{
            "예측회차": 1, "세트": 1, "실제보너스": wrong, "당첨등수": "5등", "평가상태": "대기",
            **{f"번호{i}": n for i, n in enumerate(actual, 1)},
            **{f"실제번호{i}": n for i, n in enumerate([wrong] + actual[1:], 1)}
        }])
        stale = compare_saved_predictions(history, predictions)[0]["stored_evaluation_mismatches"]
        self.assertEqual({r["column"]: r["correct"] for r in stale},
                         {"실제번호1": actual[0], "실제보너스": bonus, "당첨등수": "1등", "평가상태": "평가완료"})

    def test_pending_rows_are_scored_and_missing_completed_fields_are_reported(self):
        from lotto_storage import prediction_evaluation
        history = dated_history(1)
        main = [int(history.at[0, f"번호{i}"]) for i in range(1, 7)]
        bonus = int(history.at[0, "보너스"])
        others = [n for n in range(1, 46) if n not in main and n != bonus]
        tickets = [main, others[:6], others[6:12]]
        rows = [{"예측회차": 1, "세트": game, **{f"번호{i}": n for i, n in enumerate(ticket, 1)}}
                for game, ticket in enumerate(tickets, 1)]
        rows[0]["평가상태"] = "대기"
        rows[2].update(prediction_evaluation(tickets[2], main, bonus))
        rows[2]["본번호일치수"] = pd.NA
        rows[2]["당첨등수"] = " "
        record = compare_saved_predictions(history, pd.DataFrame(rows))[0]
        self.assertEqual(record["main_hits"], [6, 0, 0])
        self.assertEqual(record["pending_evaluation_set_ids"], [1, 2])
        self.assertEqual(record["stored_evaluation_mismatches"], [
            {"set_id": 3, "column": "본번호일치수", "stored": None, "correct": 0},
            {"set_id": 3, "column": "당첨등수", "stored": None, "correct": "낙첨"},
        ])

    def test_saved_and_feedback_reports_distinguish_scattered_six_from_exact_six(self):
        from benchmark_audit import load_module
        history = dated_history(3)
        actual = history.iloc[-1][[f"번호{i}" for i in range(1, 7)]].tolist()
        outsiders = [n for n in range(1, 46) if n not in actual][:6]
        tickets = [actual[:3] + outsiders[:3], actual[3:] + outsiders[3:]]
        predictions = pd.DataFrame([
            {"예측회차": 3, "세트": i + 1,
             **{f"번호{j}": n for j, n in enumerate(ticket, 1)},
             **{f"실제번호{j}": n for j, n in enumerate(actual, 1)}}
            for i, ticket in enumerate(tickets)
        ])
        record = compare_saved_predictions(history, predictions)[0]
        self.assertTrue(record["all_six_scattered"])
        self.assertEqual(record["best_main_hits"], 3)
        app = load_module("feedback_test_app", Path(__file__).resolve().parent / "로또 당첨번호 예측.py")
        summary, details = app.calculate_prediction_feedback(predictions)
        self.assertEqual(summary["all_six_scattered_draws"], 1)
        self.assertEqual(summary["exact_six_draws"], 0)
        self.assertEqual(summary["mean_best_main_hits"], 3)
        self.assertEqual(details.iloc[0]["전체포함본번호수"], 6)
        self.assertEqual(details.iloc[0]["분산손실"], 3)

    def test_audit_fetches_missing_draw_without_changing_csv_or_generating_tickets(self):
        history = dated_history(4)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            history_path, prediction_path = root / "history.csv", root / "predictions.csv"
            history.iloc[:3].to_csv(history_path, index=False)
            predictions = history.iloc[-1:].rename(columns={"회차": "예측회차"}).assign(세트=1)
            predictions.to_csv(prediction_path, index=False)
            before = [p.read_bytes() for p in (history_path, prediction_path)]
            app = SimpleNamespace(CSV_FILE=history_path, PREDICTION_FILE=prediction_path,
                                  get_lotto_draw=Mock(side_effect=lambda n: history.iloc[n - 1].to_dict()),
                                  calculate_analysis_scores=lambda _: {},
                                  generate_prediction_sets=Mock(side_effect=AssertionError("no tickets")))
            before_cutoff = datetime(2003, 1, 4, 10, 59, tzinfo=timezone.utc)
            report = audit(app, now=before_cutoff)
            self.assertTrue(report["ready_for_generation"])
            self.assertEqual(report["comparisons"][0]["main_hits"], [6])
            self.assertEqual(report["logic_review"]["target_draw"], 5)
            self.assertEqual([c.args[0] for c in app.get_lotto_draw.call_args_list], [3, 4])
            self.assertEqual(before, [p.read_bytes() for p in (history_path, prediction_path)])
            self.assertEqual({p.name for p in root.iterdir()}, {"history.csv", "predictions.csv"})
            app.generate_prediction_sets.assert_not_called()
            # 같은 4회 결과를 공식 대조해도 한국시간 토요일 20시에는 5회 접수가 닫힌다.
            closed = audit(app, now=before_cutoff + timedelta(minutes=1))
            self.assertEqual(closed["official_status"], "matched")
            self.assertFalse(closed["ready_for_generation"])
            self.assertIn("판매 마감", closed["prediction_window_error"])
            app.get_lotto_draw.return_value = None
            app.get_lotto_draw.side_effect = None
            report = audit(app, now=before_cutoff)
            self.assertFalse(report["ready_for_generation"])
            self.assertEqual(report["official_status"], "unavailable")
            self.assertEqual({p.name for p in root.iterdir()}, {"history.csv", "predictions.csv"})

    def test_duplicate_and_fractional_saved_numbers_are_rejected(self):
        history = dated_history(3)
        predictions = history.iloc[-1:].rename(columns={"회차": "예측회차"}).assign(세트=1)
        with self.assertRaises(ValueError):
            compare_saved_predictions(history, pd.concat([predictions, predictions]))
        predictions["번호1"] = 1.5
        with self.assertRaises(ValueError):
            compare_saved_predictions(history, predictions)


if __name__ == "__main__":
    unittest.main()
