"""Tests for deterministic financial calculation tools."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from langgraph_agents.expansion.formula_registry import FORMULA_PLANS, normalize_metric
from langgraph_agents.solving.calculators import (
    CALCULATION_TOOL_BY_NAME,
    calculate_cash_ratio,
    calculate_current_ratio,
    calculate_days_sales_outstanding,
    calculate_debt_to_asset_ratio,
    calculate_debt_to_equity_ratio,
    calculate_equity_to_assets,
    calculate_cashflow_to_profit,
    calculate_gross_margin,
    calculate_interest_coverage,
    calculate_inventory_turnover,
    calculate_net_margin,
    calculate_net_profit_growth,
    calculate_operating_profit_margin,
    calculate_quick_ratio,
    calculate_receivables_turnover,
    calculate_revenue_growth,
    calculate_roa,
    calculate_roe,
    calculate_total_asset_turnover,
)


class FinancialCalculatorTests(unittest.TestCase):
    def test_evaluation_dataset_metrics_resolve_to_supported_formulas(self):
        dataset_metrics = {
            "asset_turnover",
            "cash_ratio",
            "cashflow_to_profit",
            "current_ratio",
            "debt_to_assets",
            "equity_to_assets",
            "gross_profit_margin",
            "net_profit_growth",
            "net_profit_margin",
            "operating_profit_margin",
            "return_on_assets",
            "return_on_equity",
            "revenue_growth",
        }
        self.assertEqual(
            {metric for metric in dataset_metrics if normalize_metric(metric) is None},
            set(),
        )

    def test_calculator_tools_cover_every_formula_plan(self):
        self.assertEqual(
            set(CALCULATION_TOOL_BY_NAME),
            {plan["tool_name"] for plan in FORMULA_PLANS.values()},
        )
        calculator = CALCULATION_TOOL_BY_NAME["calculate_net_working_capital"]
        self.assertEqual(calculator.invoke({"current_assets": 75, "current_liabilities": 100}), -25)

    def test_liquidity_and_leverage_calculators(self):
        self.assertEqual(calculate_current_ratio.invoke({
            "current_assets": 100, "current_liabilities": 50
        }), 2)
        self.assertEqual(calculate_quick_ratio.invoke({
            "current_assets": 100, "inventory": 20, "current_liabilities": 40
        }), 2)
        self.assertEqual(calculate_cash_ratio.invoke({
            "cash_and_equivalents": 20, "current_liabilities": 40
        }), 0.5)
        self.assertEqual(calculate_debt_to_asset_ratio.invoke({
            "total_liabilities": 40, "total_assets": 100
        }), 40)
        self.assertEqual(calculate_equity_to_assets.invoke({
            "total_equity": 60, "total_assets": 100
        }), 60)
        self.assertAlmostEqual(calculate_debt_to_equity_ratio.invoke({
            "total_liabilities": 40, "total_equity": 60
        }), 2 / 3)
        self.assertEqual(calculate_interest_coverage.invoke({
            "ebit": 10, "interest_expense": 2
        }), 5)

    def test_activity_calculators_use_period_averages_and_365_days(self):
        self.assertEqual(calculate_inventory_turnover.invoke({
            "cost_of_goods_sold": 80, "beginning_inventory": 10, "ending_inventory": 30
        }), 4)
        self.assertEqual(calculate_days_sales_outstanding.invoke({
            "beginning_receivables": 10, "ending_receivables": 20, "net_revenue": 100
        }), 54.75)
        self.assertAlmostEqual(calculate_receivables_turnover.invoke({
            "net_revenue": 100, "beginning_receivables": 10, "ending_receivables": 20
        }), 100 / 15)
        self.assertEqual(calculate_total_asset_turnover.invoke({
            "net_revenue": 100, "beginning_total_assets": 40, "ending_total_assets": 60
        }), 2)

    def test_profitability_calculators(self):
        self.assertEqual(calculate_gross_margin.invoke({
            "gross_profit": 25, "net_revenue": 100
        }), 25)
        self.assertEqual(calculate_net_margin.invoke({
            "net_income": 10, "net_revenue": 100
        }), 10)
        self.assertEqual(calculate_operating_profit_margin.invoke({
            "operating_profit": 15, "net_revenue": 100
        }), 15)
        self.assertEqual(calculate_revenue_growth.invoke({
            "current_net_revenue": 110, "previous_net_revenue": 100
        }), 10)
        self.assertEqual(calculate_net_profit_growth.invoke({
            "current_net_income": 90, "previous_net_income": 100
        }), -10)
        self.assertEqual(calculate_cashflow_to_profit.invoke({
            "operating_cash_flow": 25, "net_income": 20
        }), 125)
        self.assertEqual(calculate_roa.invoke({
            "net_income": 10, "beginning_total_assets": 40, "ending_total_assets": 60
        }), 20)
        self.assertEqual(calculate_roe.invoke({
            "net_income": 10, "beginning_equity": 20, "ending_equity": 30
        }), 40)

    def test_zero_denominator_is_reported(self):
        with self.assertRaisesRegex(ValueError, "denominator is zero"):
            calculate_current_ratio.invoke({
                "current_assets": 100, "current_liabilities": 0
            })

    def test_non_finite_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite number"):
            calculate_gross_margin.invoke({
                "gross_profit": math.nan, "net_revenue": 100
            })

    def test_unknown_calculator_is_reported(self):
        from langgraph_agents.solving.calculators import get_calculation_tool

        with self.assertRaisesRegex(ValueError, "Unsupported calculation tool"):
            get_calculation_tool("calculate_unknown")


if __name__ == "__main__":
    unittest.main()
