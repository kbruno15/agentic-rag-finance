from __future__ import annotations
from typing import List, Dict


def build_dashboard_summary(transactions: List[Dict]) -> str:
    if not transactions:
        return "No transaction data is available."

    total_income = sum(t["amount"] for t in transactions if t["type"] == "income")
    total_expenses = sum(t["amount"] for t in transactions if t["type"] == "expense")
    balance = total_income - total_expenses

    category_totals = {}
    for t in transactions:
        if t["type"] == "expense":
            category = t["category"]
            category_totals[category] = category_totals.get(category, 0) + t["amount"]

    biggest_category = "None"
    biggest_amount = 0.0
    if category_totals:
        biggest_category = max(category_totals, key=category_totals.get)
        biggest_amount = category_totals[biggest_category]

    category_lines = []
    for category, amount in sorted(category_totals.items(), key=lambda x: x[1], reverse=True):
        category_lines.append(f"- {category}: {amount:.2f}")

    category_text = "\n".join(category_lines) if category_lines else "- No expense categories"

    summary = f"""
User Financial Summary:
- Total income: {total_income:.2f}
- Total expenses: {total_expenses:.2f}
- Remaining balance: {balance:.2f}
- Biggest expense category: {biggest_category} ({biggest_amount:.2f})

Expense Category Totals:
{category_text}
""".strip()

    return summary