from __future__ import annotations

from typing import Optional

from agent.types import Plan

CAMPAIGN_YEAR = "2013"


def _month_filters(date_range: Optional[tuple]) -> tuple[Optional[str], Optional[str]]:
    if not date_range:
        return None, None
    return date_range[0][5:7], date_range[1][5:7]


def build_sql(plan: Plan) -> str:
    metric = plan.metric or "generic_sql"
    month_start, month_end = _month_filters(plan.date_range)

    if metric == "top_category_qty":
        month_clause = ""
        if month_start:
            month_clause = f"WHERE strftime('%Y', o.OrderDate) = '{CAMPAIGN_YEAR}' AND strftime('%m', o.OrderDate) BETWEEN '{month_start}' AND '{month_end or month_start}'"
        return f"""
        SELECT c.CategoryName AS category, SUM(od.Quantity) AS quantity
        FROM orders o
        JOIN order_items od ON od.OrderID = o.OrderID
        JOIN products p ON p.ProductID = od.ProductID
        JOIN categories c ON c.CategoryID = p.CategoryID
        {month_clause}
        GROUP BY c.CategoryName
        ORDER BY quantity DESC
        LIMIT 1;
        """

    if metric == "aov":
        month_clause = ""
        if month_start:
            month_clause = f"WHERE strftime('%Y', o.OrderDate) = '{CAMPAIGN_YEAR}' AND strftime('%m', o.OrderDate) BETWEEN '{month_start}' AND '{month_end or month_start}'"
        return f"""
        SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) / COUNT(DISTINCT o.OrderID) AS aov
        FROM orders o
        JOIN order_items od ON od.OrderID = o.OrderID
        {month_clause};
        """

    if metric == "top_products_revenue":
        return """
        SELECT p.ProductName AS product, SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS revenue
        FROM order_items od
        JOIN products p ON p.ProductID = od.ProductID
        GROUP BY p.ProductName
        ORDER BY revenue DESC
        LIMIT 3;
        """

    if metric == "category_revenue":
        category = plan.category or "Beverages"
        month_clause = ""
        if month_start:
            month_clause = f"WHERE strftime('%Y', o.OrderDate) = '{CAMPAIGN_YEAR}' AND strftime('%m', o.OrderDate) BETWEEN '{month_start}' AND '{month_end or month_start}'"
        return f"""
        SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS revenue
        FROM orders o
        JOIN order_items od ON od.OrderID = o.OrderID
        JOIN products p ON p.ProductID = od.ProductID
        JOIN categories c ON c.CategoryID = p.CategoryID
        {month_clause if month_clause else "WHERE 1=1"}
        AND c.CategoryName = '{category}';
        """

    if metric == "gross_margin":
        return f"""
        SELECT c.CompanyName AS customer,
               SUM((od.UnitPrice - (od.UnitPrice * 0.7)) * od.Quantity * (1 - od.Discount)) AS margin
        FROM orders o
        JOIN order_items od ON od.OrderID = o.OrderID
        JOIN customers c ON c.CustomerID = o.CustomerID
        WHERE strftime('%Y', o.OrderDate) = '{CAMPAIGN_YEAR}'
        GROUP BY c.CompanyName
        ORDER BY margin DESC
        LIMIT 1;
        """

    # Fallback generic revenue query.
    return """
    SELECT p.ProductName AS product, SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS revenue
    FROM order_items od
    JOIN products p ON p.ProductID = od.ProductID
    GROUP BY p.ProductName
    ORDER BY revenue DESC
    LIMIT 5;
    """
