import math
import pandas as pd


def calculate_annual_demand(df, product_name=None):
    data = df.copy()

    data["OrderDate"] = pd.to_datetime(data["OrderDate"])

    if product_name is not None:
        data = data[data["ProductName"] == product_name]

    if data.empty:
        return 0

    min_date = data["OrderDate"].min()
    max_date = data["OrderDate"].max()

    period_days = (max_date - min_date).days + 1

    if period_days <= 0:
        return 0

    total_demand = data["OrderItemQuantity"].sum()

    annual_demand = total_demand * (365 / period_days)

    return annual_demand


def calculate_daily_demand(annual_demand, working_days=365):
    if working_days <= 0:
        return 0

    return annual_demand / working_days


def calculate_eoq(annual_demand, ordering_cost, holding_cost):
    if annual_demand <= 0 or ordering_cost <= 0 or holding_cost <= 0:
        return 0

    eoq = math.sqrt(
        (2 * annual_demand * ordering_cost) / holding_cost
    )

    return eoq


def calculate_ordering_cost(annual_demand, order_quantity, ordering_cost):
    if order_quantity <= 0:
        return 0

    return (annual_demand / order_quantity) * ordering_cost


def calculate_holding_cost(order_quantity, holding_cost):
    if order_quantity <= 0:
        return 0

    return (order_quantity / 2) * holding_cost


def calculate_total_cost(
    annual_demand,
    order_quantity,
    ordering_cost,
    holding_cost
):
    ordering = calculate_ordering_cost(
        annual_demand,
        order_quantity,
        ordering_cost
    )

    holding = calculate_holding_cost(
        order_quantity,
        holding_cost
    )

    return ordering + holding


def calculate_reorder_point(
    annual_demand,
    lead_time_days,
    safety_stock=0,
    working_days=365
):
    daily_demand = calculate_daily_demand(
        annual_demand,
        working_days
    )

    return (daily_demand * lead_time_days) + safety_stock


def calculate_orders_per_year(annual_demand, order_quantity):
    if order_quantity <= 0:
        return 0

    return annual_demand / order_quantity


def calculate_inventory_metrics(
    annual_demand,
    ordering_cost,
    holding_cost,
    lead_time_days,
    safety_stock=0,
    current_order_quantity=None,
    working_days=365
):
    eoq = calculate_eoq(
        annual_demand,
        ordering_cost,
        holding_cost
    )

    reorder_point = calculate_reorder_point(
        annual_demand,
        lead_time_days,
        safety_stock,
        working_days
    )

    optimized_cost = calculate_total_cost(
        annual_demand,
        eoq,
        ordering_cost,
        holding_cost
    )

    optimized_orders_per_year = calculate_orders_per_year(
        annual_demand,
        eoq
    )

    result = {
        "annual_demand": annual_demand,
        "eoq": eoq,
        "reorder_point": reorder_point,
        "optimized_total_cost": optimized_cost,
        "orders_per_year": optimized_orders_per_year
    }

    if current_order_quantity is not None and current_order_quantity > 0:
        current_cost = calculate_total_cost(
            annual_demand,
            current_order_quantity,
            ordering_cost,
            holding_cost
        )

        result["current_order_quantity"] = current_order_quantity
        result["current_total_cost"] = current_cost
        result["potential_annual_saving"] = max(
            0,
            current_cost - optimized_cost
        )

    return result