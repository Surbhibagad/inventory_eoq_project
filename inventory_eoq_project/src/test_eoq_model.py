import pandas as pd

from eoq_model import (
    calculate_annual_demand,
    calculate_eoq,
    calculate_reorder_point,
    calculate_total_cost
)


df = pd.read_csv(
    "data/processed/inventory_cleaned.csv"
)

product = df["ProductName"].iloc[0]

annual_demand = calculate_annual_demand(
    df,
    product
)

ordering_cost = 500
holding_cost = 100
lead_time = 15
safety_stock = 50

eoq = calculate_eoq(
    annual_demand,
    ordering_cost,
    holding_cost
)

rop = calculate_reorder_point(
    annual_demand,
    lead_time,
    safety_stock
)

total_cost = calculate_total_cost(
    annual_demand,
    eoq,
    ordering_cost,
    holding_cost
)

print("\nEOQ MODEL TEST")
print("-----------------------------")
print("Product:", product)
print("Annual Demand:", round(annual_demand, 2))
print("Ordering Cost:", ordering_cost)
print("Holding Cost:", holding_cost)
print("EOQ:", round(eoq, 2))
print("Reorder Point:", round(rop, 2))
print("Optimized Total Cost:", round(total_cost, 2))