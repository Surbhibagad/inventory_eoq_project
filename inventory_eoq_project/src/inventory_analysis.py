import pandas as pd

from eoq_model import (
    calculate_annual_demand,
    calculate_eoq,
    calculate_reorder_point,
    calculate_total_cost,
    calculate_orders_per_year,
)


def load_cleaned_data(file_path):
    df = pd.read_csv(file_path)
    df["OrderDate"] = pd.to_datetime(df["OrderDate"], errors="coerce")
    return df


def get_product_summary(
    df,
    ordering_cost=500.0,
    holding_cost=100.0,
    lead_time_days=7,
    safety_stock=100.0,
    working_days=365,
):
    products = []

    for product_name in sorted(df["ProductName"].dropna().unique()):
        product_df = df[df["ProductName"] == product_name].copy()

        annual_demand = calculate_annual_demand(
            product_df,
            product_name=None,
        )

        eoq = calculate_eoq(
            annual_demand,
            ordering_cost,
            holding_cost,
        )

        reorder_point = calculate_reorder_point(
            annual_demand,
            lead_time_days,
            safety_stock,
            working_days,
        )

        optimized_total_cost = calculate_total_cost(
            annual_demand,
            eoq,
            ordering_cost,
            holding_cost,
        )

        orders_per_year = calculate_orders_per_year(
            annual_demand,
            eoq,
        )

        current_order_quantity = product_df["OrderItemQuantity"].mean()

        current_total_cost = calculate_total_cost(
            annual_demand,
            current_order_quantity,
            ordering_cost,
            holding_cost,
        )

        potential_saving = max(
            0,
            current_total_cost - optimized_total_cost,
        )

        current_stock = product_df["TotalItemQuantity"].iloc[-1]

        if current_stock <= reorder_point:
            reorder_status = "Reorder Required"
        else:
            reorder_status = "Stock Sufficient"

        quantity_difference = abs(
            current_order_quantity - eoq
        )

        difference_percentage = (
            quantity_difference / eoq * 100
            if eoq > 0
            else 0
        )

        if difference_percentage >= 25:
            optimization_status = "Needs Optimization"
        else:
            optimization_status = "Near Optimal"

        products.append(
            {
                "ProductName": product_name,
                "AnnualDemand": round(annual_demand, 2),
                "CurrentOrderQuantity": round(current_order_quantity, 2),
                "EOQ": round(eoq, 2),
                "ReorderPoint": round(reorder_point, 2),
                "CurrentStock": round(current_stock, 2),
                "OrdersPerYear": round(orders_per_year, 2),
                "CurrentTotalCost": round(current_total_cost, 2),
                "OptimizedTotalCost": round(optimized_total_cost, 2),
                "PotentialAnnualSaving": round(potential_saving, 2),
                "ReorderStatus": reorder_status,
                "OptimizationStatus": optimization_status,
            }
        )

    return pd.DataFrame(products)


def get_overall_summary(product_summary):
    return {
        "TotalProducts": len(product_summary),
        "TotalCurrentCost": product_summary["CurrentTotalCost"].sum(),
        "TotalOptimizedCost": product_summary["OptimizedTotalCost"].sum(),
        "TotalPotentialSavings": product_summary[
            "PotentialAnnualSaving"
        ].sum(),
        "ProductsNeedingReorder": (
            product_summary["ReorderStatus"] == "Reorder Required"
        ).sum(),
        "ProductsNeedingOptimization": (
            product_summary["OptimizationStatus"] == "Needs Optimization"
        ).sum(),
    }


if __name__ == "__main__":
    input_file = "data/processed/inventory_cleaned.csv"

    df = load_cleaned_data(input_file)

    product_summary = get_product_summary(df)

    overall_summary = get_overall_summary(product_summary)

    print("\nINVENTORY ANALYSIS")
    print("-" * 40)

    print(f"Total Products: {overall_summary['TotalProducts']}")
    print(
        f"Current Inventory Cost: "
        f"{overall_summary['TotalCurrentCost']:.2f}"
    )
    print(
        f"Optimized Inventory Cost: "
        f"{overall_summary['TotalOptimizedCost']:.2f}"
    )
    print(
        f"Potential Annual Savings: "
        f"{overall_summary['TotalPotentialSavings']:.2f}"
    )
    print(
        f"Products Needing Reorder: "
        f"{overall_summary['ProductsNeedingReorder']}"
    )
    print(
        f"Products Needing Optimization: "
        f"{overall_summary['ProductsNeedingOptimization']}"
    )

    print("\nTop 5 Products by Potential Savings:")
    print(
        product_summary[
            [
                "ProductName",
                "EOQ",
                "CurrentOrderQuantity",
                "PotentialAnnualSaving",
            ]
        ]
        .sort_values(
            "PotentialAnnualSaving",
            ascending=False,
        )
        .head(5)
        .to_string(index=False)
    )
    