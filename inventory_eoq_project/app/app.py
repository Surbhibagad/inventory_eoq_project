import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "inventory_cleaned.csv"
)


PWI_FILE = (
    BASE_DIR
    / "data"
    / "raw"
    / "product_warehouse_inventory.csv"
)


st.set_page_config(
    page_title="Explainable AI-Based Predictive Inventory Management",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_inventory_data():
    df = pd.read_csv(DATA_FILE)

    df["OrderDate"] = pd.to_datetime(
        df["OrderDate"],
        errors="coerce",
    )

    return df


@st.cache_data
def load_pwi_data():
    df = pd.read_csv(PWI_FILE)

    df["last_restock_date"] = pd.to_datetime(
        df["last_restock_date"],
        errors="coerce",
    )

    return df


def calculate_annual_demand(product_df):

    product_df = product_df.dropna(
        subset=[
            "OrderDate",
            "OrderItemQuantity",
        ]
    )

    if product_df.empty:
        return 0.0

    min_date = product_df["OrderDate"].min()

    max_date = product_df["OrderDate"].max()

    period_days = (
        max_date - min_date
    ).days + 1

    if period_days <= 0:
        return 0.0

    total_quantity = (
        product_df["OrderItemQuantity"].sum()
    )

    return (
        total_quantity
        * (365 / period_days)
    )


def calculate_eoq(
    annual_demand,
    ordering_cost,
    holding_cost,
):

    if (
        annual_demand <= 0
        or ordering_cost <= 0
        or holding_cost <= 0
    ):
        return 0.0

    return math.sqrt(
        (
            2
            * annual_demand
            * ordering_cost
        )
        / holding_cost
    )


def calculate_ordering_cost(
    annual_demand,
    order_quantity,
    ordering_cost,
):

    if order_quantity <= 0:
        return 0.0

    return (
        annual_demand
        / order_quantity
    ) * ordering_cost


def calculate_holding_cost(
    order_quantity,
    holding_cost,
):

    if order_quantity <= 0:
        return 0.0

    return (
        order_quantity / 2
    ) * holding_cost


def calculate_total_cost(
    annual_demand,
    order_quantity,
    ordering_cost,
    holding_cost,
):

    ordering = calculate_ordering_cost(
        annual_demand,
        order_quantity,
        ordering_cost,
    )

    holding = calculate_holding_cost(
        order_quantity,
        holding_cost,
    )

    return ordering + holding


def calculate_reorder_point(
    annual_demand,
    lead_time,
    safety_stock,
    working_days,
):

    if working_days <= 0:
        return 0.0

    daily_demand = (
        annual_demand / working_days
    )

    return (
        daily_demand
        * lead_time
    ) + safety_stock


def calculate_inventory_health(
    current_quantity,
    eoq,
    current_stock,
    reorder_point,
):

    score = 100

    if eoq > 0:

        difference = (
            abs(
                current_quantity - eoq
            )
            / eoq
        )

        if difference > 0.50:
            score -= 35

        elif difference > 0.25:
            score -= 20

        elif difference > 0.10:
            score -= 10

    if current_stock <= reorder_point:

        score -= 30

    elif (
        current_stock
        <= reorder_point * 1.15
    ):

        score -= 15

    return max(
        0,
        min(
            100,
            int(score),
        ),
    )


def inventory_recommendation(
    current_quantity,
    eoq,
    current_stock,
    reorder_point,
):

    messages = []

    if current_stock <= reorder_point:

        messages.append(
            "Current stock is at or below "
            "the reorder point. "
            "A replenishment order should "
            "be considered."
        )

    if current_quantity > eoq * 1.25:

        messages.append(
            "The current transaction quantity "
            "is considerably higher than EOQ. "
            "Lower quantities may reduce "
            "holding costs."
        )

    elif current_quantity < eoq * 0.75:

        messages.append(
            "The current transaction quantity "
            "is considerably lower than EOQ. "
            "Larger quantities may reduce "
            "ordering frequency."
        )

    if not messages:

        messages.append(
            "The current inventory position "
            "is reasonably close to the "
            "EOQ-based policy."
        )

    return messages


@st.cache_resource
def train_demand_model(pwi_df):

    feature_columns = [

        "stock_level",

        "reorder_point",

        "reorder_frequency_days",

        "lead_time_days",

        "daily_demand",

        "demand_std_dev",

        "item_popularity_score",

        "handling_cost_per_unit",

        "unit_price",

        "holding_cost_per_unit_day",

        "stockout_count_last_month",

        "order_fulfillment_rate",

        "total_orders_last_month",

        "turnover_ratio",

        "layout_efficiency_score",

    ]

    target_column = (
        "forecasted_demand_next_7d"
    )

    model_data = pwi_df[
        feature_columns
        + [target_column]
    ].copy()

    model_data = model_data.dropna()

    X = model_data[
        feature_columns
    ]

    y = model_data[
        target_column
    ]

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
        )
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
    )

    predictions = model.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    rmse = math.sqrt(
        mean_squared_error(
            y_test,
            predictions,
        )
    )

    r2 = r2_score(
        y_test,
        predictions,
    )

    return (
        model,
        feature_columns,
        mae,
        rmse,
        r2,
    )


def calculate_profit(
    predicted_demand,
    selling_price,
    product_cost,
    inventory_cost,
):

    expected_revenue = (
        predicted_demand
        * selling_price
    )

    expected_product_cost = (
        predicted_demand
        * product_cost
    )

    expected_profit = (
        expected_revenue
        - expected_product_cost
        - inventory_cost
    )

    return (
        expected_revenue,
        expected_product_cost,
        expected_profit,
    )


def get_stock_status(
    current_stock,
    reorder_point,
    predicted_demand,
):

    if current_stock <= reorder_point:

        return "Understock"

    if (
        current_stock
        > predicted_demand * 1.5
    ):

        return "Overstock"

    return "Optimal"


def final_recommendation(
    predicted_demand,
    eoq,
    current_stock,
    reorder_point,
    warehouse_capacity,
    required_capacity,
    total_cost,
    expected_profit,
):

    messages = []

    messages.append(
        f"AI predicts a future demand of "
        f"{predicted_demand:,.0f} units."
    )

    messages.append(
        f"EOQ recommends ordering "
        f"{eoq:,.0f} units at a time."
    )

    if warehouse_capacity >= required_capacity:

        messages.append(
            "The warehouse has sufficient "
            "capacity for the recommended "
            "order quantity."
        )

    else:

        messages.append(
            "The warehouse does not have "
            "sufficient capacity for the "
            "recommended EOQ quantity."
        )

    if current_stock <= reorder_point:

        messages.append(
            "Current stock is low compared "
            "with the reorder point, so "
            "replenishment should be considered."
        )

    else:

        messages.append(
            "Current stock is currently "
            "above the reorder point."
        )

    messages.append(
        f"Estimated inventory cost is "
        f"₹{total_cost:,.0f}."
    )

    if expected_profit > 0:

        messages.append(
            f"The estimated profit is positive "
            f"at ₹{expected_profit:,.0f}."
        )

    else:

        messages.append(
            "The estimated profit is not "
            "positive. The inventory decision "
            "should be reviewed."
        )

    return messages


inventory_df = load_inventory_data()

pwi_df = load_pwi_data()


(
    demand_model,
    feature_columns,
    mae,
    rmse,
    r2,
) = train_demand_model(
    pwi_df
)


st.title(
    "Explainable AI-Based Predictive Inventory Management and Stock Optimization"
)

st.caption(
    "Warehouse prediction, Explainable AI, EOQ, warehouse analysis, cost optimization and profit analysis"
)


st.divider()


with st.sidebar:

    st.header(
        "Inventory Parameters"
    )

    ordering_cost = st.number_input(

        "Ordering cost per order",

        min_value=0.01,

        value=500.0,

        step=50.0,

    )

    holding_cost = st.number_input(

        "Holding cost per unit per year",

        min_value=0.01,

        value=100.0,

        step=10.0,

    )

    safety_stock = st.number_input(

        "Safety stock",

        min_value=0.0,

        value=100.0,

        step=10.0,

    )

    working_days = st.number_input(

        "Working days per year",

        min_value=1,

        max_value=366,

        value=365,

        step=1,

    )

    st.divider()

    st.header(
        "Warehouse Capacity"
    )

    warehouse_capacity = st.number_input(

        "Available warehouse capacity (units)",

        min_value=1.0,

        value=1000.0,

        step=100.0,

    )


st.subheader(
    "1. Product Inventory Analysis"
)


products = sorted(

    inventory_df[
        "ProductName"
    ]
    .dropna()
    .unique()
    .tolist()

)


selected_product = st.selectbox(

    "Select Product",

    products,

)


product_df = inventory_df[

    inventory_df[
        "ProductName"
    ]
    == selected_product

].copy()


annual_demand = calculate_annual_demand(
    product_df
)


current_order_quantity = (

    product_df[
        "OrderItemQuantity"
    ].mean()

)


current_stock = (

    product_df[
        "TotalItemQuantity"
    ].iloc[-1]

)


eoq_historical = calculate_eoq(

    annual_demand,

    ordering_cost,

    holding_cost,

)


lead_time = 7


reorder_point_historical = (

    calculate_reorder_point(

        annual_demand,

        lead_time,

        safety_stock,

        working_days,

    )

)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(

        "Historical Annual Demand",

        f"{annual_demand:,.0f}",

    )


with col2:

    st.metric(

        "Historical EOQ",

        f"{eoq_historical:,.0f}",

    )


with col3:

    st.metric(

        "Current Stock",

        f"{current_stock:,.0f}",

    )


with col4:

    st.metric(

        "Reorder Point",

        f"{reorder_point_historical:,.0f}",

    )


st.divider()


st.subheader(
    "2. Warehouse Prediction"
)


# Only warehouses that this product has actually been stored in are shown -
# no independent, unrelated "pick any item_id" dropdown any more.
eligible_df = pwi_df[

    pwi_df["ProductName"] == selected_product

].copy()


if eligible_df.empty:

    st.warning(

        f"No warehouse inventory records are linked to '{selected_product}' yet. "
        "Add a Product-Warehouse-Inventory record for this product to continue."

    )

    st.stop()


warehouse_options = sorted(

    eligible_df["WarehouseName"].dropna().unique().tolist()

)


selected_warehouse = st.selectbox(

    "Select Warehouse (only warehouses eligible for this product are shown)",

    warehouse_options,

)


warehouse_df = eligible_df[

    eligible_df["WarehouseName"] == selected_warehouse

].copy()


if len(warehouse_df) > 1:

    item_options = sorted(

        warehouse_df["item_id"].unique().tolist()

    )

    selected_item = st.selectbox(

        f"Select Inventory Record ({len(item_options)} available at {selected_warehouse})",

        item_options,

    )

    selected_item_df = warehouse_df[

        warehouse_df["item_id"] == selected_item

    ].copy()

else:

    selected_item_df = warehouse_df

    selected_item = selected_item_df["item_id"].iloc[0]


selected_row = (

    selected_item_df.iloc[0]

)


X_selected = pd.DataFrame(

    [selected_row[feature_columns]],

    columns=feature_columns,

)


predicted_demand_7d = (

    demand_model.predict(
        X_selected
    )[0]

)


predicted_annual_demand = (

    predicted_demand_7d
    * (365 / 7)

)


ai_col1, ai_col2, ai_col3 = st.columns(3)


with ai_col1:

    st.metric(

        "Predicted Demand (Next 7 Days)",

        f"{predicted_demand_7d:,.2f}",

    )


with ai_col2:

    st.metric(

        "Estimated Annual Demand",

        f"{predicted_annual_demand:,.0f}",

    )


with ai_col3:

    st.metric(

        "ML Model",

        "Random Forest",

    )


st.divider()


st.subheader(
    "3. ML Model Performance"
)


model_col1, model_col2, model_col3 = st.columns(3)


with model_col1:

    st.metric(

        "MAE",

        f"{mae:.2f}",

    )


with model_col2:

    st.metric(

        "RMSE",

        f"{rmse:.2f}",

    )


with model_col3:

    st.metric(

        "R² Score",

        f"{r2:.3f}",

    )


st.caption(

    "The model predicts forecasted demand for the next 7 days using warehouse and inventory-related features."

)


st.divider()


st.subheader(
    "4. Explainable AI - Why was this demand predicted?"
)


explainer = shap.TreeExplainer(
    demand_model
)


shap_values = explainer.shap_values(
    X_selected
)


shap_array = np.array(
    shap_values
)


feature_importance_df = pd.DataFrame(

    {

        "Feature": feature_columns,

        "SHAP Impact":

        shap_array[0],

    }

)


feature_importance_df[
    "Absolute Impact"
] = (

    feature_importance_df[
        "SHAP Impact"
    ].abs()

)


feature_importance_df = (

    feature_importance_df

    .sort_values(

        "Absolute Impact",

        ascending=False,

    )

    .head(10)

)


st.write(

    "The following factors had the greatest influence on the AI demand prediction."

)


st.dataframe(

    feature_importance_df[

        [

            "Feature",

            "SHAP Impact",

        ]

    ],

    use_container_width=True,

    hide_index=True,

)


shap_fig = go.Figure()


shap_fig.add_trace(

    go.Bar(

        x=feature_importance_df[
            "SHAP Impact"
        ],

        y=feature_importance_df[
            "Feature"
        ],

        orientation="h",

        name="SHAP Impact",

    )

)


shap_fig.update_layout(

    title="SHAP Feature Impact",

    xaxis_title=(
        "Impact on Predicted Demand"
    ),

    yaxis_title="Feature",

    height=500,

    template="plotly_white",

)


st.plotly_chart(

    shap_fig,

    use_container_width=True,

)


st.divider()


st.subheader(
    "5. EOQ Based on AI Predicted Demand"
)


pwi_holding_cost = (

    selected_row[
        "holding_cost_per_unit_day"
    ]

    * 365

)


final_holding_cost = max(

    holding_cost,

    pwi_holding_cost,

)


eoq_predicted = calculate_eoq(

    predicted_annual_demand,

    ordering_cost,

    final_holding_cost,

)


lead_time_ai = int(

    selected_row[
        "lead_time_days"
    ]

)


reorder_point_ai = (

    calculate_reorder_point(

        predicted_annual_demand,

        lead_time_ai,

        safety_stock,

        working_days,

    )

)


eoq_col1, eoq_col2, eoq_col3 = st.columns(3)


with eoq_col1:

    st.metric(

        "AI-Based EOQ",

        f"{eoq_predicted:,.0f} units",

    )


with eoq_col2:

    st.metric(

        "AI-Based Reorder Point",

        f"{reorder_point_ai:,.0f} units",

    )


with eoq_col3:

    st.metric(

        "Lead Time",

        f"{lead_time_ai} days",

    )


st.caption(

    "The predicted demand generated by the AI model is converted into estimated annual demand and used as the demand input for EOQ."

)


st.divider()


st.subheader(
    "6. Warehouse Analysis"
)


warehouse_stock = (

    selected_row[
        "stock_level"
    ]

)


warehouse_reorder_point = (

    selected_row[
        "reorder_point"
    ]

)


available_capacity = warehouse_capacity


required_capacity = eoq_predicted


capacity_remaining = (

    available_capacity
    - required_capacity

)


warehouse_status = (

    "Enough Capacity"

    if available_capacity
    >= required_capacity

    else "Insufficient Capacity"

)


warehouse_col1, warehouse_col2, warehouse_col3, warehouse_col4 = (

    st.columns(4)

)


with warehouse_col1:

    st.metric(

        "Current Warehouse Stock",

        f"{warehouse_stock:,.0f}",

    )


with warehouse_col2:

    st.metric(

        "Available Capacity",

        f"{available_capacity:,.0f}",

    )


with warehouse_col3:

    st.metric(

        "Space Required for EOQ",

        f"{required_capacity:,.0f}",

    )


with warehouse_col4:

    st.metric(

        "Layout Efficiency",

        f"{selected_row['layout_efficiency_score']:.2f}",

    )


st.write(

    f"Warehouse: {selected_row['WarehouseName']}"
)


st.write(

    f"Storage Location: {selected_row['storage_location_id']}"
)


st.write(

    f"Warehouse Zone: {selected_row['zone']}"
)


st.write(

    f"Warehouse Capacity Status: {warehouse_status}"
)


if warehouse_status == "Enough Capacity":

    st.success(

        f"The warehouse can accommodate the EOQ quantity. "
        f"Capacity remaining after storing the order: "
        f"{capacity_remaining:,.0f} units."

    )

else:

    st.error(

        f"The warehouse does not have enough capacity. "
        f"Additional capacity required: "
        f"{abs(capacity_remaining):,.0f} units."

    )


st.divider()


st.subheader(
    "7. Stock Optimization"
)


stock_status = get_stock_status(

    warehouse_stock,

    warehouse_reorder_point,

    predicted_demand_7d,

)


stock_col1, stock_col2, stock_col3 = st.columns(3)


with stock_col1:

    st.metric(

        "Current Stock",

        f"{warehouse_stock:,.0f}",

    )


with stock_col2:

    st.metric(

        "Dataset Reorder Point",

        f"{warehouse_reorder_point:,.0f}",

    )


with stock_col3:

    st.metric(

        "Stock Status",

        stock_status,

    )


if stock_status == "Understock":

    st.warning(

        "Stock is at or below the reorder point. "
        "A replenishment order should be considered."

    )

elif stock_status == "Overstock":

    st.warning(

        "Current stock is considerably higher "
        "than predicted demand. Avoid unnecessary "
        "additional inventory."

    )

else:

    st.success(

        "Current stock is within a relatively "
        "balanced range."

    )


st.divider()


st.subheader(
    "8. Cost Analysis"
)


ordering_cost_ai = (

    calculate_ordering_cost(

        predicted_annual_demand,

        eoq_predicted,

        ordering_cost,

    )

)


holding_cost_ai = (

    calculate_holding_cost(

        eoq_predicted,

        final_holding_cost,

    )

)


total_inventory_cost_ai = (

    ordering_cost_ai
    + holding_cost_ai

)


cost_col1, cost_col2, cost_col3 = st.columns(3)


with cost_col1:

    st.metric(

        "Ordering Cost",

        f"₹{ordering_cost_ai:,.0f}",

    )


with cost_col2:

    st.metric(

        "Holding Cost",

        f"₹{holding_cost_ai:,.0f}",

    )


with cost_col3:

    st.metric(

        "Total Inventory Cost",

        f"₹{total_inventory_cost_ai:,.0f}",

    )


st.divider()


st.subheader(
    "9. Profit Analysis"
)


selling_price = (

    selected_row[
        "unit_price"
    ]

)


estimated_product_cost = (

    selling_price * 0.70

)


(

    expected_revenue,

    expected_product_cost,

    expected_profit,

) = calculate_profit(

    predicted_annual_demand,

    selling_price,

    estimated_product_cost,

    total_inventory_cost_ai,

)


profit_col1, profit_col2, profit_col3, profit_col4 = (

    st.columns(4)

)


with profit_col1:

    st.metric(

        "Expected Revenue",

        f"₹{expected_revenue:,.0f}",

    )


with profit_col2:

    st.metric(

        "Estimated Product Cost",

        f"₹{expected_product_cost:,.0f}",

    )


with profit_col3:

    st.metric(

        "Inventory Cost",

        f"₹{total_inventory_cost_ai:,.0f}",

    )


with profit_col4:

    st.metric(

        "Estimated Profit",

        f"₹{expected_profit:,.0f}",

    )


st.caption(

    "Estimated product cost is currently calculated as 70% of unit price because the dataset does not contain a product purchase cost column."

)


st.divider()


st.subheader(
    "10. Final AI-Based Recommendation"
)


final_messages = final_recommendation(

    predicted_demand_7d,

    eoq_predicted,

    warehouse_stock,

    warehouse_reorder_point,

    available_capacity,

    required_capacity,

    total_inventory_cost_ai,

    expected_profit,

)


for message in final_messages:

    st.write(
        "• " + message
    )


st.divider()


st.subheader(
    "11. Historical EOQ Cost Optimization"
)


current_ordering_cost = (

    calculate_ordering_cost(

        annual_demand,

        current_order_quantity,

        ordering_cost,

    )

)


current_holding_cost = (

    calculate_holding_cost(

        current_order_quantity,

        holding_cost,

    )

)


current_total_cost = (

    current_ordering_cost
    + current_holding_cost

)


optimized_ordering_cost = (

    calculate_ordering_cost(

        annual_demand,

        eoq_historical,

        ordering_cost,

    )

)


optimized_holding_cost = (

    calculate_holding_cost(

        eoq_historical,

        holding_cost,

    )

)


optimized_total_cost = (

    optimized_ordering_cost
    + optimized_holding_cost

)


potential_savings = max(

    0,

    current_total_cost
    - optimized_total_cost,

)


comparison = pd.DataFrame(

    {

        "Metric": [

            "Order Quantity",

            "Ordering Cost",

            "Holding Cost",

            "Total Inventory Cost",

        ],

        "Current / Observed": [

            current_order_quantity,

            current_ordering_cost,

            current_holding_cost,

            current_total_cost,

        ],

        "EOQ-Based": [

            eoq_historical,

            optimized_ordering_cost,

            optimized_holding_cost,

            optimized_total_cost,

        ],

    }

)


st.dataframe(

    comparison.style.format(

        {

            "Current / Observed": "{:,.2f}",

            "EOQ-Based": "{:,.2f}",

        }

    ),

    use_container_width=True,

    hide_index=True,

)


st.metric(

    "Potential Historical Annual Savings",

    f"₹{potential_savings:,.0f}",

)


st.divider()


st.subheader(
    "12. EOQ Cost Optimization Curve"
)


max_quantity = max(

    eoq_predicted * 2.5,

    current_order_quantity * 1.5,

)


quantity_values = np.linspace(

    max(

        1,

        eoq_predicted * 0.2,

    ),

    max_quantity,

    100,

)


ordering_values = [

    calculate_ordering_cost(

        predicted_annual_demand,

        q,

        ordering_cost,

    )

    for q in quantity_values

]


holding_values = [

    calculate_holding_cost(

        q,

        final_holding_cost,

    )

    for q in quantity_values

]


total_values = [

    ordering_value
    + holding_value

    for ordering_value, holding_value

    in zip(

        ordering_values,

        holding_values,

    )

]


fig = go.Figure()


fig.add_trace(

    go.Scatter(

        x=quantity_values,

        y=ordering_values,

        mode="lines",

        name="Ordering Cost",

    )

)


fig.add_trace(

    go.Scatter(

        x=quantity_values,

        y=holding_values,

        mode="lines",

        name="Holding Cost",

    )

)


fig.add_trace(

    go.Scatter(

        x=quantity_values,

        y=total_values,

        mode="lines",

        name="Total Cost",

    )

)


fig.add_vline(

    x=eoq_predicted,

    line_dash="dash",

    annotation_text=(

        f"AI-Based EOQ = "
        f"{eoq_predicted:,.0f}"

    ),

)


fig.update_layout(

    xaxis_title="Order Quantity",

    yaxis_title="Annual Cost",

    height=500,

    margin=dict(

        l=40,

        r=40,

        t=40,

        b=40,

    ),

    template="plotly_white",

)


st.plotly_chart(

    fig,

    use_container_width=True,

)


st.divider()


st.subheader(
    "13. What-if Analysis"
)


what_if_demand = st.number_input(

    "Scenario Annual Demand",

    min_value=1.0,

    value=float(

        round(
            predicted_annual_demand,
            0,
        )

    ),

    step=100.0,

)


what_if_ordering_cost = st.number_input(

    "Scenario Ordering Cost",

    min_value=0.01,

    value=float(ordering_cost),

    step=50.0,

)


what_if_holding_cost = st.number_input(

    "Scenario Holding Cost",

    min_value=0.01,

    value=float(final_holding_cost),

    step=10.0,

)


scenario_eoq = calculate_eoq(

    what_if_demand,

    what_if_ordering_cost,

    what_if_holding_cost,

)


scenario_cost = calculate_total_cost(

    what_if_demand,

    scenario_eoq,

    what_if_ordering_cost,

    what_if_holding_cost,

)


scenario_col1, scenario_col2 = st.columns(2)


with scenario_col1:

    st.metric(

        "Scenario EOQ",

        f"{scenario_eoq:,.0f}",

    )


with scenario_col2:

    st.metric(

        "Scenario Total Cost",

        f"₹{scenario_cost:,.0f}",

    )


st.divider()


st.subheader(
    "14. Eligible Warehouses for This Product"
)


st.caption(

    f"All warehouse inventory records currently linked to '{selected_product}'. "
    "The selection above (section 2) is restricted to this list."

)


overview_columns = [

    "ProductName",

    "WarehouseName",

    "item_id",

    "category",

    "stock_level",

    "reorder_point",

    "daily_demand",

    "lead_time_days",

    "unit_price",

    "holding_cost_per_unit_day",

    "order_fulfillment_rate",

    "turnover_ratio",

    "layout_efficiency_score",

    "forecasted_demand_next_7d",

]


st.dataframe(

    eligible_df[
        overview_columns
    ],

    use_container_width=True,

    hide_index=True,

)


with st.expander("Show full Product-Warehouse-Inventory dataset"):

    st.dataframe(

        pwi_df[
            overview_columns
        ],

        use_container_width=True,

        hide_index=True,

    )