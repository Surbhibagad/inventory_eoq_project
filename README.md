Explainable AI-Based Predictive Inventory Management and Stock Optimization

 Project Overview

The  Explainable AI-Based Predictive Inventory Management and Stock Optimization System is a machine-learning-based project designed to improve inventory planning and stock management.

The system uses a Random Forest Regression model to predict future product demand using historical inventory-related data. It integrates Explainable AI (XAI) techniques using **SHAP (SHapley Additive exPlanations)** to explain the factors influencing the model's predictions.

Based on predicted demand, the system supports inventory optimization by calculating Economic Order Quantity (EOQ), Reorder Point (ROP), checking current stock levels and warehouse capacity, and analyzing inventory costs and potential savings.

The main objective is to help businesses make informed, data-driven inventory decisions, reduce unnecessary stock accumulation, and improve inventory planning.

 Project Objectives

- Predict future inventory demand using machine learning.
- Improve inventory planning through demand forecasting.
- Explain machine-learning predictions using SHAP.
- Calculate optimal order quantity using EOQ.
- Determine reorder levels using ROP.
- Monitor current stock and warehouse capacity.
- Estimate inventory costs, profit, and potential savings.
- Provide an integrated view of inventory performance and optimization.

 Key Features

 1. Demand Forecasting
- Uses Random Forest Regression.
- Predicts future product demand from historical data.
- Evaluates model performance using MAE, RMSE, and R².

 2. Explainable AI Using SHAP
- Identifies important features influencing demand predictions.
- Explains positive and negative feature contributions.
- Improves transparency and interpretability of machine-learning predictions.

 3. Inventory Optimization
- Calculates Economic Order Quantity (EOQ).
- Determines the Reorder Point (ROP).
- Supports data-driven replenishment decisions.

4. Warehouse Capacity Analysis
- Checks available warehouse storage capacity.
- Compares inventory requirements with storage limits.
- Helps avoid capacity-related inventory issues.

5. Cost and Profit Analysis
- Estimates inventory-related costs.
- Displays estimated profit.
- Compares observed ordering quantities with EOQ-based quantities.
- Estimates potential inventory cost savings.

 6. Interactive Dashboard
- Presents inventory information and prediction results.
- Displays model evaluation metrics.
- Visualizes SHAP explanations.
- Provides inventory optimization and financial analysis in one interface.

## ⚙️ System Workflow

1. Collect historical inventory and order-related data.
2. Preprocess the dataset and prepare model features.
3. Train and use the Random Forest Regression model.
4. Predict future product demand.
5. Apply SHAP to explain model predictions.
6. Calculate EOQ and Reorder Point.
7. Analyze current stock and warehouse capacity.
8. Estimate inventory costs, profit, and potential savings.
9. Display results through the dashboard.

 Model Performance

The following are the displayed results from the project:

| Evaluation Metric | Result |
|---|---:|
| Model | Random Forest Regression |
| MAE | 32.71 |
| RMSE | 45.73 |
| R² Score | 0.843 |

 Sample Inventory Optimization Results

| Parameter | Displayed Result |
|---|---:|
| Predicted Demand (Next 7 Days) | 351.42 units |
| AI-Based EOQ | 289 units |
| AI-Based Reorder Point | 251 units |
| Lead Time | 3 days |
| Current Stock | 348 units |
| Warehouse Capacity | 1,000 units |
| Estimated Inventory Cost | ₹63,348 |
| Estimated Profit | ₹249,222 |
| Potential Historical Annual Savings | ₹119,476 |


 Technologies Used

- Python – Core programming language
- Machine Learning – Random Forest Regression
- Explainable AI – SHAP
- Data Processing – Pandas and NumPy
- Model Evaluation – MAE, RMSE, and R²
- Data Visualization – Dashboard visualizations

 Novel Contribution

The main contribution of this project is the integration of machine-learning-based demand forecasting with explainable AI and inventory optimization.

Instead of limiting the system to demand prediction, it connects predictions with EOQ and reorder-point calculations, warehouse capacity checks, and financial analysis.

This provides a unified decision-support approach that combines:

- Predictive analytics
- Model explainability
- Inventory optimization
- Operational constraint analysis
- Economic evaluation

  Future Enhancements

- Integrate real-time inventory data.
- Implement automated stock alerts.
- Explore advanced demand forecasting models.
- Add multi-product and multi-warehouse optimization.
- Integrate supplier lead-time prediction.
- Develop automated purchase-order recommendations.
- Deploy the system as a cloud-based inventory management application.

 Project Purpose

This project demonstrates how Machine Learning and Explainable AI can be applied to practical inventory management problems. It aims to make inventory decisions more predictive, transparent, and data-driven.



Project Title: Explainable AI-Based Predictive Inventory Management and Stock Optimization

Core Concept: Predict → Explain → Optimize → Analyze → Decide
