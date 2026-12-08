"""
Inventory Data Cleaning Module
Phase 1: Data Understanding, Cleaning, and Preprocessing
"""

import pandas as pd
import numpy as np
import os


def standardize_categorical_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize text formatting, trim whitespaces, and fix known categorical typos.
    """
    df = df.copy()
    
    # Strip whitespace from all string columns
    str_cols = df.select_dtypes(include=['object', 'string']).columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()

    # Category and location standardization rules
    region_mapping = {
        'North  America': 'North America',
        'North America': 'North America'
    }
    warehouse_mapping = {
        'New Jersy': 'New Jersey',
        'New Jersey': 'New Jersey'
    }

    df['RegionName'] = df['RegionName'].replace(region_mapping)
    df['WarehouseName'] = df['WarehouseName'].replace(warehouse_mapping)

    return df


def parse_and_format_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse date strings into ISO standard datetime formats.
    """
    df = df.copy()
    
    if 'OrderDate' in df.columns:
        df['OrderDate'] = pd.to_datetime(df['OrderDate'], format='%d-%b-%y', errors='coerce')
    
    if 'EmployeeHireDate' in df.columns:
        df['EmployeeHireDate'] = pd.to_datetime(df['EmployeeHireDate'], format='%d-%b-%y', errors='coerce')

    return df


def treat_corrupted_and_invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect and correct known dataset anomalies, shift errors, currency mismatches, and zero values.
    """
    df = df.copy()

    # 1. Flag original anomalies before modification
    df['is_cost_corrupted'] = False
    df['is_currency_mismatched'] = False
    df['is_zero_profit'] = df['Profit'] == 0
    df['is_zero_total_qty'] = df['TotalItemQuantity'] == 0

    # 2. Fix Batch Shift Error ($7123.66 in Storage category)
    # Intel SSDPECME040T401 is the legitimate $7123.66 item. Other items were corrupted.
    corrupted_shift_mask = (df['ProductStandardCost'] == 7123.66) & (df['ProductName'] != 'Intel SSDPECME040T401')
    df.loc[corrupted_shift_mask, 'is_cost_corrupted'] = True
    
    # Re-estimate realistic standard cost from PerUnitPrice for corrupted items (assuming ~20% gross margin)
    df.loc[corrupted_shift_mask, 'ProductStandardCost'] = (df.loc[corrupted_shift_mask, 'PerUnitPrice'] / 1.25).round(2)
    df.loc[corrupted_shift_mask, 'ProductListPrice'] = df.loc[corrupted_shift_mask, 'PerUnitPrice']
    df.loc[corrupted_shift_mask, 'Profit'] = (df.loc[corrupted_shift_mask, 'ProductListPrice'] - df.loc[corrupted_shift_mask, 'ProductStandardCost']).round(2)

    # 3. Fix INR Currency Mismatch in RAM Category (where standard cost > $5000 for standard RAM modules)
    ram_inr_mask = (df['CategoryName'] == 'RAM') & (df['ProductStandardCost'] > 5000)
    df.loc[ram_inr_mask, 'is_currency_mismatched'] = True
    
    # Normalize INR to USD using ~67.5 exchange rate, or set unit cost to PerUnitPrice / 1.20
    df.loc[ram_inr_mask, 'ProductStandardCost'] = (df.loc[ram_inr_mask, 'PerUnitPrice'] / 1.20).round(2)
    df.loc[ram_inr_mask, 'ProductListPrice'] = df.loc[ram_inr_mask, 'PerUnitPrice']
    df.loc[ram_inr_mask, 'Profit'] = (df.loc[ram_inr_mask, 'ProductListPrice'] - df.loc[ram_inr_mask, 'ProductStandardCost']).round(2)

    # 4. Enforce List Price consistency (ListPrice = StandardCost + Profit)
    df['ProductListPrice'] = (df['ProductStandardCost'] + df['Profit']).round(2)

    # 5. Fix Zero TotalItemQuantity (Row 71) by replacing with category median
    if (df['TotalItemQuantity'] == 0).any():
        cat_median_qty = df[df['CategoryName'] == 'Video Card']['TotalItemQuantity'].median()
        df.loc[df['TotalItemQuantity'] == 0, 'TotalItemQuantity'] = int(cat_median_qty)

    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create mathematical derived variables relevant for EDA and inventory preparation.
    """
    df = df.copy()
    
    # Total Transaction Revenue / Value
    df['TotalOrderValue'] = (df['OrderItemQuantity'] * df['PerUnitPrice']).round(2)
    
    # Unit Gross Margin Percentage
    df['GrossMarginPct'] = np.where(
        df['ProductListPrice'] > 0,
        ((df['Profit'] / df['ProductListPrice']) * 100).round(2),
        0.0
    )

    return df


def clean_dataset(raw_csv_path: str, processed_csv_path: str) -> pd.DataFrame:
    """
    Main data processing pipeline.
    """
    print(f"Loading raw data from: {raw_csv_path}")
    df = pd.read_csv(raw_csv_path)

    print("Step 1: Standardizing categorical features...")
    df = standardize_categorical_data(df)

    print("Step 2: Parsing date formats...")
    df = parse_and_format_dates(df)

    print("Step 3: Correcting data anomalies and shift errors...")
    df = treat_corrupted_and_invalid_values(df)

    print("Step 4: Adding derived feature fields...")
    df = add_derived_features(df)

    # Ensure target output folder exists
    os.makedirs(os.path.dirname(processed_csv_path), exist_ok=True)

    print(f"Saving processed cleaned data to: {processed_csv_path}")
    df.to_csv(processed_csv_path, index=False)
    print("Data cleaning pipeline completed successfully.")
    
    return df


if __name__ == "__main__":
    raw_file = r"C:\Users\Afrah\.gemini\antigravity\scratch\inventory_eoq_project\data\raw\inventory_raw_data.csv"
    processed_file = r"C:\Users\Afrah\.gemini\antigravity\scratch\inventory_eoq_project\data\processed\inventory_cleaned.csv"
    clean_dataset(raw_file, processed_file)
