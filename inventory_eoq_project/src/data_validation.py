"""
Inventory Data Validation Module
Phase 1: Data Understanding, Cleaning, and Preprocessing
"""

import pandas as pd
import numpy as np


def validate_no_nulls(df: pd.DataFrame) -> bool:
    """Check that dataset has zero unhandled missing values."""
    null_counts = df.isnull().sum().sum()
    if null_counts == 0:
        print("  [PASS] No missing values detected.")
        return True
    else:
        print(f"  [FAIL] Detected {null_counts} missing values.")
        return False


def validate_no_duplicates(df: pd.DataFrame) -> bool:
    """Check that dataset has zero exact row duplicates."""
    dups = df.duplicated().sum()
    if dups == 0:
        print("  [PASS] No exact duplicate rows detected.")
        return True
    else:
        print(f"  [FAIL] Detected {dups} duplicate rows.")
        return False


def validate_categorical_standardization(df: pd.DataFrame) -> bool:
    """Validate that categorical values have been correctly standardized."""
    valid_regions = {'South America', 'North America', 'Australia', 'Asia'}
    valid_warehouses = {'Southlake Texas', 'San Francisco', 'New Jersey', 'Seattle Washington', 'Toronto', 'Sydney', 'Mexico City', 'Beijing', 'Bombay'}
    
    actual_regions = set(df['RegionName'].dropna().unique())
    actual_warehouses = set(df['WarehouseName'].dropna().unique())

    region_check = actual_regions.issubset(valid_regions)
    warehouse_check = actual_warehouses.issubset(valid_warehouses)

    if region_check and warehouse_check:
        print("  [PASS] Categorical fields (Regions & Warehouses) correctly standardized.")
        return True
    else:
        if not region_check:
            print(f"  [FAIL] Invalid regions found: {actual_regions - valid_regions}")
        if not warehouse_check:
            print(f"  [FAIL] Invalid warehouses found: {actual_warehouses - valid_warehouses}")
        return False


def validate_numerical_integrity(df: pd.DataFrame) -> bool:
    """Validate numerical non-negativity and mathematical consistency."""
    passed = True

    if (df['OrderItemQuantity'] <= 0).any():
        print("  [FAIL] Found non-positive OrderItemQuantity values.")
        passed = False
    else:
        print("  [PASS] OrderItemQuantity values are strictly positive.")

    if (df['TotalItemQuantity'] <= 0).any():
        print("  [FAIL] Found non-positive TotalItemQuantity values.")
        passed = False
    else:
        print("  [PASS] TotalItemQuantity values are strictly positive.")

    if (df['ProductStandardCost'] <= 0).any():
        print("  [FAIL] Found non-positive ProductStandardCost values.")
        passed = False
    else:
        print("  [PASS] ProductStandardCost values are strictly positive.")

    if (df['ProductListPrice'] < df['ProductStandardCost']).any():
        mismatches = (df['ProductListPrice'] < df['ProductStandardCost']).sum()
        print(f"  [FAIL] Found {mismatches} records where ProductListPrice < ProductStandardCost.")
        passed = False
    else:
        print("  [PASS] ProductListPrice is logically >= ProductStandardCost for all items.")

    return passed


def run_data_validation(df_path: str) -> bool:
    """
    Run full data validation suite on processed dataset.
    """
    print(f"Running data validation suite on: {df_path}")
    df = pd.read_csv(df_path)

    v1 = validate_no_nulls(df)
    v2 = validate_no_duplicates(df)
    v3 = validate_categorical_standardization(df)
    v4 = validate_numerical_integrity(df)

    all_passed = v1 and v2 and v3 and v4
    if all_passed:
        print("RESULT: ALL DATA VALIDATION CHECKS PASSED SUCCESSFULLY.")
    else:
        print("RESULT: SOME VALIDATION CHECKS FAILED.")
    
    return all_passed


if __name__ == "__main__":
    processed_file = r"C:\Users\Afrah\.gemini\antigravity\scratch\inventory_eoq_project\data\processed\inventory_cleaned.csv"
    run_data_validation(processed_file)
