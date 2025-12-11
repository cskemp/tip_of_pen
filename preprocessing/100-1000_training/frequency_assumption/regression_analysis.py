import pandas as pd
import statsmodels.api as sm
import sys

# ==========================================
# 0. SETUP
# ==========================================
# Ensure we can see the full output
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

csv_path = "preprocessing/100-1000_training/frequency_assumption/df_regression.csv"

try:
    # 1. LOAD DATA
    print(f"--- Loading Data from {csv_path} ---")
    df = pd.read_csv(csv_path, encoding='gbk')
    
    # Clean missing values
    df_clean = df.dropna()
    print(f"Data Loaded. Rows: {len(df_clean)}")

    # 2. DEFINE VARIABLES
    # Dependent Variable: Entropy
    y = df_clean['Entropy']
    
    # Independent Variables: Global Freq + Strokes
    # (We exclude 'LogFreq' (Practice) to see the global effect, as you requested)
    X = df_clean[['LogFreq','logCHR_corpus', 'nstrokes']]
    
    # Add Constant (Intercept) - Required for Statsmodels
    X = sm.add_constant(X)

    # 3. RUN REGRESSION
    print("\n--- Running OLS Regression ---")
    model = sm.OLS(y, X).fit()

    # 4. PRINT RESULTS
    print(model.summary())

    # 5. CORRELATION MATRIX
    # We include 'LogFreq' here just to see how it relates, even if not in the regression
    print("\n--- Correlation Matrix ---")
    cols_to_check = ['Entropy', 'LogFreq', 'logCHR_corpus', 'nstrokes']

        
    print(df_clean[cols_to_check].corr())

except FileNotFoundError:
    print(f"❌ Error: Could not find file at {csv_path}")
    print("   Please check that the file is in the correct folder.")
except Exception as e:
    print(f"❌ An error occurred: {e}")