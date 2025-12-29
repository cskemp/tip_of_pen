Regression Analysis Results:I conducted a multiple linear regression to predict the model's retrieval uncertainty (Entropy). The model included Local Training Frequency (LogFreq), Global Corpus Frequency (logCHR), and Visual Complexity (Strokes) as predictors ($R^2 = .361$).
- Frequency Effect (Confirmed): 
    - We found a significant negative relationship for both Local Training Frequency ($\beta = -0.89, p < .001$) and Global Corpus Frequency ($\beta = -0.20, p = .001$). This confirms that the model's confidence is driven primarily by specific training experience, while also capturing the broader distributional statistics of the language.
- Complexity Effect (Null): 
    - There was no significant relationship between Number of Strokes and Entropy ($p = .59$). This validates that the current architecture models lexical retrieval difficulty purely based on connection strength, independent of orthographic visual complexity.

--- Running OLS Regression ---
                            OLS Regression Results
==============================================================================      
Dep. Variable:                Entropy   R-squared:                       0.361      
Model:                            OLS   Adj. R-squared:                  0.360      
Method:                 Least Squares   F-statistic:                     227.1      
Date:                Thu, 11 Dec 2025   Prob (F-statistic):          9.23e-117      
Time:                        15:19:35   Log-Likelihood:                -2390.1      
No. Observations:                1208   AIC:                             4788.      
Df Residuals:                    1204   BIC:                             4809.      
Df Model:                           3
Covariance Type:            nonrobust
=================================================================================   
                    coef    std err          t      P>|t|      [0.025      0.975]   
---------------------------------------------------------------------------------   
const             4.0533      0.220     18.386      0.000       3.621       4.486   
LogFreq          -0.8897      0.039    -22.565      0.000      -0.967      -0.812   
logCHR_corpus    -0.2004      0.060     -3.331      0.001      -0.318      -0.082   
nstrokes         -0.0091      0.017     -0.537      0.591      -0.042       0.024   
==============================================================================      
Omnibus:                      374.485   Durbin-Watson:                   1.937      
Prob(Omnibus):                  0.000   Jarque-Bera (JB):               59.820      
Skew:                           0.116   Prob(JB):                     1.02e-13      
Kurtosis:                       1.935   Cond. No.                         30.5      
==============================================================================      

Notes:
[1] Standard Errors assume that the covariance matrix of the errors is correctly specified.

--- Correlation Matrix ---
                Entropy   LogFreq  logCHR_corpus  nstrokes
Entropy        1.000000 -0.596050      -0.300848 -0.047629
LogFreq       -0.596050  1.000000       0.384968  0.053343
logCHR_corpus -0.300848  0.384968       1.000000  0.062199
nstrokes      -0.047629  0.053343       0.062199  1.000000