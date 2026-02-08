# boston_lasso_ridge.py, B. Harmon 5/2/2022
# Demo linear, lasso, and ridge on subset (150/506) of boston housing data
# Note that RM dominates in all 3 cases

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

df = pd.read_csv('boston_housing.csv')
print(len(df))            # 506

df = df.head(150)         # just the first 150
print(df.head())
print(df.info())          # no missing data
print(df.describe())      # 21.0 is mean of PRICE (MEDV)

X, y = df.iloc[:,:-1], df.iloc[:,-1]

X_train, X_test, y_train, y_test = train_test_split(X, y, 
  test_size = 0.2, random_state = 51)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

# Linear regressor
print('\n')
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)
preds = lin_reg.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))
print(f'Linear regression RMSE = {rmse:.2f}')      # 2.46
print(lin_reg.coef_)

# LASSO (L1) regularization
print('\n')
lasso_reg = Lasso(0.2)
lasso_reg.fit(X_train, y_train)
preds = lasso_reg.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))
print(f'LASSO regression RMSE = {rmse:.2f}')       # 2.39
print(lasso_reg.coef_)                             # drives some features to 0

# Ridge (L2) regularization
print('\n')
ridge_reg = Ridge(3.5)
ridge_reg.fit(X_train, y_train)
preds = ridge_reg.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))
print(f'Ridge regression RMSE = {rmse:.2f}')       # 2.39
print(ridge_reg.coef_)                             # reduces many features

