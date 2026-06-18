import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.model_selection import cross_val_score

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import root_mean_squared_error


# ==========================================================
# Load Dataset
# ==========================================================

housing = pd.read_csv("california_curr_housing.csv")


# ==========================================================
# Create Stratified Train-Test Split
# ==========================================================

housing["income_cat"] = pd.cut(
    housing["median_income"],
    bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
    labels=[1, 2, 3, 4, 5]
)

split = StratifiedShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

for train_index, test_index in split.split(
    housing,
    housing["income_cat"]
):
    strat_train_set = housing.iloc[train_index].drop(
        "income_cat",
        axis=1
    )

    strat_test_set = housing.iloc[test_index].drop(
        "income_cat",
        axis=1
    )


# ==========================================================
# Work only on Training Set
# ==========================================================

housing = strat_train_set.copy()

housing_labels = housing["median_house_value"]
housing = housing.drop("median_house_value", axis=1)


# ==========================================================
# Separate Numerical and Categorical Attributes
# ==========================================================

num_attributes = housing.drop(
    "ocean_proximity",
    axis=1
).columns.tolist()

cat_attributes = ["ocean_proximity"]


# ==========================================================
# Numerical Pipeline
# ==========================================================

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# ==========================================================
# Categorical Pipeline
# ==========================================================

cat_pipeline = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])


# ==========================================================
# Full Pipeline
# ==========================================================

full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attributes),
    ("cat", cat_pipeline, cat_attributes)
])


# ==========================================================
# Prepare Data
# ==========================================================

final_housing = full_pipeline.fit_transform(housing)


# ==========================================================
# Linear Regression
# ==========================================================

lin_reg = LinearRegression()

# Old Training RMSE
# lin_reg.fit(final_housing, housing_labels)
# lin_pred = lin_reg.predict(final_housing)
# lin_rmse = root_mean_squared_error(
#     housing_labels,
#     lin_pred
# )
# print(f"Linear Regression RMSE: {lin_rmse}")

lin_rmses = -cross_val_score(
    lin_reg,
    final_housing,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)

print("Linear Regression")
print(pd.Series(lin_rmses).describe())
print()


# ==========================================================
# Decision Tree
# ==========================================================

dec_reg = DecisionTreeRegressor(
    random_state=42
)

# Old Training RMSE
# dec_reg.fit(final_housing, housing_labels)
# dec_pred = dec_reg.predict(final_housing)
# dec_rmse = root_mean_squared_error(
#     housing_labels,
#     dec_pred
# )
# print(f"Decision Tree RMSE: {dec_rmse}")

dec_rmses = -cross_val_score(
    dec_reg,
    final_housing,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)

print("Decision Tree")
print(pd.Series(dec_rmses).describe())
print()


# ==========================================================
# Random Forest
# ==========================================================

random_forest_reg = RandomForestRegressor(
    random_state=42
)

# Old Training RMSE
# random_forest_reg.fit(final_housing, housing_labels)
# random_forest_pred = random_forest_reg.predict(final_housing)
# random_forest_rmse = root_mean_squared_error(
#     housing_labels,
#     random_forest_pred
# )
# print(f"Random Forest RMSE: {random_forest_rmse}")

random_forest_rmses = -cross_val_score(
    random_forest_reg,
    final_housing,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)

print("Random Forest")
print(pd.Series(random_forest_rmses).describe())
print()