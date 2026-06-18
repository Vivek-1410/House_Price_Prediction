import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Loading the dataset : 
housing = pd.read_csv("housing.csv")


# Create a stratified test set
housing['income_cat']
print(housing.head())

