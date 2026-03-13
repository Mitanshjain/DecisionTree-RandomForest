import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("insurance - insurance.csv")
# print(df.head(2))
lb = LabelEncoder()
df['sex'] = lb.fit_transform(df['sex'])
df['smoker'] = lb.fit_transform(df['smoker'])
df['region'] = lb.fit_transform(df['region'])

print(df.head(2))
x = df.drop(columns=['charges'])
y = df['charges']
from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor()

rf.fit(x_train,y_train)

y_pred = rf.predict(x_test)

from sklearn.metrics import r2_score
print(r2_score(y_test,y_pred))


x = df.drop(columns=['charges'])
y = df['charges']

# Random Forest Hyperparameter Tuning in Python
# Random Forest Tuning means :- It works by building multiple decision trees and combining their outputs to improve accuracy and control overfitting.
model = RandomForestRegressor(
    n_estimators=100, 
    max_features="sqrt", 
    max_depth=6, 
    max_leaf_nodes=6
)

model.fit(x_train, y_train)

y_pred = model.predict(x_test)
print(r2_score(y_test,y_pred))