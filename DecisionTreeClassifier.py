# Decision Tree Classifier
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

df = pd.read_csv('Social_Network_Ads - Social_Network_Ads.csv')
print(df.head(2))

# Encode Gender
lb = LabelEncoder()
df['Gender'] = lb.fit_transform(df['Gender'])

# Features and Target
x = df.drop(columns=['Purchased'])
y = df['Purchased']

# Train test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Decision Tree Model
from sklearn.tree import DecisionTreeClassifier
dt = DecisionTreeClassifier()

# Train model
dt.fit(x_train, y_train)

# Prediction
y_pred = dt.predict(x_test)

# Accuracy
from sklearn.metrics import accuracy_score
print("Accuracy:", accuracy_score(y_test, y_pred))