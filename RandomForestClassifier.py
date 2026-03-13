import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv('Social_Network_Ads - Social_Network_Ads.csv')

# Encode Gender FIRST
lb = LabelEncoder()
df['Gender'] = lb.fit_transform(df['Gender'])

print(df.head(2))

# Now create X and Y
x = df.drop(columns=['Purchased'])
y = df['Purchased']

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier()

rf.fit(x_train,y_train)

y_pred = rf.predict(x_test)

from sklearn.metrics import accuracy_score
print(accuracy_score(y_test,y_pred))