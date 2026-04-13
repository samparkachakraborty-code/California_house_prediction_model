import pandas as pd , numpy as np , matplotlib.pyplot as plt , seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler 
from sklearn.model_selection import train_test_split 
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error , r2_score 

#load the dataet : 

california_data = fetch_california_housing()
df = pd.DataFrame(california_data.data, columns=california_data.feature_names)

# checking the basic info of the datsets : 

print(df.isnull().sum())
"""
output : 

MedInc        0
HouseAge      0
AveRooms      0
AveBedrms     0
Population    0
AveOccup      0
Latitude      0
Longitude     0

"""

print(df.info())

"""
<class 'pandas.DataFrame'>
RangeIndex: 20640 entries, 0 to 20639
Data columns (total 8 columns):
 #   Column      Non-Null Count  Dtype  
---  ------      --------------  -----  
 0   MedInc      20640 non-null  float64
 1   HouseAge    20640 non-null  float64
 2   AveRooms    20640 non-null  float64
 3   AveBedrms   20640 non-null  float64
 4   Population  20640 non-null  float64
 5   AveOccup    20640 non-null  float64
 6   Latitude    20640 non-null  float64
 7   Longitude   20640 non-null  float64
dtypes: float64(8)
memory usage: 1.3 MB
None

so that we are clere now , it's time to work with the target data now .
"""

df["medhouseval"] = california_data.target

print(f"Dataset loaded with {df.shape[0]} rows and {df.shape[1]} columns.")    #overall size of the dataset

# visualization of data : 

plt.figure(figsize = (10,6))
sns.scatterplot(data = df , x = 'Longitude' , y = 'Latitude' , hue = 'medhouseval' , palette = 'viridis' , alpha = 0.5)

plt.title('Californa house prices')
plt.show()

#preprocessing 

X = df.drop('medhouseval' , axis = 1)
y = df['medhouseval']

#train-test-split : 

X_train , X_test , y_train , y_test = train_test_split(X , y , random_state=42 , test_size=0.2)

#scale the data :

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#model initialize : 

model =  GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)

#fit the model using the data :

model.fit(X_train_scaled , y_train)

# predictions : 

predictions = model.predict(X_test_scaled)

#measure the errors : 

#1. mean absolute error  : 

mae = mean_absolute_error(y_test , predictions)

#2. r2 error : 

r2score = r2_score(y_test , predictions)


#showing the % : 

print('------- MODEL SCORE --------')

print(f"mean absolute error is  : {mae * 10000}")

print(f"R2 score is : {r2score * 100}")
