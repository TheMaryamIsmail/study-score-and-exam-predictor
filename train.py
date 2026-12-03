import numpy as np
from sklearn.linear_model import LinearRegression 
import joblib 
import os 

X = np.array([
    [1], [2], [3], [4], [5], [6], [7], [8]
    ])
Y = np.array([20, 30, 40, 50, 60, 70, 80, 90])

model = LinearRegression()
model.fit(X, Y)

os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/model.pkl')

print ("Model trained and saved successfully.")

prediction = model.predict([[5]])

print ("Prediction marks for 5 study hours: ", prediction[0])