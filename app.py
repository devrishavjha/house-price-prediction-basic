import numpy as np
import pandas as pd
import seaborn as snr
import matplotlib.pyplot as plt
 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score

df=pd.read_csv('data.csv')
print(df.head())

X=df[['area','bedrooms','bathrooms','parking']]
Y=df['price']
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=1)
model =LinearRegression()
model.fit(X_train,Y_train)
pric=model.predict(X_test)
print("Predicted prices:",pric)
print("Mean Squared Error:", mean_squared_error(Y_test,pric))
print("R² Score:", r2_score(Y_test,pric))

coeff_df = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print("\nModel Coefficients:\n", coeff_df)

plt.scatter(Y_test,pric)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Prices")
plt.grid(True)
plt.show()
