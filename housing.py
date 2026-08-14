from sklearn.linear_model import LinearRegression
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

import pandas as pd
import joblib

housing = fetch_california_housing()

df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())
#Features
X = housing.data
y = housing.target #Target variable
print("\nX shape:", X.shape)
print("y shape:", y.shape)

X_train,X_test,y_train,y_test = train_test_split( X,y,test_size= 0.2, random_state= 42 )

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train, y_train)
print("\nModel training done.")
#predictions
y_pred = model.predict(X_test)
#rmse
rmse = mean_squared_error(y_test, y_pred) ** 0.5
print("\nRMSE:", rmse)
#r2
r2 = r2_score(y_test, y_pred)
print("R2:", r2)

print("\n========== COMPARISON ==========")

for actual, predicted in zip(y_test[:10], y_pred[:10]):
    print(f"Actual: {actual:.2f} | Predicted: {predicted:.2f}")

print("\n========== COEFFICIENTS ==========")

for feature, coefficient in zip(housing.feature_names,model.coef_):
    print(f"{feature}: {coefficient:.4f}")

joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\nModel and scaler saved successfully!")

sample = X_test[0].reshape(1, -1)

sample_prediction = model.predict(sample)

print("\n========== EXAMPLE PREDICTION ==========")

print("Predicted house value:", sample_prediction[0])