from sklearn.metrics import mean_absolute_error, r2_score
import joblib
from Scaling_Encoding import scaling_and_encoding
import pandas as pd

pipeline_loaded = joblib.load('car_price_prediction_random_forest_library.pkl')

# Predict on the test set using the loaded model
y_pred = pipeline_loaded.predict(scaling_and_encoding.X_test)

# Evaluate the model
mae = mean_absolute_error(scaling_and_encoding.y_test, y_pred)
r2 = r2_score(scaling_and_encoding.y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae}")
print(f"R-squared (R2): {r2}")


sample_data = {
    'make': ['Toyota'],
    'model': ['Yaris'],
    'year': [2021.0],
    'engine': [1300.0],
    'transmission': ['Automatic'],
    'fuel': ['Petrol'],
    'mileage': [25000]
}

# Convert sample input into a DataFrame
sample_df = pd.DataFrame(sample_data)

# Use the trained pipeline to predict the price for the sample input
predicted_price = pipeline_loaded.predict(sample_df)

print(f"Predicted Price: {predicted_price[0]}")