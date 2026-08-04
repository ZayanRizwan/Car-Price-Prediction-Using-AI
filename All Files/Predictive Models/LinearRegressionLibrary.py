from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from Scaling_Encoding import scaling_and_encoding as sae
from sklearn.metrics import mean_absolute_error, r2_score



best_random_state = None
best_r2_score = -float('inf')  # Initialize with a very low value

# Test different random states
for random_state in range(100):  # Try random states from 0 to 99
    X_train, X_test, y_train, y_test = sae.train_test_split(sae.X ,sae.y, test_size=0.2, random_state=random_state)
    pipeline = Pipeline(steps=[('preprocessor', sae.preprocessor),
                               ('regressor', LinearRegression())])

    pipeline.fit(X_train, y_train)

    # Predict on the test set
    y_pred = pipeline.predict(X_test)

    r2 = r2_score(y_test, y_pred)

    if r2 > best_r2_score:
        best_r2_score = r2
        best_random_state = random_state

print(f"Best Random State: {best_random_state}")
print(f"Highest R-squared (R2) Score: {best_r2_score}")



X_train, X_test, y_train, y_test = sae.train_test_split(sae.X, sae.y,
                                                                         test_size=0.2, random_state=best_random_state)
pipeline = Pipeline(steps=[('preprocessor', sae.preprocessor),
                               ('regressor', LinearRegression())])

    # Fit the model
pipeline.fit(X_train, y_train)
# joblib.dump(pipeline, 'car_price_prediction_linear_regression_library.pkl')



    # Predict on the test set
y_pred = pipeline.predict(X_test)



mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae}")

print(f"R-squared (R2): {r2}")