from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import os
from condition_classifier import predict_condition  # ✅ Import the classifier

app = Flask(__name__, template_folder='templates')

model_path = os.path.join(os.path.dirname(__file__), '../Predictive Models/car_price_prediction_random_forest_library.pkl')
pipeline_loaded = joblib.load(model_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.form.to_dict(flat=True)
    image = request.files['car_image']  # ✅ Uploaded image

    # ✅ Predict condition using model
    condition = predict_condition(image)

    sample_data = {
        'make': [data['make'].capitalize()],
        'model': [data['model'].capitalize()],
        'year': [float(data['year'])],
        'engine': [float(data['engine'])],
        'transmission': [data['transmission']],
        'fuel': [data['fuel']],
        'mileage': [float(data['mileage'])]
    }

    sample_df = pd.DataFrame(sample_data)
    predicted_price = pipeline_loaded.predict(sample_df)[0]

    # ✅ Adjust price based on condition
    if condition == 'worst':
        adjusted_price = predicted_price - 200000
    elif condition == 'ok':
        adjusted_price = predicted_price - 100000
    else:
        adjusted_price = predicted_price + 100000

    return jsonify({
        'predicted_price': round(adjusted_price),
        'condition': condition
    })

if __name__ == '__main__':
    app.run(debug=True)
