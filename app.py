import os
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load the trained Linear Regression model
MODEL_PATH = os.path.join('models', 'model.pkl')
model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({
            'error': 'Model file not found. Please run train.py first.'
        }), 500

    try:
        data = request.get_json()
        hours = float(data.get('hours', 0))

        if hours < 0:
            return jsonify({'error': 'Study hours cannot be negative.'}), 400

        # Reshape input for scikit-learn (2D array)
        features = np.array([[hours]])
        prediction = model.predict(features)[0]

        # Clamp predicted marks between 0 and 100 for realistic academic scoring
        clamped_marks = max(0.0, min(100.0, float(prediction)))

        return jsonify({
            'hours': hours,
            'raw_prediction': round(float(prediction), 2),
            'predicted_marks': round(clamped_marks, 2)
        })

    except (ValueError, TypeError):
        return jsonify({'error': 'Invalid input. Please enter a valid number.'}), 400


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)