import os
import numpy as np
import tensorflow as tf
from joblib import load
import matplotlib
matplotlib.use('Agg') # Use non-interactive backend for web server
import matplotlib.pyplot as plt
import io
import base64
from flask import Flask, request, render_template, jsonify

# --- Initialize the Flask App ---
app = Flask(__name__)

# --- Load All Saved Assets at Startup ---
try:
    print("Loading saved assets...")
    autoencoder = tf.keras.models.load_model('ecg_model.keras')
    scaler = load('scaler.gz')
    with open("threshold.txt", "r") as f:
        threshold = float(f.read())
    with np.load('example_data.npz') as data:
        normal_sequences = data['normal']
        abnormal_sequences = data['abnormal']
    print(f"Assets loaded. Using threshold: {threshold:.4f}")
    assets_loaded = True
except Exception as e:
    print(f"FATAL ERROR loading assets: {e}")
    assets_loaded = False

MODEL_INPUT_LENGTH = 256

def predict_ecg_anomaly(input_ecg_sequence, source_info=""):
    """Core prediction logic: returns results as a dictionary."""
    # Scale, reshape, and predict
    scaled_sequence = scaler.transform(input_ecg_sequence.reshape(1, -1))
    reshaped_sequence = scaled_sequence[:, :, np.newaxis]
    reconstruction = autoencoder.predict(reshaped_sequence, verbose=0)
    
    # Calculate loss and classify
    loss = np.mean(np.abs(reconstruction - reshaped_sequence), axis=1).flatten()[0]
    is_anomaly = loss > threshold
    classification = "Abnormal" if is_anomaly else "Normal"
    
    # Generate the result plot in memory
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(input_ecg_sequence, label='Original Signal', color='blue')
    ax.plot(scaler.inverse_transform(reconstruction.reshape(1, -1)).flatten(), label='Reconstructed Signal', color='red', linestyle='--')
    ax.set_title(f"ECG Signal Analysis\n{source_info}")
    ax.legend()
    
    # Save plot to a bytes buffer and encode it as a Base64 string
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    image_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close(fig)
    
    return {
        'classification': classification,
        'loss': f"{loss:.4f}",
        'threshold': f"{threshold:.4f}",
        'image': image_base64
    }

# --- Main route to serve the webpage ---
@app.route('/')
def index():
    return render_template('index.html')

# --- API endpoint for random examples ---
@app.route('/random_example', methods=['POST'])
def random_example():
    if not assets_loaded:
        return jsonify({'success': False, 'error': 'Server assets not loaded.'})
    try:
        beat_type = request.json.get('beat_type', 'Normal')
        if beat_type == 'Normal':
            idx = np.random.randint(0, len(normal_sequences))
            data = normal_sequences[idx]
        else:
            idx = np.random.randint(0, len(abnormal_sequences))
            data = abnormal_sequences[idx]
        
        results = predict_ecg_anomaly(data, f"Random {beat_type} Example")
        return jsonify({'success': True, 'results': results})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# --- API endpoint for file analysis ---
@app.route('/analyze_file', methods=['POST'])
def analyze_file():
    if not assets_loaded:
        return jsonify({'success': False, 'error': 'Server assets not loaded.'})
    try:
        file = request.files['file']
        if not file:
            return jsonify({'success': False, 'error': 'No file provided.'})

        uploaded_data = np.loadtxt(file, delimiter=',')
        original_length = len(uploaded_data)
        
        if original_length < MODEL_INPUT_LENGTH:
            processed_data = np.pad(uploaded_data, (0, MODEL_INPUT_LENGTH - original_length), 'constant')
            source_info = f"Input Padded (from {original_length} to {MODEL_INPUT_LENGTH} points)"
        elif original_length > MODEL_INPUT_LENGTH:
            processed_data = uploaded_data[:MODEL_INPUT_LENGTH]
            source_info = f"Input Truncated (from {original_length} to {MODEL_INPUT_LENGTH} points)"
        else:
            processed_data = uploaded_data
            source_info = f"Input has correct length of {MODEL_INPUT_LENGTH}"

        results = predict_ecg_anomaly(processed_data, source_info)
        return jsonify({'success': True, 'results': results})
    except Exception as e:
        return jsonify({'success': False, 'error': f"Could not process file: {e}"})

if __name__ == '__main__':
    app.run(debug=True)