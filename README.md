# ECG Anomaly Detection using RNN (LSTM Autoencoder)

## Project Overview
This project implements a **Recurrent Neural Network (RNN)**, specifically an **LSTM Autoencoder**, to detect anomalies in Electrocardiogram (ECG) signals.

The goal is to identify abnormal heartbeats (anomalies) by training a model solely on "Normal" heartbeats. The model learns to reconstruct normal ECG signals with low error. When it encounters an anomalous signal, the reconstruction error is significantly higher, allowing us to flag it as an anomaly.

## Dataset
The project typically uses the **ECG5000** dataset (a subset of the UCR Time Series Classification Archive).
- **Total Samples:** 5,000 ECG signals.
- **Time Steps:** 140 points per signal.
- **Classes:**
  - `1`: Normal
  - `2-5`: Anomalous (various heart conditions)
- **Training Strategy:** The model is trained **only** on Class 1 (Normal) data to learn the pattern of a healthy heartbeat.

## Tech Stack
- **Language:** Python
- **Deep Learning Framework:** TensorFlow (Keras)
- **Layers:** LSTM, RepeatVector, TimeDistributed
- **Data Manipulation:** Pandas, NumPy, Scikit-Learn
- **Visualization:** Matplotlib, Seaborn

## Workflow
1. **Data Loading:** Load the ECG5000 dataset (train/test splits).
2. **Preprocessing:**
   - **Normalization:** Scale data to `[0, 1]` or `[-1, 1]` using `MinMaxScaler`.
   - **Label Separation:** Isolate "Normal" data for training the Autoencoder.
3. **Model Architecture (Autoencoder):**
   - **Encoder:** Compresses the input time-series (140 steps) into a latent representation using **LSTM** layers.
   - **Decoder:** Reconstructs the original time-series from the latent representation using **LSTM** and **TimeDistributed** layers.
4. **Training:**
   - **Input:** Normal ECG signals.
   - **Target:** The same Normal ECG signals (Self-Supervised Learning).
   - **Loss Function:** Mean Absolute Error (MAE).
5. **Anomaly Detection:**
   - Calculate **Reconstruction Error (MAE)** on the Test Set.
   - Define a **Threshold** (e.g., Mean + 2*STD of training loss).
   - Signals with Error > Threshold are classified as **Anomalies**.

## Model Architecture
```python
model = keras.Sequential([
    # Encoder
    keras.layers.LSTM(32, activation='relu', input_shape=(140, 1), return_sequences=True),
    keras.layers.LSTM(16, activation='relu', return_sequences=False),
    keras.layers.RepeatVector(140),
    
    # Decoder
    keras.layers.LSTM(16, activation='relu', return_sequences=True),
    keras.layers.LSTM(32, activation='relu', return_sequences=True),
    keras.layers.TimeDistributed(keras.layers.Dense(1))
])
model.compile(optimizer='adam', loss='mae')

```

## Results

The model effectively distinguishes between normal and anomalous heartbeats based on reconstruction loss.

* **Thresholding:** A threshold is dynamically selected to maximize separation.
* **Visualization:** Plots of Normal vs. Anomalous reconstruction errors show a clear distinction.

---
## Visualizations

* **Training Loss Curve:** To verify the Autoencoder is learning.
* **Reconstruction Error Histogram:** Shows the distribution of errors for Normal vs. Anomalous data.
* **Signal Plots:** Visual comparison of Original vs. Reconstructed signals.
---
Contributions are welcome! Feel free to open an issue or submit a pull request.
