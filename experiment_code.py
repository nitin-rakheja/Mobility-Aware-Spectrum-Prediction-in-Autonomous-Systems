import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from scipy import stats
import matplotlib.pyplot as plt

np.random.seed(42)
tf.random.set_seed(42)

# ===============================
# CONFIG
# ===============================
NUM_SAMPLES = 15000
SEQ_LENGTH = 10
NUM_RUNS = 10
EPOCHS = 8
BATCH_SIZE = 64

NOISE_LEVELS = [0.5, 1.0, 2.0, 3.0]

# ===============================
# DATA GENERATION
# ===============================
def generate_data(num_samples, noise_std):
    velocity = np.random.randn(num_samples) * 0.5
    velocity += np.random.normal(0, noise_std * 0.1, num_samples)

    position = np.cumsum(velocity)

    distance = np.abs(position) + 1e-3
    rssi = -20 * np.log10(distance)
    rssi += np.random.normal(0, noise_std, num_samples)

    return rssi, position, velocity

# ===============================
# KALMAN FILTER
# ===============================
def kalman_filter(position):
    x, v = 0, 0
    P = np.eye(2)

    A = np.array([[1, 1],
                  [0, 1]])
    Q = np.eye(2) * 0.01
    H = np.array([[1, 0]])
    R = np.array([[0.5]])

    est_pos = []

    for z in position:
        state = np.array([[x], [v]])

        state = A @ state
        P = A @ P @ A.T + Q

        y = z - (H @ state)
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)

        state = state + K @ y
        P = (np.eye(2) - K @ H) @ P

        x, v = state.flatten()
        est_pos.append(x)

    return np.array(est_pos)

# ===============================
# MOTION → RSSI
# ===============================
def motion_to_rssi(position):
    distance = np.abs(position) + 1e-3
    return -20 * np.log10(distance)

# ===============================
# SEQUENCE CREATION
# ===============================
def create_sequences(rssi, position, seq_len):
    X_rnn, y = [], []

    for i in range(len(rssi) - seq_len):
        X_rnn.append(rssi[i:i+seq_len].reshape(-1,1))
        y.append(rssi[i+seq_len])

    return np.array(X_rnn), np.array(y)

# ===============================
# MODEL
# ===============================
def build_rnn(input_shape):
    model = Sequential([
        LSTM(32, input_shape=input_shape),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=Adam(0.001), loss='mse')
    return model

# ===============================
# CONFIDENCE FUSION
# ===============================
def fuse_predictions(rnn_pred, motion_pred, residuals):
    local_var = (residuals - np.mean(residuals))**2
    confidence = 1 / (local_var + 1)
    confidence = confidence / (np.max(confidence) + 1e-6)

    return confidence * rnn_pred + (1 - confidence) * motion_pred

# ===============================
# STORAGE
# ===============================
results = []
all_rnn = []
all_fusion = []

# ===============================
# EXPERIMENT
# ===============================
for noise in NOISE_LEVELS:

    rnn_runs = []
    fusion_runs = []

    for run in range(NUM_RUNS):

        rssi, position, _ = generate_data(NUM_SAMPLES, noise)

        pos_est = kalman_filter(position)
        rssi_motion = motion_to_rssi(pos_est)
        rssi_motion += np.random.normal(0, noise * 0.5, len(rssi_motion))

        X, y = create_sequences(rssi, pos_est, SEQ_LENGTH)

        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X, y, np.arange(len(y)), test_size=0.2, random_state=run
        )

        mean = X_train.mean()
        std = X_train.std() + 1e-6

        X_train = (X_train - mean) / std
        X_test = (X_test - mean) / std

        model = build_rnn((SEQ_LENGTH, 1))
        model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)

        rnn_pred = model.predict(X_test, verbose=0).flatten()
        motion_pred = rssi_motion[idx_test + SEQ_LENGTH]
        residuals = y_test - rnn_pred

        fusion_pred = fuse_predictions(rnn_pred, motion_pred, residuals)

        rnn_mse = np.mean((y_test - rnn_pred)**2)
        fusion_mse = np.mean((y_test - fusion_pred)**2)

        rnn_runs.append(rnn_mse)
        fusion_runs.append(fusion_mse)

        if noise == NOISE_LEVELS[-1]:
            all_rnn.extend((y_test - rnn_pred)**2)
            all_fusion.extend((y_test - fusion_pred)**2)

    t_stat, p_val = stats.ttest_rel(rnn_runs, fusion_runs)
    cohens_d = np.mean(np.array(rnn_runs) - np.array(fusion_runs)) / (np.std(np.array(rnn_runs) - np.array(fusion_runs)) + 1e-6)

    results.append({
        "noise": noise,
        "rnn_mean": np.mean(rnn_runs),
        "fusion_mean": np.mean(fusion_runs),
        "rnn_std": np.std(rnn_runs),
        "fusion_std": np.std(fusion_runs),
        "t": t_stat,
        "p": p_val,
        "d": cohens_d
    })

# ===============================
# PRINT RESULTS
# ===============================
print("\n===== RESULTS =====")
for r in results:
    print(f"Noise {r['noise']} → RNN: {r['rnn_mean']:.4f}, Fusion: {r['fusion_mean']:.4f}")

print("\n===== STATISTICS =====")
for r in results:
    print(f"Noise {r['noise']} → t={r['t']:.3f}, p={r['p']:.6f}, d={r['d']:.3f}")

# ===============================
# ===============================
# FINAL VISUALIZATION (ONLY 4 PLOTS)
# ===============================

noise = [r["noise"] for r in results]
rnn_mean = np.array([r["rnn_mean"] for r in results])
fusion_mean = np.array([r["fusion_mean"] for r in results])
rnn_std = np.array([r["rnn_std"] for r in results])
fusion_std = np.array([r["fusion_std"] for r in results])

# ===============================
# 1. Prediction Error vs Noise
# ===============================
plt.figure()
plt.errorbar(noise, rnn_mean, yerr=rnn_std, marker='o', capsize=5, label="RNN")
plt.errorbar(noise, fusion_mean, yerr=fusion_std, marker='o', capsize=5, label="Fusion")

plt.xlabel("Noise Level")
plt.ylabel("MSE")
plt.title("Prediction Error vs Noise")
plt.legend()
plt.grid(True)
plt.show()

# ===============================
# 2. Fusion Gain vs Noise
# ===============================
fusion_gain = ((rnn_mean - fusion_mean) / rnn_mean) * 100

plt.figure()
plt.plot(noise, fusion_gain, marker='o')

plt.xlabel("Noise Level")
plt.ylabel("Fusion Gain (%)")
plt.title("Fusion Gain as a Function of Noise")
plt.grid(True)
plt.show()

# ===============================
# 3. Log Model Comparison (Final Noise)
# ===============================
eps = 1e-8
log_rnn = np.log10(np.array(all_rnn) + eps)
log_fusion = np.log10(np.array(all_fusion) + eps)

plt.figure()
plt.boxplot([log_rnn, log_fusion], labels=["RNN", "Fusion"])

plt.ylabel("Log MSE")
plt.title("Log Model Comparison (Final Noise)")
plt.grid(True)
plt.show()

# ===============================
# 4. Aggregate Performance Comparison
# ===============================
plt.figure()

labels = ["RNN", "Fusion"]
means = [np.mean(rnn_mean), np.mean(fusion_mean)]
stds = [np.std(rnn_mean), np.std(fusion_mean)]

plt.bar(labels, means)
plt.errorbar(labels, means, yerr=stds, fmt='none', capsize=5)

plt.ylabel("Average MSE Across Conditions")
plt.title("Aggregate Performance Comparison")
plt.grid(True)
plt.show()

# ===============================
# EFFECT SIZE (kept for reporting)
# ===============================
effect_size = (np.mean(all_rnn) - np.mean(all_fusion)) / (
    np.std(np.array(all_rnn) - np.array(all_fusion[:len(all_rnn)])) + 1e-6
)

print("\n===== FINAL EFFECT SIZE =====")
print(f"Cohen's d: {effect_size:.4f}")
