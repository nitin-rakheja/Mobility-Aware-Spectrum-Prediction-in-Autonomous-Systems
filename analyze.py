import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')
import random
import os
os.environ['PYTHONHASHSEED'] = '42'
random.seed(42)
np.random.seed(42)
import tensorflow as tf
tf.random.set_seed(42)

try:
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.callbacks import EarlyStopping
    USE_LSTM = True
    print("TensorFlow found — using real LSTM")
except ImportError:
    from sklearn.linear_model import LinearRegression
    USE_LSTM = False
    print("TensorFlow not found — using linear regression proxy")

# ── CONFIG ──────────────────────────────────────────────
SESSION_FILES = [
    
    # Add more sessions below as you collect them:
    #'/Users/nitinrakheja/Desktop/mobility_aware_fusion/phy_exp/vera_ave_6_20260516_092854.csv',
    '/Users/nitinrakheja/Desktop/mobility_aware_fusion/phy_exp/vera_ave_2_20260513_071257.csv',
    '/Users/nitinrakheja/Desktop/mobility_aware_fusion/phy_exp/vera_ave_3_20260514_174314.csv',
    '/Users/nitinrakheja/Desktop/mobility_aware_fusion/phy_exp/vera_ave_4_20260515_071524.csv',
    '/Users/nitinrakheja/Desktop/mobility_aware_fusion/phy_exp/vera_ave_5_20260515_175157.csv',
     '/Users/nitinrakheja/Desktop/mobility_aware_fusion/phy_exp/vera_ave_1_20260512_070659.csv',
   '/Users/nitinrakheja/Desktop/mobility_aware_fusion/phy_exp/vera_ave_6_20260516_092854.csv',
]

TOWER_LAT = 37.4813016
TOWER_LON = -122.2277988
L         = 10
W         = 20
DELTA     = 1e-3
EPOCHS    = 50
BATCH     = 16
HIDDEN    = 16
OUT_DIR   = '/Users/nitinrakheja/Desktop/mobility_aware_fusion/phy_exp/'
# ────────────────────────────────────────────────────────

def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi       = np.radians(lat2 - lat1)
    dlambda    = np.radians(lon2 - lon1)
    a = (np.sin(dphi/2)**2 +
         np.cos(phi1) * np.cos(phi2) * np.sin(dlambda/2)**2)
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def run_pipeline(csv_path, session_num):
    print("\n" + "="*55)
    print(f"SESSION {session_num}: {csv_path.split('/')[-1]}")
    print("="*55)

    # ── LOAD ─────────────────────────────────────────────
    df = pd.read_csv(csv_path, sep=';')
    print(f"Raw rows:        {len(df)}")

    # ── CLEAN ────────────────────────────────────────────
    df = df[df['rssi'] < 0].copy()
    main_node = df['node_id'].mode()[0]
    df = df[df['node_id'] == main_node].copy()
    df = df.reset_index(drop=True)
    print(f"Clean rows:      {len(df)}")
    print(f"Tower node_id:   {main_node}")

    if len(df) < L * 5:
        print(f"ERROR: Too few rows ({len(df)}) — skipping session")
        return None

    # ── DISTANCE ─────────────────────────────────────────
    df['distance'] = df.apply(
        lambda r: haversine(r['lat'], r['long'], TOWER_LAT, TOWER_LON),
        axis=1
    )
    x_t = df['distance'].values
    r_t = df['rssi'].values

    print(f"Duration:        {len(r_t)} sec ({len(r_t)/60:.1f} min)")
    print(f"RSSI range:      {r_t.min():.0f} to {r_t.max():.0f} dBm")
    print(f"Distance range:  {x_t.min():.0f} to {x_t.max():.0f} m")

    # ── PATH LOSS FIT ─────────────────────────────────────
    log_d  = np.log10(x_t + DELTA)
    corr   = np.corrcoef(log_d, r_t)[0, 1]
    coeffs = np.polyfit(log_d, r_t, 1)
    n_fit  = -coeffs[0] / 10
    print(f"Path loss n:     {n_fit:.2f}  (sim=2.0)")
    print(f"Log-dist corr:   {corr:.3f}")

    # ── CALIBRATE MOTION ESTIMATE ─────────────────────────
    # PL0 computed from training portion ONLY — no data leakage
    train_end = int(0.8 * len(r_t))
    x_cal     = x_t[:train_end]
    r_cal     = r_t[:train_end]
    PL0       = np.median(r_cal - (-20 * np.log10(x_cal + DELTA)))
    r_motion  = -20 * np.log10(x_t + DELTA) + PL0
    print(f"PL0 calibrated:  {PL0:.2f} dBm")
    print(f"Motion range:    {r_motion.min():.1f} to {r_motion.max():.1f} dBm")
    print(f"True RSSI range: {r_t.min():.0f} to {r_t.max():.0f} dBm")

    # ── BUILD WINDOWS ─────────────────────────────────────
    X_sig, X_mot, y = [], [], []
    for i in range(L, len(r_t)):
        X_sig.append(r_t[i-L:i])
        X_mot.append(r_motion[i-L:i])
        y.append(r_t[i])

    X_sig = np.array(X_sig)
    X_mot = np.array(X_mot)
    y     = np.array(y)
    print(f"Windows:         {len(y)}")

    # ── SPLIT ─────────────────────────────────────────────
    split        = int(0.8 * len(y))
    Xs_tr, Xs_te = X_sig[:split], X_sig[split:]
    Xm_tr, Xm_te = X_mot[:split], X_mot[split:]
    y_tr,  y_te  = y[:split],     y[split:]

    # Normalize on training stats only
    mu, sd   = Xs_tr.mean(), Xs_tr.std()
    if sd == 0:
        sd = 1.0
    Xs_tr_n  = (Xs_tr - mu) / sd
    Xs_te_n  = (Xs_te - mu) / sd

    print(f"Train samples:   {len(y_tr)}")
    print(f"Test samples:    {len(y_te)}")

    # ── BASELINE MODEL ────────────────────────────────────
    print(f"\nBaseline ({'LSTM' if USE_LSTM else 'Linear Regression'})...")
    
    # Reset seed before each session so results are
    # independent of session order
    tf.random.set_seed(42)
    np.random.seed(42)

    if USE_LSTM:
        model = Sequential([
            LSTM(HIDDEN, input_shape=(L, 1)),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        es = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=0
        )
        history = model.fit(
            Xs_tr_n.reshape(-1, L, 1), y_tr,
            epochs=EPOCHS,
            batch_size=BATCH,
            validation_split=0.2,
            callbacks=[es],
            verbose=0
        )
        epochs_run = len(history.history['loss'])
        print(f"Converged at epoch {epochs_run}/{EPOCHS}")
        lstm_preds = model.predict(
            Xs_te_n.reshape(-1, L, 1), verbose=0
        ).flatten()
        train_preds = model.predict(
            Xs_tr_n.reshape(-1, L, 1), verbose=0
        ).flatten()
    else:
        reg = LinearRegression()
        reg.fit(Xs_tr_n, y_tr)
        lstm_preds  = reg.predict(Xs_te_n)
        train_preds = reg.predict(Xs_tr_n)

    mse_lstm = np.mean((lstm_preds - y_te)**2)
    print(f"Baseline MSE:    {mse_lstm:.4f} dBm²")
    print(f"Baseline RMSE:   {np.sqrt(mse_lstm):.4f} dBm")

    # Sanity check — RMSE should be less than signal range
    signal_range = float(r_t.max() - r_t.min())
    if np.sqrt(mse_lstm) > signal_range:
        print(f"WARNING: RMSE ({np.sqrt(mse_lstm):.1f}) > signal range "
              f"({signal_range:.1f}) — LSTM may not have converged")
        print(f"         Consider collecting a longer session (>15 min)")

    # ── FUSION ────────────────────────────────────────────
    motion_preds = Xm_te[:, -1]
    fused        = np.zeros_like(lstm_preds)
    residuals    = []

    for t in range(len(lstm_preds)):
        residuals.append(float(y_te[t] - lstm_preds[t]))
        window = residuals[-W:] if len(residuals) >= W else residuals
        sigma2 = np.var(window)
        alpha  = 1.0 / (sigma2 + 1)
        fused[t] = alpha * lstm_preds[t] + (1 - alpha) * motion_preds[t]

    mse_fusion  = np.mean((fused - y_te)**2)
    improvement = (mse_lstm - mse_fusion) / mse_lstm * 100

    print(f"Fusion MSE:      {mse_fusion:.4f} dBm²")
    print(f"Fusion RMSE:     {np.sqrt(mse_fusion):.4f} dBm")
    print(f"Improvement:     {improvement:.1f}%")
    print(f"Direction:       {'BETTER ✓' if mse_fusion < mse_lstm else 'WORSE ✗'}")

    # ── SAVE PROCESSED OUTPUT ─────────────────────────────
    all_preds = np.concatenate([train_preds, lstm_preds])
    all_fused = np.concatenate([np.full(len(y_tr), np.nan), fused])

    out = pd.DataFrame({
        'distance_m':    x_t[L:],
        'rssi_true':     y,
        'rssi_baseline': all_preds,
        'rssi_motion':   r_motion[L:],
        'rssi_fused':    all_fused
    })
    out_path = f"{OUT_DIR}processed_session_{session_num}.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved:           processed_session_{session_num}.csv")

    return {
        'session':     session_num,
        'file':        csv_path.split('/')[-1],
        'n_samples':   len(r_t),
        'duration_min': round(len(r_t)/60, 1),
        'dist_min':    round(float(x_t.min()), 0),
        'dist_max':    round(float(x_t.max()), 0),
        'rssi_min':    int(r_t.min()),
        'rssi_max':    int(r_t.max()),
        'path_loss_n': round(n_fit, 2),
        'correlation': round(corr, 3),
        'PL0':         round(PL0, 2),
        'mse_lstm':    round(mse_lstm, 4),
        'mse_fusion':  round(mse_fusion, 4),
        'improvement': round(improvement, 1),
        'rmse_lstm':   round(float(np.sqrt(mse_lstm)), 4),
        'rmse_fusion': round(float(np.sqrt(mse_fusion)), 4),
    }


# ── MAIN ──────────────────────────────────────────────────
print("\n" + "="*55)
print("MOBILITY-AWARE FUSION — REAL WORLD VALIDATION")
print("="*55)
print(f"Sessions to process: {len(SESSION_FILES)}")
print(f"Model: {'LSTM' if USE_LSTM else 'Linear Regression'}")
print(f"Tower: {TOWER_LAT}, {TOWER_LON}")

all_results = []
for i, f in enumerate(SESSION_FILES, start=1):
    result = run_pipeline(f, i)
    if result is not None:
        all_results.append(result)

# ── AGGREGATE RESULTS ─────────────────────────────────────
if len(all_results) == 0:
    print("\nNo valid sessions processed.")

elif len(all_results) == 1:
    r = all_results[0]
    print("\n" + "="*55)
    print("SINGLE SESSION RESULT")
    print("="*55)
    print(f"Duration:        {r['duration_min']} min")
    print(f"Samples:         {r['n_samples']}")
    print(f"Distance range:  {r['dist_min']:.0f} — {r['dist_max']:.0f} m")
    print(f"RSSI range:      {r['rssi_min']} — {r['rssi_max']} dBm")
    print(f"Path loss n:     {r['path_loss_n']}")
    print(f"Correlation:     {r['correlation']}")
    print(f"PL0:             {r['PL0']} dBm")
    print(f"Baseline MSE:    {r['mse_lstm']} dBm²  (RMSE {r['rmse_lstm']} dBm)")
    print(f"Fusion MSE:      {r['mse_fusion']} dBm²  (RMSE {r['rmse_fusion']} dBm)")
    print(f"Improvement:     {r['improvement']}%")
    print()
    print("NOTE: Collect 4 more sessions to enable paired t-test")
    print("      and Cohen's d across runs (needed for paper).")

else:
    # Multi-session statistical analysis
    lstm_mses   = np.array([r['mse_lstm']   for r in all_results])
    fusion_mses = np.array([r['mse_fusion'] for r in all_results])
    improvements = np.array([r['improvement'] for r in all_results])

    t_stat, p_val = stats.ttest_rel(lstm_mses, fusion_mses)
    diff = lstm_mses - fusion_mses
    cohens_d = diff.mean() / diff.std() if diff.std() > 0 else 0

    mean_improvement = improvements.mean()

    print("\n" + "="*55)
    print("AGGREGATE RESULTS ACROSS ALL SESSIONS")
    print("="*55)
    print(f"Sessions:        {len(all_results)}")
    print()
    print(f"{'Session':<10} {'LSTM MSE':<12} {'Fusion MSE':<12} {'Improv %':<10}")
    print("-" * 44)
    for r in all_results:
        print(f"{r['session']:<10} {r['mse_lstm']:<12.4f} "
              f"{r['mse_fusion']:<12.4f} {r['improvement']:<10.1f}")
    print("-" * 44)
    print(f"{'Mean':<10} {lstm_mses.mean():<12.4f} "
          f"{fusion_mses.mean():<12.4f} {mean_improvement:<10.1f}")
    print()
    print(f"Paired t-test:   t={t_stat:.3f},  p={p_val:.4f}")
    print(f"Cohen's d:       {cohens_d:.3f}")
    print(f"Significant:     {'YES ✓' if p_val < 0.05 else 'NO ✗'}")
    print(f"Large effect:    {'YES ✓' if abs(cohens_d) > 0.8 else 'NO ✗'}")
    print()
    print("PAPER TABLE (Section 5.5):")
    print("-" * 55)
    print(f"Mean LSTM MSE:   {lstm_mses.mean():.4f} dBm²")
    print(f"Mean Fusion MSE: {fusion_mses.mean():.4f} dBm²")
    print(f"Mean Improvement:{mean_improvement:.1f}%")
    print(f"p-value:         {p_val:.4f}")
    print(f"Cohen's d:       {cohens_d:.3f}")

    # Save aggregate summary
    summary = pd.DataFrame(all_results)
    summary_path = f"{OUT_DIR}aggregate_results.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nAggregate saved: aggregate_results.csv")
