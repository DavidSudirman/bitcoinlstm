# ============================================================
# EE Computer Science - Bitcoin Price Direction Prediction
# Candidate: 0097
# Model: FinBERT Sentiment-Augmented LSTM vs Price-Only Baseline
# Dataset: Reddit Crypto Sentiment and Market Trends (shisha01, 2024)
# Window: 2021 (365 days), Daily Aggregation, 7-day lookback
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, mean_squared_error, mean_absolute_error,
    confusion_matrix, classification_report
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# SECTION 1: CONFIGURATION
# ============================================================

WINDOW_SIZE   = 7       # 7-day lookback (one trading week)
TRAIN_SPLIT   = 0.8     # 80% train, 20% test
EPOCHS        = 100
BATCH_SIZE    = 16
LSTM_UNITS    = 64
DROPOUT_RATE  = 0.2
L2_REG        = 0.001
PATIENCE      = 10      # Early stopping patience
RANDOM_SEED   = 42
YEAR          = 2021

np.random.seed(RANDOM_SEED)

# ============================================================
# SECTION 2: LOAD DATA
# ============================================================

# ---- LOCAL (VS Code) ----
df = pd.read_csv('finbert_scores_added.csv')

# ---- COLAB (swap in when moving to Colab) ----
# from google.colab import files
# uploaded = files.upload()
# df = pd.read_csv('finbert_scores_added.csv')

print(f"Raw dataset: {len(df)} rows")
print(f"Columns: {list(df.columns)}")

# ============================================================
# SECTION 3: PREPROCESSING
# ============================================================

# Parse timestamps
df['created_utc'] = pd.to_datetime(df['created_utc'])

# Filter to 2021
df_2021 = df[df['created_utc'].dt.year == YEAR].copy()
print(f"\n2021 rows: {len(df_2021)}")

# Aggregate to daily
daily = df_2021.groupby(df_2021['created_utc'].dt.date).agg(
    price           = ('price_now',        'last'),
    finbert_bullish = ('finbert_bullish',   'mean'),
    finbert_bearish = ('finbert_bearish',   'mean'),
    finbert_neutral = ('finbert_neutral',   'mean'),
    sentiment_score = ('sentiment_score',   'mean'),
    label           = ('class_24h',         'last')
).reset_index()

print(f"Daily rows after aggregation: {len(daily)}")
print(f"\nLabel distribution:\n{daily['label'].value_counts()}")

# Binary label: 1 = Up, 0 = Not Up (Down or Neutral)
daily = daily[daily['label'].isin(['Up', 'Down'])].copy()
daily['label_binary'] = (daily['label'] == 'Up').astype(int)
print(f"\nBinary label distribution:\n{daily['label_binary'].value_counts()}")

# Check for missing values
print(f"\nMissing values:\n{daily.isnull().sum()}")
daily = daily.dropna()
print(f"Rows after dropping NaN: {len(daily)}")

# ============================================================
# SECTION 4: FEATURE SETS
# ============================================================

SENTIMENT_FEATURES = [
    'price',
    'finbert_bullish',
    'finbert_bearish',
    'finbert_neutral',
    'sentiment_score'
]

BASELINE_FEATURES = ['price']

labels = daily['label_binary'].values

# ============================================================
# SECTION 5: SLIDING WINDOW SEQUENCE BUILDER
# ============================================================

def make_sequences(data, labels, window=WINDOW_SIZE):
    """
    Build (X, y) pairs using a sliding window.
    X[i] = data[i : i+window]  (window rows of features)
    y[i] = labels[i+window]    (next day's direction)
    """
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i - window : i])
        y.append(labels[i])
    return np.array(X), np.array(y)

# ============================================================
# SECTION 6: SCALE, SPLIT, SEQUENCE
# ============================================================

scaler_sent = MinMaxScaler()
scaler_base = MinMaxScaler()

# Split RAW data chronologically FIRST (before scaling) to prevent leakage
split_row = int(len(daily) * TRAIN_SPLIT)
train_df = daily.iloc[:split_row]
test_df  = daily.iloc[split_row:]

# --- Sentiment model: fit scaler ONLY on training data ---
scaler_sent.fit(train_df[SENTIMENT_FEATURES])
scaled_sent_train = scaler_sent.transform(train_df[SENTIMENT_FEATURES])
scaled_sent_test  = scaler_sent.transform(test_df[SENTIMENT_FEATURES])

X_train_s, y_train_s = make_sequences(scaled_sent_train, labels[:split_row])
X_test_s,  y_test_s  = make_sequences(scaled_sent_test,  labels[split_row:])

# --- Baseline model (price only): fit scaler ONLY on training data ---
scaler_base.fit(train_df[BASELINE_FEATURES])
scaled_base_train = scaler_base.transform(train_df[BASELINE_FEATURES])
scaled_base_test  = scaler_base.transform(test_df[BASELINE_FEATURES])

X_train_b, y_train_b = make_sequences(scaled_base_train, labels[:split_row])
X_test_b,  y_test_b  = make_sequences(scaled_base_test,  labels[split_row:])

print(f"\nSentiment model  — Train: {X_train_s.shape}, Test: {X_test_s.shape}")
print(f"Baseline model   — Train: {X_train_b.shape}, Test: {X_test_b.shape}")

# ============================================================
# SECTION 7: MODEL BUILDER
# ============================================================

def build_lstm(input_shape):
    """
    Single-layer LSTM with dropout and L2 regularisation.
    Output: sigmoid (binary classification).
    Controlled variables: identical architecture for both models.
    """
    model = Sequential([
        LSTM(
            LSTM_UNITS,
            input_shape=input_shape,
            kernel_regularizer=l2(L2_REG)
        ),
        Dropout(DROPOUT_RATE),
        Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=PATIENCE,
    restore_best_weights=True,
    verbose=1
)

# ============================================================
# SECTION 8: TRAIN BOTH MODELS
# ============================================================

print("\n--- Training Sentiment-Augmented LSTM ---")
model_sent = build_lstm((X_train_s.shape[1], X_train_s.shape[2]))
model_sent.summary()

history_sent = model_sent.fit(
    X_train_s, y_train_s,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

print("\n--- Training Baseline LSTM (price only) ---")
model_base = build_lstm((X_train_b.shape[1], X_train_b.shape[2]))

history_base = model_base.fit(
    X_train_b, y_train_b,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# ============================================================
# SECTION 9: EVALUATE BOTH MODELS
# ============================================================

def evaluate_model(model, X_test, y_test, name):
    preds_prob = model.predict(X_test).flatten()
    preds      = (preds_prob > 0.5).astype(int)

    acc  = accuracy_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds_prob))
    mae  = mean_absolute_error(y_test, preds_prob)

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Directional Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  RMSE                 : {rmse:.4f}")
    print(f"  MAE                  : {mae:.4f}")
    print(f"\nClassification Report:\n")
    print(classification_report(y_test, preds, target_names=["Not Up", "Up"]))
    print(f"Confusion Matrix:\n{confusion_matrix(y_test, preds)}")

    return preds, preds_prob, acc, rmse, mae

preds_s, probs_s, acc_s, rmse_s, mae_s = evaluate_model(
    model_sent, X_test_s, y_test_s, "Sentiment-Augmented LSTM"
)
preds_b, probs_b, acc_b, rmse_b, mae_b = evaluate_model(
    model_base, X_test_b, y_test_b, "Baseline LSTM (Price Only)"
)

# Summary comparison
print(f"\n{'='*50}")
print("  COMPARISON SUMMARY")
print(f"{'='*50}")
print(f"{'Metric':<28} {'Sentiment':>12} {'Baseline':>12}")
print(f"{'-'*52}")
print(f"{'Directional Accuracy':<28} {acc_s:>12.4f} {acc_b:>12.4f}")
print(f"{'RMSE':<28} {rmse_s:>12.4f} {rmse_b:>12.4f}")
print(f"{'MAE':<28} {mae_s:>12.4f} {mae_b:>12.4f}")

# ============================================================
# SECTION 10: PLOTS (save for EE appendix)
# ============================================================

# --- Plot 1: Training Loss Curves ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history_sent.history['loss'],     label='Train Loss')
axes[0].plot(history_sent.history['val_loss'], label='Val Loss')
axes[0].set_title('Sentiment LSTM — Training Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(history_base.history['loss'],     label='Train Loss')
axes[1].plot(history_base.history['val_loss'], label='Val Loss')
axes[1].set_title('Baseline LSTM — Training Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('training_loss_curves.png', dpi=150)
plt.show()
print("Saved: training_loss_curves.png")

# --- Plot 2: Predicted vs Actual Direction (test set) ---
test_days = range(len(y_test_s))

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

axes[0].plot(test_days, y_test_s,  label='Actual',    linewidth=1.5)
axes[0].plot(test_days, preds_s,   label='Predicted', linewidth=1.5, linestyle='--')
axes[0].set_title('Sentiment LSTM — Predicted vs Actual Direction (Test Set)')
axes[0].set_ylabel('Direction (1=Up, 0=Not Up)')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(test_days, y_test_b,  label='Actual',    linewidth=1.5)
axes[1].plot(test_days, preds_b,   label='Predicted', linewidth=1.5, linestyle='--')
axes[1].set_title('Baseline LSTM — Predicted vs Actual Direction (Test Set)')
axes[1].set_ylabel('Direction (1=Up, 0=Not Up)')
axes[1].set_xlabel('Test Day')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('predicted_vs_actual.png', dpi=150)
plt.show()
print("Saved: predicted_vs_actual.png")

# --- Plot 3: Bar chart comparison ---
metrics   = ['Directional Accuracy', 'RMSE', 'MAE']
sent_vals = [acc_s, rmse_s, mae_s]
base_vals = [acc_b, rmse_b, mae_b]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))
bars1 = ax.bar(x - width/2, sent_vals, width, label='Sentiment LSTM', color='steelblue')
bars2 = ax.bar(x + width/2, base_vals, width, label='Baseline LSTM',  color='coral')

ax.set_title('Model Comparison — Evaluation Metrics')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylabel('Score')
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.7)

for bar in bars1 + bars2:
    ax.annotate(f'{bar.get_height():.3f}',
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 4), textcoords='offset points',
                ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150)
plt.show()
print("Saved: model_comparison.png")

# ============================================================
# SECTION 11: SAVE MODELS
# ============================================================

model_sent.save('lstm_sentiment_model.h5')
model_base.save('lstm_baseline_model.h5')
print("\nModels saved: lstm_sentiment_model.h5, lstm_baseline_model.h5")
print("\nDone. Copy all .png files and results above into your EE Results section.")
