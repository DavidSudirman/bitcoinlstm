# ============================================================
# EE Computer Science - Bitcoin Price Direction Prediction
# Candidate: 0097
# Dataset 4 (SUPPORTING COMPARISON): danilocorsi composite dataset
# Source: FNG Index + CBBI + Gemini LLM sentiment (NOT Reddit)
# Period: 2021 (to match 1-year RQ window), Daily Granularity
# NOTE: This dataset tests a DIFFERENT sentiment source than the
#       Reddit-based main RQ. Included only as a comparison point.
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

WINDOW_SIZE  = 7
TRAIN_SPLIT  = 0.8
EPOCHS       = 100
BATCH_SIZE   = 16
LSTM_UNITS   = 64
DROPOUT_RATE = 0.2
L2_REG       = 0.001
PATIENCE     = 10
RANDOM_SEED  = 42
YEAR         = 2021

np.random.seed(RANDOM_SEED)

# ============================================================
# SECTION 2: LOAD DATA
# ============================================================

# ---- LOCAL (VS Code) ----
df = pd.read_csv('merged_no_text_daily_gemini-1.5-flash_opinion.csv')

# ---- COLAB (swap in when moving to Colab) ----
# from google.colab import files
# uploaded = files.upload()
# df = pd.read_csv('merged_no_text_daily_gemini-1.5-flash_opinion.csv')

print(f"Raw dataset: {len(df)} rows")

# ============================================================
# SECTION 3: PREPROCESSING — Filter to 2021
# ============================================================

df['timestamp'] = pd.to_datetime(df['timestamp'])
df_year = df.copy().reset_index(drop=True)   # use FULL dataset 2018-2024
print(f"Full dataset rows: {len(df_year)}")

# Encode LLM sentiment_class to a numeric value
sentiment_map = {'negative': -1, 'neutral': 0, 'positive': 1}
df_year['sentiment_encoded'] = df_year['sentiment_class'].map(sentiment_map)

# Binary label: 1 = Up, 0 = Not Up (same scheme as other 3 datasets)
df_year['label_binary'] = (df_year['trend'] == 'up').astype(int)

print(f"\nBinary label distribution:\n{df_year['label_binary'].value_counts()}")
print(f"Up proportion: {df_year['label_binary'].mean():.3f}")

df_year = df_year.dropna(subset=['close', 'fng_value', 'cbbi_value', 'sentiment_encoded'])
print(f"Rows after dropping NaN: {len(df_year)}")

# ============================================================
# SECTION 4: FEATURE SETS
# ============================================================
# Composite sentiment features: Fear&Greed, CBBI, LLM sentiment

SENTIMENT_FEATURES = [
    'close',
    'fng_value',
    'cbbi_value',
    'sentiment_encoded'
]

BASELINE_FEATURES = ['close']
labels = df_year['label_binary'].values

# ============================================================
# SECTION 5: SLIDING WINDOW
# ============================================================

def make_sequences(data, labels, window=WINDOW_SIZE):
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i - window : i])
        y.append(labels[i])
    return np.array(X), np.array(y)

# ============================================================
# SECTION 6: SCALE, SPLIT, SEQUENCE (no-leakage version)
# ============================================================

scaler_sent = MinMaxScaler()
scaler_base = MinMaxScaler()

# Split RAW data chronologically FIRST (before scaling) to prevent leakage
split_row = int(len(df_year) * TRAIN_SPLIT)
train_df = df_year.iloc[:split_row]
test_df  = df_year.iloc[split_row:]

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

print(f"\nSentiment model — Train: {X_train_s.shape}, Test: {X_test_s.shape}")
print(f"Baseline model  — Train: {X_train_b.shape}, Test: {X_test_b.shape}")

# --- IMPORTANT: majority-class baseline (the honesty check) ---
majority_acc = max(y_test_s.mean(), 1 - y_test_s.mean())
print(f"\n*** Majority-class baseline accuracy: {majority_acc:.4f} ***")
print("    (Any model must BEAT this to show it learned real signal)")

# ============================================================
# SECTION 7: MODEL BUILDER
# ============================================================

def build_lstm(input_shape):
    model = Sequential([
        LSTM(LSTM_UNITS, input_shape=input_shape,
             kernel_regularizer=l2(L2_REG)),
        Dropout(DROPOUT_RATE),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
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

print("\n--- Training Sentiment LSTM (Composite, 2021) ---")
model_sent = build_lstm((X_train_s.shape[1], X_train_s.shape[2]))
history_sent = model_sent.fit(
    X_train_s, y_train_s,
    epochs=EPOCHS, batch_size=BATCH_SIZE,
    validation_split=0.1, callbacks=[early_stop], verbose=1
)

print("\n--- Training Baseline LSTM (Composite, 2021) ---")
model_base = build_lstm((X_train_b.shape[1], X_train_b.shape[2]))
history_base = model_base.fit(
    X_train_b, y_train_b,
    epochs=EPOCHS, batch_size=BATCH_SIZE,
    validation_split=0.1, callbacks=[early_stop], verbose=1
)

# ============================================================
# SECTION 9: EVALUATE
# ============================================================

def evaluate_model(model, X_test, y_test, name):
    preds_prob = model.predict(X_test).flatten()
    preds      = (preds_prob > 0.5).astype(int)
    acc  = accuracy_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds_prob))
    mae  = mean_absolute_error(y_test, preds_prob)
    print(f"\n{'='*50}\n  {name}\n{'='*50}")
    print(f"  Directional Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  RMSE                 : {rmse:.4f}")
    print(f"  MAE                  : {mae:.4f}")
    print(classification_report(y_test, preds, target_names=["Not Up", "Up"], zero_division=0))
    print(f"Confusion Matrix:\n{confusion_matrix(y_test, preds)}")
    return preds, preds_prob, acc, rmse, mae

preds_s, probs_s, acc_s, rmse_s, mae_s = evaluate_model(
    model_sent, X_test_s, y_test_s, "Sentiment LSTM (Composite 2021)"
)
preds_b, probs_b, acc_b, rmse_b, mae_b = evaluate_model(
    model_base, X_test_b, y_test_b, "Baseline LSTM (Composite 2021)"
)

print(f"\n{'='*50}\n  COMPOSITE 2021 COMPARISON SUMMARY\n{'='*50}")
print(f"{'Metric':<28} {'Sentiment':>12} {'Baseline':>12}")
print(f"{'-'*52}")
print(f"{'Directional Accuracy':<28} {acc_s:>12.4f} {acc_b:>12.4f}")
print(f"{'RMSE':<28} {rmse_s:>12.4f} {rmse_b:>12.4f}")
print(f"{'MAE':<28} {mae_s:>12.4f} {mae_b:>12.4f}")
print(f"\nMajority-class baseline to beat: {majority_acc:.4f}")

# ============================================================
# SECTION 10: PLOTS
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history_sent.history['loss'], label='Train Loss')
axes[0].plot(history_sent.history['val_loss'], label='Val Loss')
axes[0].set_title('Sentiment LSTM (Composite) — Training Loss')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].legend(); axes[0].grid(True)
axes[1].plot(history_base.history['loss'], label='Train Loss')
axes[1].plot(history_base.history['val_loss'], label='Val Loss')
axes[1].set_title('Baseline LSTM (Composite) — Training Loss')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss'); axes[1].legend(); axes[1].grid(True)
plt.tight_layout(); plt.savefig('composite_training_loss_curves.png', dpi=150); plt.show()

test_steps = range(len(y_test_s))
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
axes[0].plot(test_steps, y_test_s, label='Actual')
axes[0].plot(test_steps, preds_s, label='Predicted', linestyle='--')
axes[0].set_title('Sentiment LSTM (Composite) — Predicted vs Actual')
axes[0].set_ylabel('Direction (1=Up, 0=Not Up)'); axes[0].legend(); axes[0].grid(True)
axes[1].plot(test_steps, y_test_b, label='Actual')
axes[1].plot(test_steps, preds_b, label='Predicted', linestyle='--')
axes[1].set_title('Baseline LSTM (Composite) — Predicted vs Actual')
axes[1].set_ylabel('Direction (1=Up, 0=Not Up)'); axes[1].set_xlabel('Test Day')
axes[1].legend(); axes[1].grid(True)
plt.tight_layout(); plt.savefig('composite_predicted_vs_actual.png', dpi=150); plt.show()

metrics = ['Directional Accuracy', 'RMSE', 'MAE']
sent_vals = [acc_s, rmse_s, mae_s]; base_vals = [acc_b, rmse_b, mae_b]
x = np.arange(len(metrics)); width = 0.35
fig, ax = plt.subplots(figsize=(9, 5))
bars1 = ax.bar(x - width/2, sent_vals, width, label='Sentiment LSTM', color='steelblue')
bars2 = ax.bar(x + width/2, base_vals, width, label='Baseline LSTM', color='coral')
ax.set_title('Composite 2021 Model Comparison — Evaluation Metrics')
ax.set_xticks(x); ax.set_xticklabels(metrics); ax.set_ylabel('Score'); ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.7)
for bar in bars1 + bars2:
    ax.annotate(f'{bar.get_height():.3f}',
                xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                xytext=(0, 4), textcoords='offset points', ha='center', fontsize=9)
plt.tight_layout(); plt.savefig('composite_model_comparison.png', dpi=150); plt.show()

# ============================================================
# SECTION 11: SAVE MODELS
# ============================================================

model_sent.save('composite_lstm_sentiment_model.h5')
model_base.save('composite_lstm_baseline_model.h5')
print("\nDone. Compare your accuracy to the majority-class baseline above.")