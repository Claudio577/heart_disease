# heart_disease_mlp.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import xgboost as xgb

# --- 1. CARREGAR DATASET ---
@st.cache_data
def carregar_dados():
    url = "https://raw.githubusercontent.com/plotly/datasets/master/heart.csv"
    df = pd.read_csv(url)
    return df

st.title("🧠 Comparação de Modelos: Deep Learning (MLP) vs XGBoost")
st.write("Vamos comparar um modelo de Rede Neural com um modelo clássico de Machine Learning.")

df = carregar_dados()
st.dataframe(df.head())

# --- 2. PREPARAR DADOS ---
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 3. MLP (Deep Learning com TensorFlow) ---
st.subheader("🧬 Modelo Deep Learning (MLP)")

# Construção da rede
mlp = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

mlp.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Early stopping para evitar overfitting
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Treinamento
history = mlp.fit(
    X_train_scaled, y_train,
    validation_data=(X_test_scaled, y_test),
    epochs=100,
    batch_size=16,
    verbose=0,
    callbacks=[early_stop]
)

# Avaliação
y_pred_mlp = (mlp.predict(X_test_scaled) > 0.5).astype(int)
acc_mlp = accuracy_score(y_test, y_pred_mlp)
roc_mlp = roc_auc_score(y_test, y_pred_mlp)

st.write(f"**Acurácia (MLP):** {acc_mlp:.3f}")
st.write(f"**AUC (MLP):** {roc_mlp:.3f}")

# Curva de perda e acurácia
fig1, ax1 = plt.subplots(1, 2, figsize=(10,4))
ax1[0].plot(history.history['loss'], label='Treino')
ax1[0].plot(history.history['val_loss'], label='Validação')
ax1[0].set_title('Função de perda')
ax1[0].legend()

ax1[1].plot(history.history['accuracy'], label='Treino')
ax1[1].plot(history.history['val_accuracy'], label='Validação')
ax1[1].set_title('Acurácia')
ax1[1].legend()
st.pyplot(fig1)

# --- 4. XGBoost para comparação ---
st.subheader("⚙️ Modelo XGBoost (Clássico)")

xgb_model = xgb.XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss"
)
xgb_model.fit(X_train_scaled, y_train)
y_pred_xgb = xgb_model.predict(X_test_scaled)
acc_xgb = accuracy_score(y_test, y_pred_xgb)
roc_xgb = roc_auc_score(y_test, y_pred_xgb)

st.write(f"**Acurácia (XGBoost):** {acc_xgb:.3f}")
st.write(f"**AUC (XGBoost):** {roc_xgb:.3f}")

# --- 5. Comparação de desempenho ---
st.subheader("📊 Comparação de desempenho")
comp = pd.DataFrame({
    'Modelo': ['MLP (Deep Learning)', 'XGBoost (Clássico)'],
    'Acurácia': [acc_mlp, acc_xgb],
    'AUC': [roc_mlp, roc_xgb]
})
st.table(comp)

fig2, ax2 = plt.subplots()
sns.barplot(data=comp.melt(id_vars='Modelo'), x='Modelo', y='value', hue='variable', ax=ax2)
ax2.set_ylabel('Score')
st.pyplot(fig2)

st.success("✅ Comparação concluída com sucesso!")
