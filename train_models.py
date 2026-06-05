import os
import pickle
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Модели
from sklearn.linear_model import LogisticRegression  # ML1
from xgboost import XGBClassifier                   # ML2
from catboost import CatBoostClassifier             # ML3
from sklearn.ensemble import RandomForestClassifier # ML4
from sklearn.ensemble import StackingClassifier     # ML5

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# 1. Загрузка и предобработка данных
classification = pd.read_csv('classification.csv')
classification = classification.drop(['id', 'name', 'est_diameter_min', 'est_diameter_max', 'size_category', 'Unnamed: 0'], axis=1, errors='ignore')

y_clf = classification['hazardous'].astype(int)  
X_clf = classification.drop(columns=['hazardous'])

X_train, X_test, y_train, y_test = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

# Создаем директорию для моделей
os.makedirs('models', exist_ok=True)

# 2. Сохранение скалера (нужен для ML1 и ML6)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# --- ML1: Logistic Regression (Sklearn -> Pickle) ---
model_ml1 = LogisticRegression(random_state=42, max_iter=1000)
model_ml1.fit(X_train_scaled, y_train)
with open('models/model_ml1_logistic.pkl', 'wb') as f:
    pickle.dump(model_ml1, f)

# --- ML2: XGBoost (Встроенный инструмент -> JSON) ---
model_ml2 = XGBClassifier(random_state=42, eval_metric='logloss')
model_ml2.fit(X_train, y_train)  
model_ml2.save_model('models/model_ml2_xgboost.json')

# --- ML3: CatBoost (Встроенный инструмент -> JSON для стабильности в Python) ---
model_ml3 = CatBoostClassifier(random_state=42, verbose=0)
model_ml3.fit(X_train, y_train)
model_ml3.save_model('models/model_ml3_catboost.json', format="json") # Исправлен формат для десериализации

# --- ML4: Random Forest (Sklearn -> Pickle) ---
model_ml4 = RandomForestClassifier(random_state=42)
model_ml4.fit(X_train, y_train)
with open('models/model_ml4_random_forest.pkl', 'wb') as f:
    pickle.dump(model_ml4, f)

# --- ML5: Stacking (Sklearn -> Pickle) ---
# Используем Pipeline, чтобы логистическая регрессия внутри стека автоматически масштабировала данные,
# а RandomForest работал на сырых признаках. Сам Стеккинг обучаем на сырых данных (X_train).
estimators = [
    ('lr', make_pipeline(StandardScaler(), LogisticRegression(random_state=42, max_iter=1000))),
    ('rf', RandomForestClassifier(random_state=42))
]
model_ml5 = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression())
model_ml5.fit(X_train, y_train) 

with open('models/model_ml5_stacking.pkl', 'wb') as f:
    pickle.dump(model_ml5, f)

# --- ML6: Neural Network (TensorFlow -> Keras) ---
input_dim = X_train_scaled.shape[1]

model_ml6 = Sequential([
    Dense(64, activation='relu', input_shape=(input_dim,)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid') 
])

model_ml6.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model_ml6.fit(X_train_scaled, y_train, epochs=15, batch_size=32, verbose=0, validation_split=0.1)
model_ml6.save('models/model_ml6_nn.keras')

print("🎉 Все модели успешно обучены и сохранены в папку 'models/'!")