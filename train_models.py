import pandas as pd
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Bidirectional, Dropout, GRU
from sklearn.model_selection import train_test_split
import joblib

def create_sequences(data, seq_length):
    x = []
    y = []
    for i in range(len(data) - seq_length):
        x.append(data[i:(i + seq_length)])
        y.append(data[i + seq_length, 0])  # Predicting PM2.5 (index 0 after scaling/ordering)
    return np.array(x), np.array(y)

def train_and_save_models(processed_data_path='processed_data.csv', seq_length=24):
    if not os.path.exists(processed_data_path):
        print(f"Processed data not found at {processed_data_path}. Run preprocess.py first.")
        return

    df = pd.read_csv(processed_data_path)
    # Filter features for training: PM2.5 is target, others are features
    # Numerical features were scaled in preprocess.py: 
    # ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3', 'TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM']
    features = df[['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3', 'TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM']].values
    
    x, y = create_sequences(features, seq_length)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    # 1. LSTM Model
    print("Training LSTM Model...")
    lstm_model = Sequential([
        LSTM(50, activation='relu', input_shape=(seq_length, x.shape[2])),
        Dense(1)
    ])
    lstm_model.compile(optimizer='adam', loss='mse')
    lstm_model.fit(x_train, y_train, epochs=3, batch_size=128, validation_split=0.1, verbose=1)
    lstm_model.save('best_lstm_model.keras')

    # 2. BiLSTM Model
    print("Training BiLSTM Model...")
    bilstm_model = Sequential([
        Bidirectional(LSTM(50, activation='relu'), input_shape=(seq_length, x.shape[2])),
        Dense(1)
    ])
    bilstm_model.compile(optimizer='adam', loss='mse')
    bilstm_model.fit(x_train, y_train, epochs=3, batch_size=128, validation_split=0.1, verbose=1)
    bilstm_model.save('best_bilstm_model.keras')

    # 3. GRU Model
    print("Training GRU Model...")
    gru_model = Sequential([
        GRU(50, activation='relu', input_shape=(seq_length, x.shape[2])),
        Dense(1)
    ])
    gru_model.compile(optimizer='adam', loss='mse')
    gru_model.fit(x_train, y_train, epochs=3, batch_size=128, validation_split=0.1, verbose=1)
    gru_model.save('best_gru_model.keras')

    print("All models trained and saved.")

if __name__ == "__main__":
    train_and_save_models()
