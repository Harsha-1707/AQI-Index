import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import joblib

def preprocess_data(data_dir='data', output_file='processed_data.csv'):
    all_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    if not all_files:
        print(f"No CSV files found in {data_dir}. Please place the dataset files there.")
        return None

    df_list = []
    for filename in all_files:
        temp_df = pd.read_csv(filename)
        df_list.append(temp_df)
    
    df = pd.concat(df_list, axis=0, ignore_index=True)
    
    # Drop 'No' column as it's just an index
    if 'No' in df.columns:
        df.drop('No', axis=1, inplace=True)
    
    # Handle missing values - interpolating for numerical and backfilling for categorical/rest
    df.interpolate(method='linear', limit_direction='both', inplace=True)
    df.fillna(method='bfill', inplace=True)
    df.fillna(method='ffill', inplace=True)
    
    # Label Encoding for 'wd' (wind direction) and 'station'
    le_wd = LabelEncoder()
    df['wd'] = le_wd.fit_transform(df['wd'].astype(str))
    
    le_station = LabelEncoder()
    df['station'] = le_station.fit_transform(df['station'].astype(str))
    
    # Save encoders for later UI use
    joblib.dump(le_wd, 'wd_encoder.joblib')
    joblib.dump(le_station, 'station_encoder.joblib')
    
    # Feature engineering: create a datetime column (optional for visualization)
    df['datetime'] = pd.to_datetime(df[['year', 'month', 'day', 'hour']])
    
    # Scaling numerical features
    cols_to_scale = ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3', 'TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM']
    scaler = MinMaxScaler()
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
    
    joblib.dump(scaler, 'scaler.joblib')
    
    # Save processed data
    df.to_csv(output_file, index=False)
    print(f"Preprocessed data saved to {output_file}")
    return df

if __name__ == "__main__":
    if not os.path.exists('data'):
        os.makedirs('data')
    preprocess_data()
