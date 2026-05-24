import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler
import joblib
import glob
import os

class SatelliteDataset(Dataset):
    def __init__(self, data_dir, seq_length=10, is_training=True, scaler_path='models/scaler.pkl'):
        """
        Loads multiple TLE CSVs from a directory, scales them uniformly, 
        and creates time-series sequences strictly per satellite to avoid crossover.
        """
        self.seq_length = seq_length
        self.features = ['inclination', 'raan', 'eccentricity', 'arg_perigee', 'mean_anomaly', 'mean_motion']
        
        # 1. Find all CSV files in the directory
        csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
        if not csv_files:
            raise ValueError(f"No CSV files found in {data_dir}")
            
        print(f"Found {len(csv_files)} satellite datasets.")
        
        # 2. Load all data separately into a list
        all_data_list = []
        for file in csv_files:
            df = pd.read_csv(file)
            data = df[self.features].dropna().values
            all_data_list.append(data)
            
        # 3. Fit the Scaler globally (so all satellites share the same scale)
        combined_data = np.vstack(all_data_list)
        
        if is_training:
            self.scaler = MinMaxScaler()
            self.scaler.fit(combined_data)
            os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
            joblib.dump(self.scaler, scaler_path)
            print(f"Global scaler saved to {scaler_path}")
        else:
            self.scaler = joblib.load(scaler_path)
            
        # 4. Create sequences PER SATELLITE (Prevents data leakage across satellites)
        X_all, y_all = [], []
        for data in all_data_list:
            data_scaled = self.scaler.transform(data)
            X, y = self._create_sequences(data_scaled)
            X_all.append(X)
            y_all.append(y)
            
        # Combine all perfectly segmented sequences into final tensors
        self.X = torch.cat(X_all, dim=0)
        self.y = torch.cat(y_all, dim=0)
        print(f"Total sequences created: {len(self.X)}")
        
    def _create_sequences(self, data):
        X, y = [], []
        for i in range(len(data) - self.seq_length):
            X.append(data[i:(i + self.seq_length)])
            y.append(data[i + self.seq_length])
            
        return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(np.array(y), dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]