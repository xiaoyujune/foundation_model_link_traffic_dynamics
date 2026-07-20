import pandas as pd
import numpy as np
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import optuna
import pickle
import json
import os
import gc
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# ==========================================
# CONFIGURATION & MLP CLASS
# ==========================================
CAT_FEATURES = ['Land_Use', 'Time_of_Day', 'Day_of_Week', 'Holiday', 'Weather_Type']
NUM_FEATURES = [
    'Num_Lanes', 'Length', 'Free_Flow_Speed', 'Num_In_Links', 'Num_Out_Links', 'Orientation', 'Grade', 
    'Sinuosity', 'Max_Curvature', 'Mean_Curvature',
    'Previous_Speed', 'Previous_Flow', 'Previous_Density', 'Flow', 'Density', 'Truck_Proportion', 
    'Temperature', 'Visibility', 'Precipitation'
]

class BaselineMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, depth, dropout):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout)])
        layers.append(nn.Linear(hidden_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class SimpleDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

# ==========================================
# MAIN TRAINING PIPELINE
# ==========================================
if __name__ == "__main__":
    # os.makedirs('record', exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("Loading training data...")
    with open('learning_data_2025-11-01_2025-12-07_LA_County.pkl', 'rb') as f:
        data = pickle.load(f)
    data['Time'] = pd.to_datetime(data['Time'])
    
    speeds = np.where(data['Speed'].values < 0.1, 0.1, data['Speed'].values)
    data['Target'] = (data['Length'].values / speeds).astype(np.float32)

    val_cutoff = pd.Timestamp("2025-11-30 23:55:00")

    # Split data chronologically
    train_df = data[data['Time'] <= val_cutoff].copy()
    val_df = data[data['Time'] > val_cutoff].copy()
    
    tune_train_df = train_df[train_df['Time'] >= pd.Timestamp("2025-11-17 00:00:00")].copy()

    print("Fitting Preprocessor...")
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), NUM_FEATURES),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_FEATURES)
    ])
    preprocessor.fit(train_df)
    
    with open('record/baseline_preprocessor.pkl', 'wb') as f:
        pickle.dump(preprocessor, f)

    # Transform data into Numpy Arrays
    X_train = preprocessor.transform(train_df).astype(np.float32)
    y_train = train_df['Target'].values.astype(np.float32)
    X_val = preprocessor.transform(val_df).astype(np.float32)
    y_val = val_df['Target'].values.astype(np.float32)
    X_tune = preprocessor.transform(tune_train_df).astype(np.float32)
    y_tune = tune_train_df['Target'].values.astype(np.float32)

    # Clean up RAM
    del data, train_df, val_df, tune_train_df
    gc.collect()

    # ==========================================
    # LIGHTGBM TUNING & TRAINING
    # ==========================================
    print("\n--- Tuning LightGBM ---")
    
    def lgbm_objective(trial):
        params = {
            'objective': 'mape',
            'metric': 'mape',
            'boosting_type': 'gbdt',
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 31, 256),
            'max_depth': trial.suggest_int('max_depth', 5, 15),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
            'n_jobs': 16,
            'verbose': -1
        }
        
        train_data = lgb.Dataset(X_tune, label=y_tune)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        gbm = lgb.train(
            params, 
            train_data, 
            num_boost_round=300, 
            valid_sets=[val_data], 
            callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)]
        )
        
        preds = gbm.predict(X_val)
        mape = np.mean(np.abs((y_val - preds) / (y_val + 1e-5)))
        return mape

    study_lgbm = optuna.create_study(direction='minimize')
    study_lgbm.optimize(lgbm_objective, n_trials=20)
    print(f"Best LGBM Params: {study_lgbm.best_params}")

    print("\nTraining Final LightGBM...")
    best_lgbm_params = study_lgbm.best_params
    best_lgbm_params.update({'objective': 'mape', 'metric': 'mape', 'n_jobs': 16, 'verbose': -1})

    with open('record/lgbm_best_params.json', 'w') as f:
        json.dump(best_lgbm_params, f)
    print("✓ LightGBM hyperparameters saved to JSON.")
    
    full_train_data = lgb.Dataset(X_train, label=y_train)
    full_val_data = lgb.Dataset(X_val, label=y_val, reference=full_train_data)
    
    final_lgbm = lgb.train(
        best_lgbm_params, 
        full_train_data, 
        num_boost_round=1000, 
        valid_sets=[full_val_data], 
        callbacks=[lgb.early_stopping(stopping_rounds=30)]
    )
    final_lgbm.save_model('record/best_baseline_lgbm.txt')
    print("✓ Final LightGBM saved.")

    # ==========================================
    # DEEP MLP TUNING & TRAINING
    # ==========================================
    print("\n--- Tuning Deep MLP ---")
    input_dim = X_train.shape[1]
    
    # We build the dataloaders globally to avoid memory leaks
    tune_loader = DataLoader(SimpleDataset(X_tune, y_tune), batch_size=4096, shuffle=True, num_workers=8, pin_memory=True)
    val_loader = DataLoader(SimpleDataset(X_val, y_val), batch_size=4096, shuffle=False, num_workers=4, pin_memory=True)

    def mlp_objective(trial):
        hidden_dim = trial.suggest_categorical('hidden_dim', [128, 256, 512])
        depth = trial.suggest_int('depth', 3, 6)
        lr = trial.suggest_float('lr', 1e-4, 5e-3, log=True)
        dropout = trial.suggest_float('dropout', 0.1, 0.4)
        
        model = BaselineMLP(input_dim, hidden_dim, depth, dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        scaler = torch.amp.GradScaler('cuda')

        best_mape = float('inf')
        
        for epoch in range(5): 
            model.train()
            for X_b, y_b in tune_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                optimizer.zero_grad()
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    preds = model(X_b).squeeze()
                    loss = torch.mean(torch.abs((y_b - preds) / (y_b + 1e-5)))
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            model.eval()
            total_mape = 0
            with torch.no_grad():
                for X_b, y_b in val_loader:
                    X_b, y_b = X_b.to(device), y_b.to(device)
                    with torch.autocast(device_type='cuda', dtype=torch.float16):
                        preds = model(X_b).squeeze()
                        total_mape += torch.mean(torch.abs((y_b - preds) / (y_b + 1e-5))).item()
            
            val_mape = total_mape / len(val_loader)
            if val_mape < best_mape:
                best_mape = val_mape
                
            trial.report(val_mape, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        del model, optimizer, scaler
        torch.cuda.empty_cache()
        return best_mape

    study_mlp = optuna.create_study(direction='minimize', pruner=optuna.pruners.HyperbandPruner())
    study_mlp.optimize(mlp_objective, n_trials=20)
    print(f"Best MLP Params: {study_mlp.best_params}")

    print("\nTraining Final Deep MLP...")
    best_mlp_params = study_mlp.best_params
    
    # Save the winning MLP architecture config
    mlp_config = {
        'input_dim': input_dim, 
        'hidden_dim': best_mlp_params['hidden_dim'], 
        'depth': best_mlp_params['depth'], 
        'dropout': best_mlp_params['dropout']
    }
    with open('record/mlp_config.json', 'w') as f:
        json.dump(mlp_config, f)

    # save the best MLP hyperparameters to JSON for later reference
    with open('record/mlp_best_params.json', 'w') as f:
        json.dump(best_mlp_params, f)
    print("MLP hyperparameters saved to JSON.")


    final_mlp = BaselineMLP(**mlp_config).to(device)
    optimizer = torch.optim.AdamW(final_mlp.parameters(), lr=best_mlp_params['lr'])
    scaler = torch.amp.GradScaler('cuda')
    
    # Use the full training dataset
    full_train_loader = DataLoader(SimpleDataset(X_train, y_train), batch_size=4096, shuffle=True, num_workers=16, pin_memory=True)
    
    best_final_mape = float('inf')
    patience = 0
    
    for epoch in range(30):
        final_mlp.train()
        for X_b, y_b in full_train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                preds = final_mlp(X_b).squeeze()
                loss = torch.mean(torch.abs((y_b - preds) / (y_b + 1e-5)))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        final_mlp.eval()
        total_mape = 0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    preds = final_mlp(X_b).squeeze()
                    total_mape += torch.mean(torch.abs((y_b - preds) / (y_b + 1e-5))).item()
        
        val_mape = total_mape / len(val_loader)
        if val_mape < best_final_mape:
            best_final_mape = val_mape
            patience = 0
            torch.save(final_mlp.state_dict(), 'record/best_baseline_mlp.pth')
            print(f"  Epoch {epoch+1}: New best Val MAPE: {val_mape:.4f} - Saved!")
        else:
            patience += 1
            if patience >= 3:
                print("  Early stopping triggered for MLP.")
                break

    print("✓ Final Deep MLP saved.")
    print("\nBaseline training complete!")