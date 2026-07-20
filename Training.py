import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
import time
import shutil
from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================
class Config:
    # Model Hyperparameters
    EMBED_DIM = 64
    DEPTH = 6
    HEADS = 8
    MASK_RATIO = 0.30 
    
    # Training Settings
    BATCH_SIZE = 4096
    LR = 0.001
    LR_FINETUNE = 0.0001
    PRETRAIN_EPOCHS = 30  
    FINETUNE_EPOCHS = 30
    CONVERGENCE_THRESHOLD = 1e-3  
    CONVERGENCE_THRESHOLD_finetune = 1e-3
    
    # Feature Definitions
    CAT_FEATURES = [
        'Land_Use', 'Time_of_Day', 'Day_of_Week', 'Holiday', 'Weather_Type'
    ]
    
    NUM_FEATURES = [
        'Num_Lanes', 'Length', 'Free_Flow_Speed', 'Num_In_Links', 'Num_Out_Links', 'Orientation', 'Grade', 
        'Sinuosity', 'Max_Curvature', 'Mean_Curvature',
        'Previous_Speed', 'Previous_Flow', 'Previous_Density', 'Flow', 'Density', 'Truck_Proportion', 
        'Temperature', 'Visibility', 'Precipitation'
    ]

# ==========================================
# DATA PREPROCESSOR
# ==========================================
class TrafficPreprocessor:
    def __init__(self, cat_cols, num_cols):
        self.cat_cols = cat_cols
        self.num_cols = num_cols
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.cat_cardinalities = []

    def fit(self, df):
        print("Fitting Global Preprocessor on Training Data...")
        
        # Fit Label Encoders with an '<unknown>' fallback
        for col in self.cat_cols:
            unique_vals = df[col].astype(str).unique().tolist()
            unique_vals.append('<unknown>') 
            
            le = LabelEncoder()
            le.fit(unique_vals)
            
            self.label_encoders[col] = le
            self.cat_cardinalities.append(len(le.classes_))
        
        # Fit Scaler
        self.scaler.fit(df[self.num_cols].values)
        print("Preprocessor Fit Complete.")

    def transform(self, df):
        """
        Transforms a dataframe into clean Numpy arrays.
        Can be used for Train, Test, or Validation splits independently.
        """
        # Process Categorical safely
        cat_data = np.zeros((len(df), len(self.cat_cols)), dtype=np.int64)
        for i, col in enumerate(self.cat_cols):
            le = self.label_encoders[col]
            known_classes = set(le.classes_)
            
            # Map any unseen validation/transfer labels to '<unknown>'
            series_str = df[col].astype(str)
            series_str = series_str.where(series_str.isin(known_classes), '<unknown>')
            cat_data[:, i] = le.transform(series_str)

        # Process Numerical
        num_raw = df[self.num_cols].values
        num_data = self.scaler.transform(num_raw).astype(np.float32)
        
        # Calculate Target (Travel Time)
        speeds = df['Speed'].values
        speeds = np.where(speeds < 0.1, 0.1, speeds)
        lengths = df['Length'].values
        targets = (lengths / speeds).astype(np.float32)

        return cat_data, num_data, targets

# ==========================================
# DATASET CLASS (Lightweight Wrapper)
# ==========================================
class TrafficDataset(Dataset):
    def __init__(self, cat_data, num_data, targets):
        self.cat_data = torch.tensor(cat_data, dtype=torch.long)
        self.num_data = torch.tensor(num_data, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.cat_data)

    def __getitem__(self, idx):
        return {
            'cat_features': self.cat_data[idx],
            'num_features': self.num_data[idx],
            'target': self.targets[idx]
        }

# ==========================================
# MAE TRANSFORMER MODEL
# ==========================================
class TrafficMAE(nn.Module):
    def __init__(self, num_feature_count, cat_cardinalities, config):
        super().__init__()
        self.config = config
        self.num_feat_count = num_feature_count
        self.cat_feat_count = len(cat_cardinalities)
        self.total_tokens = self.num_feat_count + self.cat_feat_count
        
        # --- Embeddings ---
        # Projects 1 numerical value -> x-dim vector
        self.num_embeddings = nn.ModuleList([
            nn.Sequential(nn.Linear(1, config.EMBED_DIM), nn.ReLU())
            for _ in range(num_feature_count)
        ])
        
        # Projects 1 category index -> x-dim vector
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(card, config.EMBED_DIM) for card in cat_cardinalities
        ])
        
        self.mask_token = nn.Parameter(torch.randn(1, 1, config.EMBED_DIM))
        self.cls_token = nn.Parameter(torch.randn(1, 1, config.EMBED_DIM))

        # --- Encoder ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.EMBED_DIM,
            nhead=config.HEADS,
            dim_feedforward=config.EMBED_DIM * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.DEPTH)

        # --- Pre-train Heads (Reconstruction) ---
        self.num_decoder_heads = nn.ModuleList([
            nn.Linear(config.EMBED_DIM, 1) for _ in range(num_feature_count)
        ])
        self.cat_decoder_heads = nn.ModuleList([
            nn.Linear(config.EMBED_DIM, card) for card in cat_cardinalities
        ])

        # --- Fine-tune Head (Prediction) ---
        head_hidden_dim = max(config.EMBED_DIM // 2, 64)
        
        self.travel_time_head = nn.Sequential(
            nn.Linear(config.EMBED_DIM, head_hidden_dim),
            nn.ReLU(),
            nn.Linear(head_hidden_dim, 1)
        )

    def _embed_inputs(self, x_num, x_cat):
        tokens = []
        for i, layer in enumerate(self.num_embeddings):
            tokens.append(layer(x_num[:, i].unsqueeze(1)).unsqueeze(1))
        for i, layer in enumerate(self.cat_embeddings):
            tokens.append(layer(x_cat[:, i]).unsqueeze(1))
        return torch.cat(tokens, dim=1) # [Batch, Seq_Len, Dim]

    def forward_pretrain(self, x_num, x_cat):
        """
        Used ONLY during Step 1 (Self-Supervised Learning).
        Returns the reconstruction loss.
        """
        batch_size = x_num.shape[0]
        x = self._embed_inputs(x_num, x_cat)
        
        # Create Mask
        mask_prob = torch.rand(batch_size, self.total_tokens, device=x.device)
        mask_indices = mask_prob < self.config.MASK_RATIO
        
        # Apply Mask
        mask_token_expanded = self.mask_token.expand(batch_size, self.total_tokens, -1)
        x_masked = torch.where(mask_indices.unsqueeze(-1), mask_token_expanded, x)
        
        # Add CLS and Encode
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x_final = torch.cat((cls_tokens, x_masked), dim=1)
        encoded = self.transformer(x_final)
        
        # Calculate Reconstruction Loss
        encoded_feats = encoded[:, 1:, :] 
        total_loss = 0
        
        # Numerical Loss
        for i in range(self.num_feat_count):
            mask = mask_indices[:, i]
            if mask.sum() > 0:
                pred = self.num_decoder_heads[i](encoded_feats[:, i, :]).squeeze()
                loss = F.mse_loss(pred[mask], x_num[:, i][mask])
                total_loss += loss

        # Categorical Loss
        offset = self.num_feat_count
        for i in range(self.cat_feat_count):
            feat_idx = offset + i
            mask = mask_indices[:, feat_idx]
            if mask.sum() > 0:
                pred = self.cat_decoder_heads[i](encoded_feats[:, feat_idx, :])
                loss = F.cross_entropy(pred[mask], x_cat[:, i][mask])
                total_loss += loss
                
        return total_loss

    def forward(self, x_num, x_cat):
        """
        Used during Step 2 (Fine-Tuning) and Inference.
        Returns the prediction and the learned embedding.
        """
        batch_size = x_num.shape[0]
        x = self._embed_inputs(x_num, x_cat)
        
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        encoded = self.transformer(x)
        
        link_embedding = encoded[:, 0, :]
        
        prediction = self.travel_time_head(link_embedding)
        
        return prediction, link_embedding
    

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps") 
    else:
        return torch.device("cpu")
    

def main():
    with open('learning_data_2025-11-01_2025-12-07_LA_County.pkl', 'rb') as f:
        data = pickle.load(f)

    config = Config()

    # Train/Validation Split
    # We split the dataframe first, then transform
    # split based on the 'Time' in data
    cutoff = pd.Timestamp("2025-11-30 23:55:00")
    train_df = data[data['Time'] <= cutoff]
    val_df = data[data['Time'] > cutoff]

    preprocessor = TrafficPreprocessor(config.CAT_FEATURES, config.NUM_FEATURES)
    preprocessor.fit(train_df)

    # Transform separately using the preprocessor
    train_cat, train_num, train_y = preprocessor.transform(train_df)
    val_cat, val_num, val_y = preprocessor.transform(val_df)

    del data
    del train_df
    del val_df
    import gc
    gc.collect()

    # Create Datasets & Loaders
    train_ds = TrafficDataset(train_cat, train_num, train_y)
    val_ds = TrafficDataset(val_cat, val_num, val_y)

    train_loader = DataLoader(
            train_ds, 
            batch_size=config.BATCH_SIZE, 
            shuffle=True, 
            num_workers=16,   
            pin_memory=True, # Keep False for Mac
            persistent_workers=True, 
            drop_last=True  
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,  
        shuffle=False,
        num_workers=8,                 
        pin_memory=True,              # Keep False for Mac
        persistent_workers=True,       
        drop_last=False                
    )

    # Initialize Model
    device = get_device()
    model = TrafficMAE(
        num_feature_count=len(config.NUM_FEATURES),
        cat_cardinalities=preprocessor.cat_cardinalities,
        config=config
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR)

    # ==========================================
    # Initialize the AMP Scaler
    # ==========================================
    scaler = torch.amp.GradScaler('cuda')

    # Lists to store history for plotting later
    history_pretrain = []
    history_finetune = []

    # ============================
    # PHASE 1: SELF-SUPERVISED PRE-TRAINING
    # ============================
    print(f"\n--- Starting Pre-training on {device} ---")
    best_val_pretrain_loss = float('inf')
    patience = 0
    PATIENCE_LIMIT = 10

    for epoch in range(config.PRETRAIN_EPOCHS):
        start_time = time.time()
        model.train()
        total_train_loss = 0
        
        # 1. Training Pass
        for batch in train_loader:
            x_num = batch['num_features'].to(device)
            x_cat = batch['cat_features'].to(device)
            
            optimizer.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                loss = model.forward_pretrain(x_num, x_cat) # Uses masking
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_train_loss += loss.item()

        # 2. Validation Pass 
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                x_num = batch['num_features'].to(device)
                x_cat = batch['cat_features'].to(device)
                
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    val_loss = model.forward_pretrain(x_num, x_cat)
                total_val_loss += val_loss.item()

        epoch_duration = time.time() - start_time
        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / len(val_loader)

        history_pretrain.append({
            'epoch': epoch + 1,
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'time_sec': epoch_duration
        })
            
        print(f"Pretrain Epoch {epoch+1}/{config.PRETRAIN_EPOCHS} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | "
              f"Time: {epoch_duration/60:.1f} min")

        checkpoint_path = f"record/pretrain_models/pretrain_epoch_{epoch+1}.pth"
        torch.save(model.state_dict(), checkpoint_path)
        
        # Early Stopping (Using VALIDATION Loss)
        if avg_val_loss < best_val_pretrain_loss - config.CONVERGENCE_THRESHOLD:
            best_val_pretrain_loss = avg_val_loss
            patience = 0
            torch.save(model.state_dict(), "record/traffic_mae_pretrained.pth")
            print("   -> Best pre-train model saved!")
        else:
            patience += 1
            if patience >= PATIENCE_LIMIT:
                print(f"Validation reconstruction plateaued for {PATIENCE_LIMIT} epochs. Stopping early.")
                break

        torch.cuda.synchronize()
        alloc = torch.cuda.memory_allocated() / 1024**3
        reserv = torch.cuda.memory_reserved() / 1024**3
        peak = torch.cuda.max_memory_allocated() / 1024**3
        print(f"GPU mem alloc={alloc:.2f} GB | reserved={reserv:.2f} GB | peak={peak:.2f} GB")


    # ============================
    # PHASE 2: SUPERVISED FINE-TUNING
    # ============================
    print("\n--- Starting Fine-tuning for Travel Time ---")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR_FINETUNE)
    scaler = torch.amp.GradScaler('cuda')

    best_val_mape = float('inf')
    patience = 0

    for epoch in range(config.FINETUNE_EPOCHS):
        start_time = time.time() 
        model.train()
        total_mape = 0
        total_mae = 0 
        
        for batch in train_loader:
            x_num = batch['num_features'].to(device)
            x_cat = batch['cat_features'].to(device)
            target = batch['target'].to(device)
            
            optimizer.zero_grad()

            with torch.autocast(device_type='cuda', dtype=torch.float16):
                pred, _ = model(x_num, x_cat)
                loss = torch.mean(torch.abs((target - pred.squeeze()) / (target + 1e-5)))
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_mape += loss.item()
            total_mae += torch.mean(torch.abs(target - pred.squeeze())).item()

        # Validation Check
        model.eval()
        val_error = 0
        val_mae_error = 0
        with torch.no_grad():
            for batch in val_loader:
                x_num = batch['num_features'].to(device)
                x_cat = batch['cat_features'].to(device)
                target = batch['target'].to(device)
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    pred, _ = model(x_num, x_cat)
                    val_error += torch.mean(torch.abs((target - pred.squeeze()) / (target + 1e-5))).item()
                    val_mae_error += torch.mean(torch.abs(target - pred.squeeze())).item()


        epoch_duration = time.time() - start_time
        train_mape = total_mape / len(train_loader)
        val_mape = val_error / len(val_loader)
        train_mae = total_mae / len(train_loader)
        val_mae = val_mae_error / len(val_loader)


        history_finetune.append({
            'epoch': epoch + 1,
            'train_mape': train_mape,
            'val_mape': val_mape,
            'train_mae': train_mae,
            'val_mae': val_mae,
            'time_sec': epoch_duration
        })

        print(f"Finetune Epoch {epoch+1} | "
              f"Train MAPE: {train_mape:.4f} | "
              f"Val MAPE: {val_mape:.4f} | "
              f"Train MAE: {train_mae:.4f} | "
              f"Val MAE: {val_mae:.4f} | "
              f"Time: {epoch_duration/60:.1f} min")
        
        # Patience-based Early Stopping on Validation Score
        if val_mape < best_val_mape - config.CONVERGENCE_THRESHOLD_finetune:
            best_val_mape = val_mape
            patience = 0
            torch.save(model.state_dict(), "record/traffic_mae_finetuned.pth")
            print("   -> Best model saved!")
        else:
            patience += 1
            if patience >= PATIENCE_LIMIT:
                print(f"Validation plateaued for {PATIENCE_LIMIT} epochs. Stopping early.")
                break

        torch.cuda.synchronize()
        alloc = torch.cuda.memory_allocated() / 1024**3
        reserv = torch.cuda.memory_reserved() / 1024**3
        peak = torch.cuda.max_memory_allocated() / 1024**3
        print(f"GPU mem alloc={alloc:.2f} GB | reserved={reserv:.2f} GB | peak={peak:.2f} GB")


    # Save the Preprocessor
    with open("record/traffic_preprocessor.pkl", "wb") as f:
        pickle.dump(preprocessor, f)
    print("Saved Preprocessor to record/traffic_preprocessor.pkl")


    # Save the history to CSV files
    pd.DataFrame(history_pretrain).to_csv("record/log_pretrain.csv", index=False)
    pd.DataFrame(history_finetune).to_csv("record/log_finetune.csv", index=False)
    print("Training logs saved")



if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent
    PRETRAIN_DIR = BASE_DIR / "record/pretrain_models"
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    for item in PRETRAIN_DIR.iterdir():
        if item.is_file() or item.is_symlink():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)
    main()