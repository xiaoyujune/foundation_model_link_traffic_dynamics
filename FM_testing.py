import torch
import pandas as pd
import numpy as np
import pickle
from torch.utils.data import DataLoader
from pathlib import Path
import os

from Training import Config, TrafficDataset, TrafficMAE, TrafficPreprocessor

def run_final_inference(OUTPUT_DIR, data_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running ultimate evaluation on {device}...\n")

    # ==========================================
    # LOAD THE SAVED PREPROCESSOR
    # ==========================================
    # use the exact preprocessor fitted on the training data
    preprocessor_path = Path('record/traffic_preprocessor.pkl')
        
    with open(preprocessor_path, 'rb') as f:
        preprocessor = pickle.load(f)
    print("✓ Preprocessor loaded successfully.")

    # ==========================================
    # LOAD TESTING DATA
    # ==========================================
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    data['Time'] = pd.to_datetime(data['Time'])
    test_df = data.copy()


    # ==========================================
    # TRANSFORM DATA & CREATE LOADER
    # ==========================================
    test_cat, test_num, test_y = preprocessor.transform(test_df)
    test_ds = TrafficDataset(test_cat, test_num, test_y)
    
    test_loader = DataLoader(test_ds, batch_size=4096, shuffle=False, 
                             num_workers=8, pin_memory=True)

    # ==========================================
    # INITIALIZE & LOAD THE TRAINED MODEL
    # ==========================================
    config = Config() 
    model = TrafficMAE(len(config.NUM_FEATURES), preprocessor.cat_cardinalities, config).to(device)
    
    model_path = Path('record/traffic_mae_finetuned.pth')
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("Model weights loaded successfully.")

    # ==========================================
    # EXECUTE INFERENCE
    # ==========================================
    all_predictions = []
    all_targets = []
    
    total_mape = 0
    total_mae = 0

    with torch.no_grad():
        for batch in test_loader:
            x_num = batch['num_features'].to(device)
            x_cat = batch['cat_features'].to(device)
            target = batch['target'].to(device)
            
            # Use AMP for maximum inference speed
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                pred, _ = model(x_num, x_cat)
                pred = pred.squeeze()
                
                # Calculate batch errors
                batch_mape = torch.mean(torch.abs((target - pred) / (target + 1e-5)))
                batch_mae = torch.mean(torch.abs(target - pred))
                
            total_mape += batch_mape.item()
            total_mae += batch_mae.item()
            
            # Store results for the CSV
            all_predictions.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

    # ==========================================
    # CALCULATE FINAL METRICS
    # ==========================================
    final_mape = total_mape / len(test_loader)
    final_mae = total_mae / len(test_loader)

    print("\n" + "="*50)
    print("FINAL METRICS (TEST SET)")
    print("="*50)
    print(f"Final MAPE: {final_mape * 100:.2f}%")
    print(f"Final MAE:  {final_mae:.4f} hour")
    print("="*50 + "\n")
    # save to txt for record
    with open(os.path.join(OUTPUT_DIR, "final_metrics.txt"), 'w') as f:
        f.write("FINAL PUBLICATION METRICS (TEST SET)\n")
        f.write("="*50 + "\n")
        f.write(f"Final MAPE: {final_mape:.10f}\n")
        f.write(f"Final MAE:  {final_mae:.10f} hour\n")
        # seconds
        f.write(f"Final MAE:  {final_mae*3600:.4f} seconds\n")
        f.write("="*50 + "\n")

    # ==========================================
    # 7. SAVE RESULTS 
    # ==========================================
    test_df['Actual_Travel_Time'] = all_targets
    test_df['Estimated_Travel_Time'] = all_predictions
    
    output_cols = ['Link_ID', 'Time', 'Actual_Travel_Time', 'Estimated_Travel_Time']
    
    output_path = os.path.join(OUTPUT_DIR, "predictions_results.csv")
    test_df[output_cols].to_csv(output_path, index=False)


if __name__ == "__main__":
    output_dir = 'record/test_LA_county_2ndDec'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    run_final_inference(OUTPUT_DIR=output_dir, data_path='testing_data_2025-12-08_2025-12-14_LA_County.pkl')