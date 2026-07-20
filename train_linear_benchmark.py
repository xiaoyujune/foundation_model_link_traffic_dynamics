import pandas as pd
import numpy as np
import pickle
import os
import gc


# ==========================================
# CONFIGURATION
# ==========================================
CAT_FEATURES = ['Land_Use', 'Time_of_Day', 'Day_of_Week', 'Holiday', 'Weather_Type']
NUM_FEATURES = [
    'Num_Lanes', 'Length', 'Free_Flow_Speed', 'Num_In_Links', 'Num_Out_Links', 'Orientation', 'Grade', 
    'Sinuosity', 'Max_Curvature', 'Mean_Curvature',
    'Previous_Speed', 'Previous_Flow', 'Previous_Density', 'Flow', 'Density', 'Truck_Proportion', 
    'Temperature', 'Visibility', 'Precipitation'
]

if __name__ == "__main__":
    os.makedirs('record', exist_ok=True)
    
    # ==========================================
    # DATA LOADING & PREPARATION
    # ==========================================
    print("Loading training data...")
    with open('learning_data_2025-11-01_2025-12-07_LA_County.pkl', 'rb') as f:
        data = pickle.load(f)
    data['Time'] = pd.to_datetime(data['Time'])
    
    val_cutoff = pd.Timestamp("2025-11-30 23:55:00")
    train_df = data[data['Time'] <= val_cutoff].copy()
    
    del data
    gc.collect()

    speeds = np.where(train_df['Speed'].values < 0.1, 0.1, train_df['Speed'].values)
    train_df['Target'] = (train_df['Length'].values / speeds).astype(np.float32)

    print("\n--- Calibrating Link-Specific Greenshields Models ---")
    
    # Calculate a global fallback model (in case of zero-shot links in testing)
    global_x = train_df['Density'].values
    global_y = speeds  
    global_slope, global_intercept = np.polyfit(global_x, global_y, 1)
    
    gs_models = {'global_fallback': (global_slope, global_intercept)}
    
    def fit_link_fd(group):
        x = group['Density'].values
        y = group['Speed'].values
        # If a link lacks variance, fallback to the global curve
        if len(x) < 2 or np.std(x) == 0:
            return (global_slope, global_intercept)
        
        # Fit a 1st degree polynomial: Speed = Slope * Density + Intercept
        slope, intercept = np.polyfit(x, y, 1)
        return (slope, intercept)

    print("Fitting individual Fundamental Diagrams for all links...")
    train_df['Speed'] = speeds
    
    # Calculate link-specific physics parameters
    link_fits = train_df.groupby('Link_ID').apply(fit_link_fd, include_groups=False).to_dict()
    gs_models.update(link_fits)

    with open('record/baseline_greenshields_dict.pkl', 'wb') as f:
        pickle.dump(gs_models, f)
    
    print(f"Calibrated {len(link_fits):,} unique Greenshields models.")
    print("\nFast baselines training complete!")