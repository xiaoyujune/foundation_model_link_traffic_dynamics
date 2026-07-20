import pandas as pd
import numpy as np
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pickle
import json
import matplotlib.pyplot as plt
import os

# We must redefine the MLP class so PyTorch can map the saved weights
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

def evaluate_scenario(scenario_name, test_df, preprocessor, lgbm_model, mlp_model, gs_models, device):
    print(f"\nEvaluating Scenario: {scenario_name} ({len(test_df):,} records)")
    
    # calculate target
    speeds = np.where(test_df['Speed'].values < 0.1, 0.1, test_df['Speed'].values)
    y_test = (test_df['Length'].values / speeds).astype(np.float32)
    
    # Transform using the saved preprocessor (For LGBM, MLP)
    X_test = preprocessor.transform(test_df).astype(np.float32)

    # --------------------------------------------------
    # Evaluate LightGBM
    # --------------------------------------------------
    lgbm_preds = lgbm_model.predict(X_test)
    lgbm_mape = np.mean(np.abs((y_test - lgbm_preds) / (y_test + 1e-5)))

    # --------------------------------------------------
    # Evaluate Deep MLP
    # --------------------------------------------------
    test_loader = DataLoader(SimpleDataset(X_test, y_test), batch_size=4096, shuffle=False, num_workers=4)
    total_mlp_mape = 0
    with torch.no_grad():
        for X_b, y_b in test_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            preds = mlp_model(X_b).squeeze()
            total_mlp_mape += torch.mean(torch.abs((y_b - preds) / (y_b + 1e-5))).item()
            
    mlp_mape = total_mlp_mape / len(test_loader)

    # --------------------------------------------------
    # Evaluate Greenshields (Link-Specific)
    # --------------------------------------------------
    test_links = test_df['Link_ID'].values
    test_density = test_df['Density'].values
    global_slope, global_intercept = gs_models['global_fallback']
    
    # Fast mapping for slopes and intercepts
    slopes = np.array([gs_models.get(link, (global_slope, global_intercept))[0] for link in test_links])
    intercepts = np.array([gs_models.get(link, (global_slope, global_intercept))[1] for link in test_links])
    
    pred_speed_gs = (slopes * test_density) + intercepts
    pred_speed_gs = np.clip(pred_speed_gs, a_min = 1, a_max=None) # Prevent zero/negative speeds
    
    gs_preds = (test_df['Length'].values / pred_speed_gs).astype(np.float32)
    gs_mape = np.mean(np.abs((y_test - gs_preds) / (y_test + 1e-5)))

    # --------------------------------------------------
    # Print Results
    # --------------------------------------------------
    print(f"  Greenshields MAPE: {gs_mape * 100:.2f}%")
    print(f"  LightGBM MAPE:     {lgbm_mape * 100:.2f}%")
    print(f"  Deep MLP MAPE:     {mlp_mape * 100:.2f}%")
    
    return gs_mape * 100, lgbm_mape * 100, mlp_mape * 100

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("Loading preprocessor and models...")
    with open('record/baseline_preprocessor.pkl', 'rb') as f:
        preprocessor = pickle.load(f)
        
    lgbm_model = lgb.Booster(model_file='record/best_baseline_lgbm.txt')
    
    with open('record/mlp_config.json', 'r') as f:
        mlp_config = json.load(f)
        
    mlp_model = BaselineMLP(**mlp_config).to(device)
    mlp_model.load_state_dict(torch.load('record/best_baseline_mlp.pth', weights_only=True, map_location=device))
    mlp_model.eval()
        
    with open('record/baseline_greenshields_dict.pkl', 'rb') as f:
        gs_models = pickle.load(f)

    # ==========================================
    # DEFINE TESTING SCENARIOS
    # ==========================================
    with open('testing_data_2025-12-08_2025-12-14_LA_County.pkl', 'rb') as f:
        LA_test_data = pickle.load(f)
    with open('testing_data_2025-11-01_2025-11-30_Orange_County.pkl', 'rb') as f:
        Orange_test_data = pickle.load(f)
    with open('testing_data_2025-11-01_2025-11-30_SD_County.pkl', 'rb') as f:
        SD_test_data = pickle.load(f)
    
    scenarios = {
        "LA County (test data)": LA_test_data,
        "Zero-shot transfer (Orange County)": Orange_test_data,
        "Zero-shot transfer (San Diego County)": SD_test_data
    }

    # ==========================================
    #  RUN EVALUATIONS
    # ==========================================
    results = {
        "Scenario": [], 
        "Greenshields": [], 
        "LightGBM": [], 
        "Deep MLP": [], 
        "Foundation Model": []
    }
    
    # NOTE: pre-calculated Foundation Model mapes by running the foundation model on the same test datasets
    foundation_mapes = [5.62856461, 4.09918004, 14.62275973] 

    for i, (name, test_df) in enumerate(scenarios.items()):

        gs_score, lgbm_score, mlp_score = evaluate_scenario(
            name, test_df, preprocessor, lgbm_model, mlp_model, gs_models, device
        )
        
        results["Scenario"].append(name)
        results["Greenshields"].append(gs_score)
        results["LightGBM"].append(lgbm_score)
        results["Deep MLP"].append(mlp_score)
        results["Foundation Model"].append(foundation_mapes[i])

    # ==========================================
    # PLOT GROUPED BAR CHART
    # ==========================================
    x = np.arange(len(results["Scenario"]))
    width = 0.15  

    fig, ax = plt.subplots(figsize=(14, 7)) 

    rects1 = ax.bar(x - 1.5*width, results["Greenshields"], width, label='Greenshields', color='#BFDFD2')
    rects2 = ax.bar(x - 0.5*width, results["LightGBM"], width, label='LightGBM', color='#4198AC')
    rects3 = ax.bar(x + 0.5*width, results["Deep MLP"], width, label='Deep MLP', color='#ECB66C')
    rects4 = ax.bar(x + 1.5*width, results["Foundation Model"], width, label='Foundation Model', color='#ED8D5A')

    ax.set_ylabel('MAPE (%)', fontsize=16)

    ax.set_xticks(x)
    ax.set_xticklabels(results["Scenario"], rotation=0, fontsize=16) 
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=16)

    # Add numbers on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            if height > 0:
                ax.annotate(f'{height:.1f}',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),  
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=14, rotation=0, 
                            ) 

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)
    autolabel(rects4)

    fig.tight_layout()
    plt.savefig('record/scenario_comparison_chart.pdf', bbox_inches='tight')
    
    