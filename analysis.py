import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
import pickle
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, Dataset
from sklearn.cluster import KMeans
import os
from matplotlib.ticker import MultipleLocator



# ==========================================
# 0. SETUP & UTILITIES
# ==========================================
from Training import Config, TrafficMAE, TrafficDataset, TrafficPreprocessor, get_device

DATA_PATH = "learning_data_2025-11-01_2025-12-07_LA_County.pkl"
PRETRAINED_PATH = "record/traffic_mae_pretrained.pth"
FINETUNED_PATH = "record/traffic_mae_finetuned.pth" 
PREPROCESSOR_PATH = "record/traffic_preprocessor.pkl"
OUTPUT_DIR = "record"

# --- HIGH RESOLUTION SETTINGS ---
plt.rcParams['figure.dpi'] = 600
plt.rcParams['savefig.dpi'] = 600
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=2) # Increases font size for readability
plt.rcParams.update({
    "font.size": 22,
    "axes.labelsize": 22,
    "axes.titlesize": 22,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 22,
    "legend.title_fontsize": 22
})

def load_everything():
    print("--- Loading Data and Models ---")
    device = get_device()
    config = Config()
    
    with open(PREPROCESSOR_PATH, "rb") as f:
        preprocessor = pickle.load(f)
        
    with open(DATA_PATH, 'rb') as f:
        df = pickle.load(f)
    
    cutoff = pd.Timestamp("2025-11-30 23:55:00")
    df_test = df[df['Time'] > cutoff]
    df_test_sample = df_test.sample(n=300000, random_state=42) 
      
    # Transform
    cat_data, num_data, targets = preprocessor.transform(df_test)
    dataset = TrafficDataset(cat_data, num_data, targets)
    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    cat_data_sample, num_data_sample, targets_sample = preprocessor.transform(df_test_sample)
    dataset_sample = TrafficDataset(cat_data_sample, num_data_sample, targets_sample)
    loader_sample = DataLoader(dataset_sample, batch_size=config.BATCH_SIZE, shuffle=False)
    
    # Load Models
    model_pre = TrafficMAE(len(config.NUM_FEATURES), preprocessor.cat_cardinalities, config).to(device)
    model_pre.load_state_dict(torch.load(PRETRAINED_PATH, map_location=device))
    model_pre.eval()
    
    model_fine = TrafficMAE(len(config.NUM_FEATURES), preprocessor.cat_cardinalities, config).to(device)
    model_fine.load_state_dict(torch.load(FINETUNED_PATH, map_location=device))
    model_fine.eval()

    # Load metrics
    df_pre = pd.read_csv(os.path.join(OUTPUT_DIR, 'log_pretrain.csv'))
    df_fine = pd.read_csv(os.path.join(OUTPUT_DIR, 'log_finetune.csv'))
    
    return df_test, loader, model_pre, model_fine, preprocessor, device, config, df_pre, df_fine, df_test_sample, loader_sample

# ==========================================
# ANALYSIS 1: NATIVE FEATURE IMPORTANCE
# ==========================================
def compute_native_importance(model, loader, device, feature_names):
    """
    Computes importance by tracking Gradients of the Output w.r.t the Input Embeddings.
    """
    print("\n[Analysis] Computing Gradient-based Feature Importance...")
    model.eval()
    
    # Store aggregated gradients per feature
    feature_grads = {name: 0.0 for name in feature_names}
    
    for batch in loader:
        x_num = batch['num_features'].to(device)
        x_cat = batch['cat_features'].to(device)
        
        # Embed inputs manually to track gradients
        embedded_tokens = model._embed_inputs(x_num, x_cat)
        embedded_tokens.retain_grad() 
        
        # Forward pass through Transformer
        batch_size = embedded_tokens.shape[0]
        cls_tokens = model.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, embedded_tokens), dim=1)
        encoded = model.transformer(x)
        link_embedding = encoded[:, 0, :]
        prediction = model.travel_time_head(link_embedding)
        
        # Backward pass
        prediction.sum().backward()
        
        # Aggregate Gradients
        # embedded_tokens shape: [Batch, N_Features, Dim]
        # We take the absolute gradient magnitude (sensitivity)
        grads = embedded_tokens.grad.abs().mean(dim=2).mean(dim=0).cpu().numpy()
        
        for i, name in enumerate(feature_names):
            feature_grads[name] += grads[i]
            
    # Normalize
    total_importance = sum(feature_grads.values())
    for k in feature_grads:
        feature_grads[k] /=  total_importance
        
    # Visualization
    sorted_feats = sorted(feature_grads.items(), key=lambda x: x[1], reverse=True)
    names, values = zip(*sorted_feats)
    
    plt.figure(figsize=(12, 10))
    top_n = len(names)  
    sns.barplot(
        x=list(values)[:top_n], 
        y=list(names)[:top_n], 
        hue=list(names)[:top_n], # Assign hue to y variable
        palette="magma", 
        legend=False 
    )
    plt.xlabel("Feature Importance (Percentage)")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "analysis_1_native_importance.pdf"), bbox_inches='tight')
    print("Saved analysis_1_native_importance.pdf")

# ==========================================
# ANALYSIS 2: FOUNDATION VS FINE-TUNED COMPARISON
# ==========================================
def compare_embeddings(df, model_pre, model_fine, loader, device):
    print("\n[Analysis] Comparing Foundation vs. Fine-tuned Embeddings...")

    static_feats = [
        'Num_Lanes', 'Length', 'Free_Flow_Speed', 'Num_In_Links', 'Num_Out_Links', 
        'Orientation', 'Grade', 'Sinuosity', 
        'Max_Curvature', 'Mean_Curvature', 'Land_Use'
    ]
    dynamic_feats = [
        'Previous_Speed', 'Previous_Flow', 'Previous_Density', 
        'Flow', 'Density', 'Truck_Proportion'
    ]
    context_feats = [
        'Time_of_Day', 'Day_of_Week', 'Holiday', 'Weather_Type', 
        'Temperature', 'Visibility', 'Precipitation'
    ]
    
    feature_groups = {
        'Static': static_feats,
        'Dynamic': dynamic_feats,
        'Context': context_feats
    }

    # We use a temporary scaler for clustering calculation
    scaler = StandardScaler()
    
    for name, cols in feature_groups.items():
        # Handle Categorical Columns (Simple factorization for clustering)
        # We create a temporary slice to avoid SettingWithCopy warnings
        temp_df = df[cols].copy()
        
        # Convert non-numeric to codes
        for c in cols:
            if temp_df[c].dtype == 'object' or temp_df[c].dtype.name == 'category':
                temp_df[c] = pd.factorize(temp_df[c])[0]
        
        # Scale
        X_cluster = scaler.fit_transform(temp_df.fillna(0))
        
        # Cluster (k=5 represents 5 distinct "States" or "Types")
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_cluster)
        
        # Save to main dataframe
        df[f'{name}_Cluster'] = labels.astype(str) # Convert to str for discrete color palette

    # Extract Embeddings
    print("   -> Extracting model embeddings...")
    
    emb_pre_list = []
    emb_fine_list = []
    
    with torch.no_grad():
        for batch in loader:
            x_num = batch['num_features'].to(device)
            x_cat = batch['cat_features'].to(device)
            
            # Get Pre-trained Embeddings
            _, z_pre = model_pre(x_num, x_cat)
            emb_pre_list.append(z_pre.cpu().numpy())
            
            # Get Fine-tuned Embeddings
            _, z_fine = model_fine(x_num, x_cat)
            emb_fine_list.append(z_fine.cpu().numpy())
            
    emb_pre = np.vstack(emb_pre_list)
    emb_fine = np.vstack(emb_fine_list)
    
    # --- A. Embedding Drift Analysis ---
    # Measure Euclidean distance between Pre-trained and Fine-tuned vector for SAME link
    drift = np.linalg.norm(emb_pre - emb_fine, axis=1)
    df['Embedding_Drift'] = drift
    
    # Correlate Drift with Congestion (Speed / Ref Speed)
    df['Congestion_Index'] = df['Free_Flow_Speed']/ df['Speed']
    reg_df = df[df['Congestion_Index'] <= 10].copy() # remove outliers for better visualization
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(data=reg_df, x='Congestion_Index', y='Embedding_Drift', alpha=0.3, s=2, edgecolor=None, color='#B6B3D6', rasterized=True)
    try:
        sns.regplot(data=reg_df, x='Congestion_Index', y='Embedding_Drift', scatter=False, color='purple')
    except:
        pass
    plt.xlabel("Congestion Level (Free-Flow Speed / Speed)", fontsize=27)
    plt.ylabel("Embedding Shift (Euclidean Distance)", fontsize=27)
    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)
    plt.savefig(os.path.join(OUTPUT_DIR, "analysis_5_embedding_drift.pdf"), bbox_inches='tight')
    
    # --- B. Latent Space Visualization (t-SNE) ---
    print("Running t-SNE on both spaces")
    # Combine to project into SHARED space
    combined_emb = np.vstack([emb_pre, emb_fine])
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    tsne_res = tsne.fit_transform(combined_emb)
    
    half = len(emb_pre)
    df['pre_x'], df['pre_y'] = tsne_res[:half, 0], tsne_res[:half, 1]
    df['fine_x'], df['fine_y'] = tsne_res[half:, 0], tsne_res[half:, 1]
    
    fig, axes = plt.subplots(2, 3, figsize=(24, 16), constrained_layout=True)

    rows = [
        ('Pre-trained Latent Space', 'pre_x', 'pre_y'),
        ('Fine-tuned Latent Space', 'fine_x', 'fine_y')
    ]
    
    cols = ['Static', 'Dynamic', 'Context']

    for r_idx, (model_name, x_col, y_col) in enumerate(rows):
        for c_idx, group_name in enumerate(cols):
            ax = axes[r_idx, c_idx]
            cluster_col = f'{group_name}_Cluster'
            
            sns.scatterplot(
                ax=ax, data=df, x=x_col, y=y_col, 
                hue=cluster_col, 
                palette='tab10', 
                s=15, alpha=0.6, 
                legend=False, 
                edgecolor=None, rasterized=True
            )
            
            if r_idx == 0:
                ax.set_title(f"Colored by {group_name} Clusters", pad=15, fontsize=32)
            
            if c_idx == 0:
                ax.set_ylabel(f"{model_name}\nt-SNE Dimension 2", fontsize = 32)
            else:
                ax.set_ylabel("")
                
            ax.set_xlabel("t-SNE Dimension 1", fontsize=30)
            ax.grid(False) 

    plt.savefig(os.path.join(OUTPUT_DIR, "analysis_5_tsne_structure_comparison.pdf"), bbox_inches='tight')
    print("Saved analysis_5_tsne_structure_comparison.pdf")


    # --- C. Congestion Colored Comparison ---
    bins = [0, 1, 1.2, 1.5, np.inf]
    labels = ['0-1', '1-1.2', '1.2-1.5', '>1.5']
    df['Congestion_Group'] = pd.cut(df['Congestion_Index'], bins=bins, labels=labels)

    traffic_palette = {
        '0-1': '#2ecc71', # Green
        '1-1.2':  '#f1c40f', # Yellow
        '1.2-1.5':     '#e67e22', # Orange
        '>1.5':    '#c0392b'  # Deep Red
    }

    fig, axes = plt.subplots(1, 2, figsize=(20, 12))

    # --- Plot 1: Pre-trained---
    sns.scatterplot(
        ax=axes[0], 
        data=df, 
        x='pre_x', y='pre_y', 
        hue='Congestion_Group', 
        hue_order=labels,
        palette=traffic_palette, 
        alpha=0.6, s=15, edgecolor=None, rasterized=True
    )
    axes[0].set_title("Pre-trained Latent Space", pad=15, fontsize=38)
    axes[0].set_xlabel("t-SNE Dimension 1", fontsize=36)
    axes[0].set_ylabel("t-SNE Dimension 2", fontsize=36)
    axes[0].get_legend().remove() 
    axes[0].tick_params(axis='both', which='major', labelsize=30)
    axes[0].grid(False)

    # --- Plot 2: Fine-tuned ---
    sns.scatterplot(
        ax=axes[1], 
        data=df, 
        x='fine_x', y='fine_y', 
        hue='Congestion_Group', 
        hue_order=labels,
        palette=traffic_palette, 
        alpha=0.6, s=15, edgecolor=None, rasterized=True
    )
    axes[1].set_title("Fine-tuned Latent Space", pad=15, fontsize=38)
    axes[1].set_xlabel("t-SNE Dimension 1", fontsize=36)
    axes[1].set_ylabel("t-SNE Dimension 2", fontsize=36)
    axes[1].tick_params(axis='both', which='major', labelsize=30)
    handles, labels_leg = axes[1].get_legend_handles_labels()
    axes[1].get_legend().remove() 
    axes[1].grid(False)

    fig.legend(handles, labels_leg, loc='upper center', bbox_to_anchor=(0.5, 0.05), 
            ncol=4, title="Congestion Level (Free-Flow Speed / Speed)", title_fontsize=36, fontsize=36, markerscale=5)
    plt.tight_layout(rect=[0, 0.06, 1, 0.95])

    plt.savefig(os.path.join(OUTPUT_DIR, "analysis_5_tsne_comparison_congestion.pdf"), bbox_inches='tight')
    print("Saved analysis_5_tsne_comparison_congestion.pdf")
    
    return emb_fine 

# ==========================================
# ANALYSIS 3: FUNDAMENTAL DIAGRAM & PHYSICS
# ==========================================
def analyze_physics(df, embeddings):
    print("\n[Analysis] Verifying Latent Physics (Fundamental Diagram)")
    
    # Dimensionality Reduction (2D PCA)
    # We project the 64-dim embeddings down to 2D to visualize the "Manifold"
    # This helps visualize if the model learned a continuous surface (manifold) 
    # rather than random scattered clusters.
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(embeddings)
    
    df['pca_x'] = pca_result[:, 0]
    df['pca_y'] = pca_result[:, 1]

    # Generating Linked Visualization
    # Create Figure with 2 Subplots: 2D Latent Space vs. 2D Physical Reality
    fig = plt.figure(figsize=(13, 28))
    
    ax1 = fig.add_subplot(211)
    
    sc1 = ax1.scatter(
        df['pca_x'], df['pca_y'],
        c=df['Speed'], 
        cmap='turbo_r', 
        s=5, alpha=0.6,
        edgecolor=None, rasterized=True
    )
    
    ax1.set_title("Learned Latent Space (PCA)\n(The 'Brain' of the Model)", fontsize=30, pad=10)
    ax1.set_xlabel("Latent Dimension 1", fontsize=28)
    ax1.set_ylabel("Latent Dimension 2", fontsize=28)
    
    ax2 = fig.add_subplot(212)
    
    # Fundamental Diagram: Flow (y) vs Density (x)
    sc2 = ax2.scatter(
        df['Density'], 
        df['Flow'] / df['Num_Lanes'], 
        c=df['Speed'], 
        cmap='turbo_r', 
        s=5, alpha=0.6,
        edgecolor=None, rasterized=True
    )
    
    ax2.set_title("Ground Truth Fundamental Diagram\n(The Physics of Reality)", pad=10, fontsize=30)
    ax2.set_xlabel("Density (veh/mile/lane)", fontsize=28)
    ax2.set_ylabel("Flow (veh/5 minutes/lane)", fontsize=28)
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    cbar = fig.colorbar(sc2, ax=[ax1, ax2], shrink=0.5, pad=0.05)
    cbar.set_label("Traffic Speed (mph)", fontsize=26)
    plt.savefig(os.path.join(OUTPUT_DIR, "analysis_2d_physics_linked.pdf"), bbox_inches='tight')
    print("Saved analysis_2d_physics_linked.pdf")

# ==========================================
# ANALYSIS 4: ERROR PATTERNS
# ==========================================
def analyze_error(df, model_fine, loader, device):  
    # Get Predictions
    preds = []
    targets = []
    with torch.no_grad():
        for batch in loader:
            x_num = batch['num_features'].to(device)
            x_cat = batch['cat_features'].to(device)
            y = batch['target'].to(device)
            p, _ = model_fine(x_num, x_cat)
            preds.extend(p.squeeze().cpu().numpy())
            targets.extend(y.cpu().numpy())
            
    df['Predicted_TT'] = preds
    df['Actual_TT'] = targets
    # MAPE
    df['Error_MAPE'] = np.abs((df['Actual_TT'] - df['Predicted_TT']) / (df['Actual_TT'] + 1e-5))
    
    # Extract Hour
    df['Hour'] = df['Time'].dt.hour
    
    plt.figure(figsize=(14, 8))
    
    # Boxplot: X=Hour, Y=MAPE
    sns.boxplot(
        data=df, 
        x='Hour', 
        y='Error_MAPE', 
        hue='Hour',
        palette='viridis', 
        legend=False,
        showfliers=False
    )

    plt.xlabel("Hour of Day")
    plt.ylabel("Absolute Percentage Error")
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)

    hourly_mean = df.groupby('Hour')['Error_MAPE'].median()
    plt.plot(hourly_mean.index, hourly_mean.values, color='red', linestyle='-', linewidth=2, label='Median Error', marker='o')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "analysis_4_temporal_boxplot.pdf"), bbox_inches='tight')
    print("Saved analysis_4_temporal_boxplot.pdf")

# ==========================================
# ANALYSIS 5: LOSS / MAPE OVER EPOCHS
# ==========================================
def plot_curves(df_pre, df_fine):

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    color_train = '#1f77b4' # Blue
    color_val   = '#ff7f0e' # Orange

    if 'train_loss' in df_pre.columns and 'val_loss' in df_pre.columns:
        ax_left = axes[0]
        # --- Left Axis: Training ---
        line1 = ax_left.plot(df_pre['epoch'], df_pre['train_loss'], label='Train Loss', color=color_train, linewidth=2, marker='o')
        ax_left.set_xlabel('Epoch', fontsize=18)
        ax_left.set_ylabel('Train Loss', color=color_train, fontweight='bold', fontsize=18)
        ax_left.tick_params(axis='y', labelcolor=color_train)
        ax_left.set_title('Pre-training Loss', fontsize=22)
        ax_left.grid(True, linestyle='--', alpha=0.5)

        # --- Right Axis: Validation ---
        ax_right = ax_left.twinx()  # Create a second y-axis that shares the same x-axis
        line2 = ax_right.plot(df_pre['epoch'], df_pre['val_loss'], label='Validation Loss', color=color_val, linewidth=2, linestyle='--', marker='o')
        ax_right.set_ylabel('Validation Loss', color=color_val, fontweight='bold', fontsize=18)
        ax_right.tick_params(axis='y', labelcolor=color_val)
        
        # Combine legends from both axes
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax_left.legend(lines, labels, loc='upper right')

        ax_left.grid(True, linestyle='--', alpha=0.3, color = color_train)   
        ax_right.grid(True, linestyle='--', alpha=0.3, color = color_val)
    else:
        axes[0].text(0.5, 0.5, 'Loss data not found', ha='center', va='center')

    # --- Fine-tuning MAPE ---
    if 'train_mape' in df_fine.columns and 'val_mape' in df_fine.columns:
        ax_left = axes[1]
    
        # --- Left Axis: Training ---
        line1 = ax_left.plot(df_fine['epoch'], df_fine['train_mape'], label='Train MAPE', color=color_train, linewidth=2, marker='o')
        ax_left.set_xlabel('Epoch', fontsize=18)
        ax_left.set_ylabel('Train MAPE', color=color_train, fontweight='bold', fontsize=18)
        ax_left.tick_params(axis='y', labelcolor=color_train)
        ax_left.set_title('Fine-tuning MAPE', fontsize=22)
        ax_left.grid(True, linestyle='--', alpha=0.5)

        # --- Right Axis: Validation ---
        ax_right = ax_left.twinx()  # Create a second y-axis that shares the same x-axis
        line2 = ax_right.plot(df_fine['epoch'], df_fine['val_mape'], label='Validation MAPE', color=color_val, linewidth=2, linestyle='--', marker='o')
        ax_right.set_ylabel('Validation MAPE', color=color_val, fontweight='bold', fontsize=18)
        ax_right.tick_params(axis='y', labelcolor=color_val)
        
        # Combine legends from both axes
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax_left.legend(lines, labels, loc='upper right')

        ax_left.grid(True, linestyle='--', alpha=0.3, color = color_train)   
        ax_right.grid(True, linestyle='--', alpha=0.3, color = color_val)
    else:
        axes[1].text(0.5, 0.5, 'MAPE data not found', ha='center', va='center')

    axes[0].xaxis.set_major_locator(MultipleLocator(5))   
    axes[0].xaxis.set_minor_locator(MultipleLocator(1))   
    axes[1].xaxis.set_major_locator(MultipleLocator(5))   
    axes[1].xaxis.set_minor_locator(MultipleLocator(1))   

    plt.tight_layout()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, "analysis_5_loss_mape_curves.pdf"), bbox_inches='tight')
    print("Saved analysis_5_loss_mape_curves.pdf")


# ==========================================
# EXECUTION
# ==========================================
if __name__ == "__main__":
    # Load Everything
    df, loader, model_pre, model_fine, prep, device, config, df_pre, df_fine, df_sample, loader_sample = load_everything()
    feature_names = config.NUM_FEATURES + config.CAT_FEATURES
    
    # Feature Importance (Native Gradients)
    compute_native_importance(model_fine, loader, device, feature_names)
    
    #  Comparison
    fine_embeddings = compare_embeddings(df_sample, model_pre, model_fine, loader_sample, device)
    
    # Physics & Fundamental Diagram
    analyze_physics(df_sample, fine_embeddings)
    
    # Temporal Error
    analyze_error(df, model_fine, loader, device)

    # Loss / MAPE Curves
    plot_curves(df_pre, df_fine)
    