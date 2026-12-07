"""Numerical sensitivity and representation diagnostics for trained traffic encoders."""
import argparse
import pickle
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from Training import Config, TrafficMAE, TrafficDataset, TrafficPreprocessor
from experiments.io import dump, new_output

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

    return feature_grads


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

    return emb_pre, emb_fine, df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, help='Trusted traffic DataFrame pickle')
    parser.add_argument('--preprocessor', required=True)
    parser.add_argument('--pretrained', required=True)
    parser.add_argument('--finetuned', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--start', default='2025-12-01')
    parser.add_argument('--end', default='2025-12-07 23:55')
    parser.add_argument('--sample-size', type=int, default=300000)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--tsne', action='store_true', help='Compute joint t-SNE coordinates; no figures')
    args = parser.parse_args()
    if args.sample_size < 3:
        parser.error('At least three observations are needed for representation analysis')
    device = torch.device(args.device)
    with open(args.preprocessor, 'rb') as stream:
        processor = pickle.load(stream)
    frame = pd.read_pickle(args.data)
    frame['Time'] = pd.to_datetime(frame.Time)
    frame = frame.loc[frame.Time.between(args.start, args.end)].copy()
    if frame.empty:
        raise ValueError('No observations in the requested interval')
    config = Config()
    models = []
    for checkpoint in (args.pretrained, args.finetuned):
        model = TrafficMAE(len(config.NUM_FEATURES), processor.cat_cardinalities, config).to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        model.eval()
        models.append(model)
    cat, num, target = processor.transform(frame)
    loader = DataLoader(TrafficDataset(cat, num, target), batch_size=config.BATCH_SIZE, shuffle=False)
    importance = compute_native_importance(models[1], loader, device, config.NUM_FEATURES + config.CAT_FEATURES)
    sample = frame.sample(n=min(args.sample_size, len(frame)), random_state=42).copy()
    cat, num, target = processor.transform(sample)
    sample_loader = DataLoader(TrafficDataset(cat, num, target), batch_size=config.BATCH_SIZE, shuffle=False)
    pre, fine, sample = compare_embeddings(sample, models[0], models[1], sample_loader, device)
    arrays = dict(pretrained_embeddings=pre, finetuned_embeddings=fine,
        embedding_shift=np.linalg.norm(pre - fine, axis=1),
        congestion_index=sample.Free_Flow_Speed.to_numpy() / np.maximum(sample.Speed.to_numpy(), .1),
        finetuned_pca=PCA(n_components=2).fit_transform(fine))
    for name in ('Static_Cluster', 'Dynamic_Cluster', 'Context_Cluster'):
        arrays[name] = sample[name].to_numpy(dtype=str)
    if args.tsne:
        if len(pre) * 2 <= 30:
            raise ValueError('The specified t-SNE perplexity requires more than 30 combined observations')
        arrays['joint_tsne'] = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(np.vstack([pre, fine]))
    output = new_output(args.output)
    dump(output / 'feature_sensitivity.json', importance)
    np.savez_compressed(output / 'representations.npz', **arrays)


if __name__ == '__main__':
    main()
