"""Compute attention matrices for defined traffic scenarios; no figure generation."""
import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from Training import Config, TrafficMAE, TrafficPreprocessor
from experiments.io import new_output

def get_scenario_data(scenario_name, base_time="2025-12-08 12:00:00"):
    base = pd.DataFrame({
        'Time': [pd.Timestamp(base_time)], 'Link_ID': [99999], 'Flow': [820.0],
        'Length': [0.5], 'Truck_Proportion': [0.0], 'Free_Flow_Speed': [70.0],
        'Density': [60.0], 'Num_Lanes': [4], 'Num_In_Links': [1], 'Num_Out_Links': [1],
        'Orientation': [180.0], 'Grade': [0.0], 'Sinuosity': [1.0],
        'Max_Curvature': [0.0], 'Mean_Curvature': [0.0], 'Land_Use': ['unknown'],
        'Previous_Speed': [40.0], 'Previous_Flow': [810.0], 'Previous_Density': [58.0],
        'Day_of_Week': ['Wed'], 'Holiday': [False], 'Temperature': [70.0],
        'Precipitation': [0.0], 'Visibility': [10.0], 'Weather_Type': ['null'],
        'Time_of_Day': ['09:00'], 'Speed': [40.0]
    })

    if scenario_name == "School Zone":

        record_A = base.copy()

        record_B = base.copy()
        record_B['Free_Flow_Speed'] = 25.0
        record_B['Num_Lanes'] = 2
        record_B['Num_In_Links'] = 3
        record_B['Num_Out_Links'] = 3
        record_B['Flow'] = 200
        record_B['Previous_Flow'] = 200
        record_B['Previous_Speed'] = 30.0
        record_B['Density'] = 30
        record_B['Previous_Density'] = 30
        record_B['Land_Use'] = 'Education'

    elif scenario_name == "Truck-Heavy Uphill":

        record_A = base.copy()

        record_B = base.copy()
        record_B['Density'] = 10.0
        record_B['Previous_Density'] = 15.0
        record_B['Flow'] = 250.0
        record_B['Previous_Flow'] = 250.0
        record_B['Previous_Speed'] = 65.0
        record_B['Truck_Proportion'] = 70.0
        record_B['Grade'] = 7.0

    elif scenario_name == "High Sinuosity":

        record_A = base.copy()

        record_B = base.copy()
        record_B['Sinuosity'] = 1.4
        record_B['Max_Curvature'] = 0.2
        record_B['Mean_Curvature'] = 0.005
        record_B['Density'] = 20
        record_B['Previous_Density'] = 20
        record_B['Flow'] = 400
        record_B['Previous_Flow'] = 400
        record_B['Free_Flow_Speed'] = 60.0
        record_B['Previous_Speed'] = 60.0

    else:
        raise ValueError("Unknown Scenario")

    return record_A, record_B


def generate_contextual_analysis(result_folder='record', record_A=None, record_B=None, scenario_name="Scenario",
                                 checkpoint=None, preprocessor_path=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = Config()
    config.EMBED_DIM = 64

    with open(preprocessor_path or f'{result_folder}/traffic_preprocessor.pkl', 'rb') as f:
        preprocessor = pickle.load(f)

    experiment_df = pd.concat([record_A, record_B])
    cat_data, num_data, _ = preprocessor.transform(experiment_df)

    x_cat = torch.tensor(cat_data, dtype=torch.long).to(device)
    x_num = torch.tensor(num_data, dtype=torch.float32).to(device)

    model = TrafficMAE(len(config.NUM_FEATURES), preprocessor.cat_cardinalities, config).to(device)
    model.load_state_dict(torch.load(checkpoint or f"{result_folder}/traffic_mae_finetuned.pth",
                                    map_location=device, weights_only=True))
    model.eval()

    captured_data = {'attention': [], 'embeddings': []}

    def attn_hook(module, input, output):
        # output[1] contains the [Batch, Heads, SeqLen, SeqLen] attention matrix
        captured_data['attention'] = output[1].detach().cpu().numpy()

    def embed_hook(module, input, output):
        # output contains the [Batch, SeqLen, Dim] final token embeddings
        captured_data['embeddings'] = output.detach().cpu().numpy()

    # Target the final layer of the Transformer
    last_layer = model.transformer.layers[-1]

    # Patch PyTorch to return the attention weights
    original_forward = last_layer.self_attn.forward
    def forward_with_weights(*args, **kwargs):
        kwargs['need_weights'] = True
        kwargs['average_attn_weights'] = False
        return original_forward(*args, **kwargs)

    last_layer.self_attn.forward = forward_with_weights

    h1 = last_layer.self_attn.register_forward_hook(attn_hook)
    h2 = model.transformer.register_forward_hook(embed_hook)

    with torch.no_grad():
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
            _ = model(x_num, x_cat)

    h1.remove()
    h2.remove()

    feature_labels = ['CLS'] + config.NUM_FEATURES + config.CAT_FEATURES

    attn_A_aggregate = captured_data['attention'][0].mean(axis=0)[1:, 1:]
    attn_B_aggregate = captured_data['attention'][1].mean(axis=0)[1:, 1:]


    return attn_A_aggregate, attn_B_aggregate, feature_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', help='Directory containing traffic_preprocessor.pkl and traffic_mae_finetuned.pth')
    parser.add_argument('--checkpoint', help='Alternative explicit travel-time checkpoint')
    parser.add_argument('--preprocessor', help='Alternative explicit fitted preprocessor')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not args.model_dir and not (args.checkpoint and args.preprocessor):
        parser.error('Provide --model-dir or both --checkpoint and --preprocessor')
    output = new_output(args.output)
    for i, scenario in enumerate(('School Zone', 'Truck-Heavy Uphill', 'High Sinuosity')):
        base, changed = get_scenario_data(scenario)
        baseline_attention, scenario_attention, labels = generate_contextual_analysis(
            result_folder=args.model_dir or 'record', record_A=base, record_B=changed,
            scenario_name=scenario, checkpoint=args.checkpoint, preprocessor_path=args.preprocessor)
        np.savez_compressed(output / ('scenario_' + str(i) + '.npz'),
            baseline_attention=baseline_attention, scenario_attention=scenario_attention,
            feature_names=np.asarray(labels[1:]), scenario=scenario)


if __name__ == '__main__':
    main()
