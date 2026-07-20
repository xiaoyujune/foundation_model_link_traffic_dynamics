import torch
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import pandas as pd
from matplotlib.patches import Rectangle
from Training import Config, TrafficMAE, TrafficPreprocessor
import pandas as pd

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



def generate_contextual_analysis(result_folder='record', record_A=None, record_B=None, scenario_name="Scenario"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = Config()
    config.EMBED_DIM = 64
    
    with open(f'{result_folder}/traffic_preprocessor.pkl', 'rb') as f:
        preprocessor = pickle.load(f)
    
    experiment_df = pd.concat([record_A, record_B])
    cat_data, num_data, _ = preprocessor.transform(experiment_df)
    
    x_cat = torch.tensor(cat_data, dtype=torch.long).to(device)
    x_num = torch.tensor(num_data, dtype=torch.float32).to(device)
    
    model = TrafficMAE(len(config.NUM_FEATURES), preprocessor.cat_cardinalities, config).to(device)
    model.load_state_dict(torch.load(f"{result_folder}/traffic_mae_finetuned.pth", map_location=device))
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

if __name__ == "__main__":
    scenarios = ["School Zone",  "Truck-Heavy Uphill", "High Sinuosity"]
    attn_A_aggregate_list = []
    attn_B_aggregate_list = []
    for scenario_name in scenarios:
        print(f"\n\n=== ANALYZING SCENARIO: {scenario_name} ===")
        record_A, record_B, target_feature = get_scenario_data(scenario_name)
        attn_A_aggregate, attn_B_aggregate, feature_labels = generate_contextual_analysis(result_folder='/home/xiaoyu/FD-learning/record', record_A=record_A, record_B=record_B, scenario_name=scenario_name)
        attn_A_aggregate_list.append(attn_A_aggregate)
        attn_B_aggregate_list.append(attn_B_aggregate)

    fig = plt.figure(figsize=(22, 22), dpi=600)
    global_vmin = min([attn.min() for attn in attn_A_aggregate_list + attn_B_aggregate_list])
    global_vmax = max([attn.max() for attn in attn_A_aggregate_list + attn_B_aggregate_list])

    ax1 = plt.subplot(2, 2, 1)
    sns.heatmap(attn_A_aggregate_list[0], cmap='viridis', ax=ax1, 
                xticklabels=feature_labels[1:], yticklabels=feature_labels[1:], linewidths=0.15, linecolor="white")
    ax1.set_title("Base Case (Typical Congestion)", fontsize=24, fontweight='bold')
    ax1.tick_params(axis='x', rotation=90, labelsize=20)
    ax1.tick_params(axis='y', labelsize=20)
    ax1.set_ylabel("Query (The feature attending)", fontsize=22, fontweight='bold')
    ax1.set_xlabel("Key (The feature being attended to) \n  ", fontsize=22, fontweight='bold')

    c1, c2 = 13, 13
    rect = Rectangle(
        (c1, -0.1),                         # start column c1
        width=c2 - c1 + 1,
        height=attn_A_aggregate_list[0].shape[0] + 0.2,  # full height
        fill=False,
        edgecolor='red',
        linewidth=3,
        linestyle='-',
        clip_on=False
    )
    ax1.add_patch(rect)

    for i in range(len(scenarios)):
        ax2 = plt.subplot(2, 2, i+2)
        sns.heatmap(attn_B_aggregate_list[i], cmap='viridis', ax=ax2, 
                    xticklabels=feature_labels[1:], yticklabels=feature_labels[1:], linewidths=0.15, linecolor="white")
        ax2.set_title(f"{scenarios[i]}", fontsize=24, fontweight='bold')
        ax2.tick_params(axis='x', rotation=90, labelsize=20)
        ax2.tick_params(axis='y', labelsize=20)
        ax2.set_ylabel("Query (The feature attending)", fontsize=22, fontweight='bold')
        ax2.set_xlabel("Key (The feature being attended to) \n", fontsize=22, fontweight='bold')
        if scenarios[i] == "School Zone":
            r1, r2 = 19, 19   # row indices (inclusive)
            rect = Rectangle(
                (-0.1, r1),                       
                width=attn_A_aggregate_list[0].shape[1] + 0.2,   
                height=r2 - r1 + 1,              
                fill=False,
                edgecolor='red',
                linewidth=3,
                linestyle='-',
                clip_on=False
            )
            ax2.add_patch(rect)
            c1, c2 = 2, 2
            rect = Rectangle(
                (c1, -0.1),                        
                width=c2 - c1 + 1,
                height=attn_A_aggregate_list[0].shape[0] + 0.2, 
                fill=False,
                edgecolor='red',
                linewidth=3,
                linestyle='-',
                clip_on=False
            )
            ax2.add_patch(rect)

            c1, c2 = 15, 15
            rect = Rectangle(
                (c1, -0.1),                        
                width=c2 - c1 + 1,
                height=attn_A_aggregate_list[0].shape[0] + 0.2,
                fill=False,
                edgecolor='red',
                linewidth=3,
                linestyle='-',
                clip_on=False
            )
            ax2.add_patch(rect)

            c1, c2 = 19, 19
            rect = Rectangle(
                (c1, -0.1),                         
                width=c2 - c1 + 1,
                height=attn_A_aggregate_list[0].shape[0] + 0.2,  
                fill=False,
                edgecolor='red',
                linewidth=3,
                linestyle='-',
                clip_on=False
            )
            ax2.add_patch(rect)

        elif scenarios[i] == "Truck-Heavy Uphill":
            c1, c2 = 0, 9
            rect = Rectangle(
                (c1, -0.1),                         
                width=c2 - c1 + 1,
                height=attn_A_aggregate_list[0].shape[0] + 0.2,  
                fill=False,
                edgecolor='gray',
                linewidth=5,
                linestyle='-',
                clip_on=False
            )
            ax2.add_patch(rect)

            c1, c2 = 6, 6
            rect = Rectangle(
                (c1, -0.1),                         
                width=c2 - c1 + 1,
                height=attn_A_aggregate_list[0].shape[0] + 0.2, 
                fill=False,
                edgecolor='red',
                linewidth=3,
                linestyle='-',
                clip_on=False
            )
            ax2.add_patch(rect)

            c1, c2 = 15, 15
            rect = Rectangle(
                (c1, -0.1),                         
                width=c2 - c1 + 1,
                height=attn_A_aggregate_list[0].shape[0] + 0.2,  
                fill=False,
                edgecolor='red',
                linewidth=3,
                linestyle='-',
                clip_on=False
            )
            ax2.add_patch(rect)

        else:
            r1, r2 = 7, 7   # row indices (inclusive)
            rect = Rectangle(
                (-0.1, r1),                        
                width=attn_A_aggregate_list[0].shape[1] + 0.2,  
                height=r2 - r1 + 1,              
                fill=False,
                edgecolor='red',
                linewidth=3,
                linestyle='-',
                clip_on=False
            )
            ax2.add_patch(rect)

            c1, c2 = 7, 7
            rect = Rectangle(
                (c1, -0.1),                         
                width=c2 - c1 + 1,
                height=attn_A_aggregate_list[0].shape[0] + 0.2, 
                fill=False,
                edgecolor='red',
                linewidth=3,
                linestyle='-',
                clip_on=False
            )
            ax2.add_patch(rect)

            c1, c2 = 15, 15
            rect = Rectangle(
                (c1, -0.1),                       
                width=c2 - c1 + 1,
                height=attn_A_aggregate_list[0].shape[0] + 0.2,  
                fill=False,
                edgecolor='red',
                linewidth=3,
                linestyle='-',
                clip_on=False
            )
            ax2.add_patch(rect)

            c1, c2 = 18, 18
            rect = Rectangle(
                (c1, -0.1),                         
                width=c2 - c1 + 1,
                height=attn_A_aggregate_list[0].shape[0] + 0.2,  
                fill=False,
                edgecolor='red',
                linewidth=3,
                linestyle='-',
                clip_on=False
            )
            ax2.add_patch(rect)

    plt.tight_layout()
    plt.savefig(f'/home/xiaoyu/FD-learning/record/comprehensive_attention_comparison.pdf')

    