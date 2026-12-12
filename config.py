import os

def get_config():
    return {
        "seed": 42,
        "batch_size": 16,
        "num_epochs": 20,
        "lr": 1e-4,
        "seq_len": 128,
        "d_model": 512,
        "num_heads": 8,
        "d_ff": 2048,
        "dropout": 0.1,
        "checkpoint_interval": 500,
        "lang_src": "en",
        "lang_tgt": "hi",
        "model_folder": "weights",
        "model_basename": "tmodel_",
        "preload": None,  # Set to epoch number to preload model weights (e.g., 5 for tmodel_005.pt)
        "tokenizer_file": "tokenizers_{0}.json",
        "experiment_name": "runs/transformer_experiment"
    }

# Change this to r"F:\Transformer" if you prefer the F: drive.
root_dir = r"D:\Transformer"

def get_weights_file_path(config, epoch):
    model_folder = config['model_folder']
    model_basename = config['model_basename']
    model_filename = f"{model_basename}{epoch}.pt"  # Epoch number with leading zeros (e.g., 001, 002, ...)
    weights_dir = os.path.join(root_dir, model_folder)
    os.makedirs(weights_dir, exist_ok=True)
    return os.path.join(weights_dir, model_filename)