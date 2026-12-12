# Transformers

A PyTorch implementation of Transformer models, including an English-to-Hindi
translation training pipeline and a variant with Rotary Positional Embeddings
(RoPE).

## Features

- Encoder-decoder Transformer with configurable model and training parameters.
- English-to-Hindi training data loaded from the Hugging Face
  `cfilt/iitb-english-hindi` dataset.
- Tokenizer files for English and Hindi are included in the repository.
- Uses CUDA when available and otherwise runs on CPU.

## Requirements

- Python 3.9 or newer
- PyTorch (install a build suitable for your operating system and hardware)

Install the Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirement.txt
```

For GPU training, install the PyTorch build that matches your CUDA setup. See
the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Train

The default settings are in `config.py`. Before training, set `root_dir` there
to a writable directory for model checkpoints. Then run:

```powershell
python training.py
```

The training script downloads the dataset if needed, uses up to 10,000
English-Hindi examples, and saves checkpoints under the configured model
directory. It also prints sample translations from the validation split.

## Project files

- `transformer.py` — encoder-decoder Transformer model.
- `transformer_with_RoPE.py` — Transformer variant with Rotary Positional
  Embeddings.
- `dataset.py` — bilingual dataset and attention-mask helpers.
- `training.py` — tokenizer, dataset loading, training, and validation.
- `config.py` — model, training, and checkpoint settings.
- `tokenizers_en.json`, `tokenizers_hi.json` — English and Hindi tokenizers.
