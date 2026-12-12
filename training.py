from json import decoder

import torch
import torch.nn as nn
import random
import numpy as np
from torch.utils.data import DataLoader, random_split
import warnings

from config import get_weights_file_path, get_config

from dataset import BilingualDataset, causal_mask
from transformer import build_transformer

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm

from pathlib import Path

def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):
    sos_idx = tokenizer_tgt.token_to_id('<SOS>')
    eos_idx = tokenizer_tgt.token_to_id('<EOS>')

    # Precompute the encoder output and reuse it for every token we get from the decoder
    encoder_output = model.encode(source, source_mask)
    decoder_input = torch.empty(1,1).fill_(sos_idx).type_as(source).to(device)

    while True:
        if decoder_input.size(1) >= max_len:
            break

        #build a maskt for the target sequence
        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)

        #calculate the decoder output
        decoder_output = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
        proj_output = model.project(decoder_output[:, -1])

        #get the next token by taking the argmax of the projected output
        _, next_token = torch.max(proj_output, dim=-1)
        decoder_input = torch.cat([decoder_input, torch.empty(1,1).type_as(source).fill_(next_token.item()).to(device)], dim=1)

        if next_token.item() == eos_idx:
            break


    return decoder_input.squeeze(0)



def validation(model, validation_ds, tokenizer_src, tokenizer_tgt, max_len, device, print_msg, global_state, writer, num_examples=2):
    model.eval()

    count = 0 

    source_texts = []
    expected_text = []
    predicted_text = []

    console_width = 80

    with torch.no_grad():
        for batch in validation_ds:
            encoder_input = batch['encoder_input'].to(device, non_blocking=True)
            
            encoder_mask = batch['encoder_mask'].to(device, non_blocking=True)
            

            assert encoder_input.size(0) == 1 , "Validation batch size must be 1 for evaluation"

            model_output = greedy_decode(model, encoder_input, encoder_mask, tokenizer_src, tokenizer_tgt, max_len, device=device)
            source_text = batch['src_text'][0]
            target_text = batch['tgt_text'][0]
            model_output_text = tokenizer_tgt.decode(model_output.detach().cpu().tolist())


            # Will be useful for calculating BLEU score later
            # source_texts.append(source_text)
            # expected_text.append(target_text)
            # predicted_text.append(model_output_text)

            print_msg("-"*console_width)
            print_msg(f"Source: {source_text}")
            print_msg(f"Expected: {target_text}")
            print_msg(f"Predicted: {model_output_text}")

            count += 1
            if count >= num_examples:
                break



def save_checkpoint(filename, model, optimizer, scaler, epoch, batch_in_epoch, global_step, epoch_complete, device):
    checkpoint_path = Path(filename)
    temporary_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
    state = {
        'epoch': epoch,
        'batch_in_epoch': batch_in_epoch,
        'epoch_complete': epoch_complete,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
        'global_step': global_step,
        'torch_rng_state': torch.get_rng_state(),
    }
    if device.type == "cuda":
        state['cuda_rng_state'] = torch.cuda.get_rng_state_all()

    torch.save(state, temporary_path)
    temporary_path.replace(checkpoint_path)


def get_all_sentence(ds, lang):
    for item in ds:
        yield item['translation'][lang]


def get_or_build_tokenizer(config, ds, lang):
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(WordLevel(unk_token='<UNK>'))

        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=["<SOS>", "<EOS>", "<PAD>", "<UNK>"], min_frequency=2)
        tokenizer.train_from_iterator(get_all_sentence(ds, lang), trainer=trainer)
        tokenizer.save(str(tokenizer_path))

    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer


def get_ds(config):
    ds_raw = load_dataset("cfilt/iitb-english-hindi", split="train")

    ds_raw = ds_raw.select(range(min(10000, len(ds_raw))))  # Limit to first 10,000 samples
    tokenizer_src = get_or_build_tokenizer(config, ds_raw, config['lang_src'])
    tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, config['lang_tgt'])

    train_ds_size = int(0.9 * len(ds_raw))
    val_ds_size = len(ds_raw) - train_ds_size
    split_generator = torch.Generator().manual_seed(config['seed'])
    train_ds_raw, val_ds_raw = random_split(
        ds_raw, [train_ds_size, val_ds_size], generator=split_generator
    )

    train_ds = BilingualDataset(train_ds_raw, tokenizer_src, tokenizer_tgt, config['lang_src'], config['lang_tgt'], config['seq_len'])
    val_ds = BilingualDataset(val_ds_raw, tokenizer_src, tokenizer_tgt, config['lang_src'], config['lang_tgt'], config['seq_len'])

    train_dataloader = DataLoader(
        train_ds,
        batch_size=config['batch_size'],
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(config['seed']),
        num_workers=4
    )
    val_dataloader = DataLoader(
        val_ds,
        batch_size=1,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(config['seed'] + 1),
    )

    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt


def get_model(config, vocab_src_size, vocab_tgt_size):
    model = build_transformer(
        vocab_src_size,
        vocab_tgt_size,
        config['seq_len'],
        config['seq_len'],
        config['d_model'],
        num_heads=config['num_heads'],
        d_ff=config['d_ff'],
        dropout=config['dropout'],
    )
    return model


def train_model(config):
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    use_amp = device.type == "cuda"

    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)

    train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt = get_ds(config)
    model = get_model(config, tokenizer_src.get_vocab_size(), tokenizer_tgt.get_vocab_size()).to(device)

    writer = SummaryWriter(config['experiment_name'])
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], eps=1e-9)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    initial_epoch = 0
    global_step = 0
    resume_batch = 0
    rng_state = None

    if config['preload']:
        if config['preload'] == "latest":
            model_filename = get_weights_file_path(config, "latest")
        else:
            model_filename = get_weights_file_path(config, f"{int(config['preload']):03d}")
        print(f'Preloading model {model_filename}')
        state = torch.load(model_filename, map_location=device)
        model.load_state_dict(state['model_state_dict'])
        if 'optimizer_state_dict' in state:
            optimizer.load_state_dict(state['optimizer_state_dict'])
        if 'scaler_state_dict' in state:
            scaler.load_state_dict(state['scaler_state_dict'])
        epoch_complete = state.get('epoch_complete', True)
        initial_epoch = state['epoch'] + int(epoch_complete)
        resume_batch = state.get('batch_in_epoch', 0) if not epoch_complete else 0
        global_step = state['global_step']
        rng_state = state

    loss_fn = nn.CrossEntropyLoss(
        ignore_index=tokenizer_tgt.token_to_id('<PAD>'),
        label_smoothing=0.1,
    )

    for epoch in range(initial_epoch, config['num_epochs']):
        train_dataloader.generator.manual_seed(config['seed'] + epoch)
        
        batch_iterator = tqdm(train_dataloader, desc=f"Training Epoch {epoch + 1}")
        for batch_index, batch in enumerate(batch_iterator):
            model.train()

            if batch_index < resume_batch:
                continue
            if rng_state is not None:
                torch.set_rng_state(rng_state['torch_rng_state'].cpu())
                if device.type == "cuda" and 'cuda_rng_state' in rng_state:
                    torch.cuda.set_rng_state_all(rng_state['cuda_rng_state'])
                rng_state = None

            encoder_input = batch['encoder_input'].to(device, non_blocking=True)
            decoder_input = batch['decoder_input'].to(device, non_blocking=True)
            encoder_mask = batch['encoder_mask'].to(device, non_blocking=True)
            decoder_mask = batch['decoder_mask'].to(device, non_blocking=True)
            label = batch['label'].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                encoder_output = model.encode(encoder_input, encoder_mask)
                decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
                proj_output = model.project(decoder_output)
                loss = loss_fn(
                    proj_output.reshape(-1, tokenizer_tgt.get_vocab_size()),
                    label.reshape(-1),
                )

            loss_value = loss.item()
            batch_iterator.set_postfix({"loss": f"{loss_value:6.3f}"})

            writer.add_scalar('train_loss', loss_value, global_step)
            writer.flush()


            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()


            global_step += 1
            # next_batch = batch_index + 1
            # if global_step % config['checkpoint_interval'] == 0:
            #     save_checkpoint(
            #         get_weights_file_path(config, "latest"),
            #         model,
            #         optimizer,
            #         scaler,
            #         epoch,
            #         next_batch,
            #         global_step,
            #         False,
            #         device,
            #     )

        model_filename = get_weights_file_path(config, f'{epoch:03d}')
        torch.save({
            'epoch': epoch,
            'batch_in_epoch': 0,
            'epoch_complete': True,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'global_step': global_step,
            'torch_rng_state': torch.get_rng_state(),
        }, model_filename)

        # save_checkpoint(
        #     get_weights_file_path(config, "latest"),
        #     model,
        #     optimizer,
        #     scaler,
        #     epoch,
        #     len(train_dataloader),
        #     global_step,
        #     True,
        #     device,
        # )
        resume_batch = 0
        print(f"Saved checkpoint to {model_filename}")

        validation(model, val_dataloader, tokenizer_src, tokenizer_tgt, config['seq_len'], device, lambda msg: batch_iterator.write(msg), global_state=global_step, writer=writer)

    writer.close()


if __name__ == "__main__":
    warnings.filterwarnings('ignore')
    config = get_config()
    train_model(config)
