import torch
import torch.nn as nn
from torch.utils.data import Dataset


class BilingualDataset(Dataset):

    def __init__(self, ds, tokenizer_src, tokenizer_tgt, src_lang, tgt_lang, seq_len):
        super().__init__()

        self.ds = ds
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.seq_len = seq_len

        sos_id = tokenizer_src.token_to_id("<SOS>")
        eos_id = tokenizer_src.token_to_id("<EOS>")
        pad_id = tokenizer_src.token_to_id("<PAD>")
        tgt_sos_id = tokenizer_tgt.token_to_id("<SOS>")
        tgt_eos_id = tokenizer_tgt.token_to_id("<EOS>")
        tgt_pad_id = tokenizer_tgt.token_to_id("<PAD>")
        if None in (sos_id, eos_id, pad_id, tgt_sos_id, tgt_eos_id, tgt_pad_id):
            raise ValueError("Source tokenizer is missing a required special token")

        self.sos_token = torch.tensor([sos_id], dtype=torch.int64)
        self.eos_token = torch.tensor([eos_id], dtype=torch.int64)
        self.pad_token = pad_id
        self.tgt_sos_token = torch.tensor([tgt_sos_id], dtype=torch.int64)
        self.tgt_eos_token = torch.tensor([tgt_eos_id], dtype=torch.int64)
        self.tgt_pad_token = tgt_pad_id
        
        
    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        src_target_pair = self.ds[idx]
        src_text = src_target_pair['translation'][self.src_lang]
        tgt_text = src_target_pair['translation'][self.tgt_lang]

        enc_input_token = self.tokenizer_src.encode(src_text).ids
        dec_input_token = self.tokenizer_tgt.encode(tgt_text).ids

        enc_num_padding_tokens = self.seq_len - len(enc_input_token) - 2
        dec_num_padding_tokens = self.seq_len - len(dec_input_token) - 1

        if enc_num_padding_tokens < 0 or dec_num_padding_tokens < 0:
            raise ValueError("Sequence length is too short for the given text")

        encoder_input = torch.cat([
            self.sos_token,
            torch.tensor(enc_input_token, dtype = torch.int64),
            self.eos_token,
            torch.full((enc_num_padding_tokens,), self.pad_token, dtype=torch.int64)
        ])

        # Add SOS to the decoder input
        decoder_input = torch.cat(
            [
                self.tgt_sos_token,
                torch.tensor(dec_input_token, dtype = torch.int64),
                torch.full((dec_num_padding_tokens,), self.tgt_pad_token, dtype=torch.int64)

            ]
        )

        # Decoder input should be the target text without the SOS toke
        label = torch.cat(
            [
                torch.tensor(dec_input_token, dtype= torch.int64),
                self.tgt_eos_token,
                torch.full((dec_num_padding_tokens,), self.tgt_pad_token, dtype=torch.int64)
            ]
        )

        assert encoder_input.size(0) == self.seq_len
        assert decoder_input.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        return {
            "encoder_input" : encoder_input, #(seq_len)
            "decoder_input" : decoder_input, #(seq_len)
            "encoder_mask" : (encoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int(), 
            "decoder_mask" : (decoder_input != self.tgt_pad_token).unsqueeze(0).unsqueeze(0).int() & causal_mask(decoder_input.size(0)) ,
            "label" : label,
            "src_text" : src_text,
            "tgt_text" : tgt_text,
        }


def causal_mask(size):
    mask = torch.triu(torch.ones(1, size, size), diagonal =1 ).type(torch.int)
    return mask == 0