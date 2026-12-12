import torch
import torch.nn as nn
import math

class InputEmbedding(nn.Module):
    """
    InputEmbedding class is a PyTorch module that creates an embedding layer for input tokens.
    It takes the size of the vocabulary and the dimension of the model as input parameters.
    The forward method takes a tensor of token indices and returns their corresponding embeddings, scaled by the square root of the model dimension.
    """

    def __init__(self, vocab_size: int,  d_model: int):
        super(InputEmbedding, self).__init__()
        self.d_model= d_model
        self.vocab_size = vocab_size
        
        # This takes a number and returns a vector of size d_model corresponding to that number (word index)
        self.embedding = nn.Embedding(vocab_size, d_model) 


    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)

 
class PositionalEncoding(nn.Module):
    """
    PositionalEncoding class is a PyTorch module that adds positional information to the input embeddings.
    It takes the dimension of the model, the maximum sequence length, and a dropout rate as
    input parameters. The forward method takes a tensor of embeddings and adds the positional encodings to them, returning the result after applying dropout.
    """

    def __init__(self, d_model : int, seq_len: int, dropout: float)-> None:

        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)

        # creating a matrix of shape(seq_len, d_model) to hold the positional encodings
        # PE(pos, 2i) = sin(pos / 10000^(2i/d_model)) and PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

        pe = torch.zeros(seq_len, d_model)

        positions = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)  # shape (seq_len, 1)
        div_term =  torch.exp(torch.arange(0 , d_model, 2).float()* (-math.log(10000.0)/d_model)) #shape (d_model/2,)


        pe[:, 0::2] = torch.sin(positions * div_term)  # apply sin to even indices in the array
        pe[:, 1::2] = torch.cos(positions * div_term)  # apply cos to odd indices in the array

        # Adding a batch dimension to the positional encoding matrix so that it can be added to the input embeddings
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + (self.pe[:, :x.size(1), :]).requires_grad_(False)
        return self.dropout(x)


class RoPE(nn.Module):

    def __init__(self, seq_len: int, head_dim:int, theta: float = 10000.0, device: str = 'cpu'):
        super().__init__()

        assert head_dim % 2 == 0, "head_dim must be even for RoPE"

        self.seq_len = seq_len
        self.device = device
        self.theta = theta
        self.head_dim = head_dim

        theta_num = torch.arange(0, head_dim, 2).float()
        inv_freq = 1.0 / (theta ** (theta_num / head_dim)).to(device)

        m = torch.arange(seq_len, device=device).float()

        # shape (Head_dim/2) -> (seq_len, head_dim/2)
        frequency_matrix = torch.outer(m, inv_freq).float() # shape (seq_len, head_dim/2)

        frequency_complex = torch.polar(torch.ones_like(frequency_matrix), frequency_matrix) # shape (seq_len, head_dim/2)

        self.register_buffer('frequency_complex', frequency_complex, persistent=False)  # shape (seq_len, head_dim/2)
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x):


        # x shape: (Batch, num_heads, seq_len, head_dim)
        batch_size, num_heads, seq_len, head_dim = x.shape

        if head_dim != self.head_dim:
            raise ValueError(f"Expected head_dim {self.head_dim}, but got {head_dim}")

        if seq_len > self.seq_len:
            raise ValueError(f"Input sequence length {seq_len} exceeds maximum sequence length {self.seq_len}")
        
        # Split the last dimension into two halves for complex multiplication
        # shape: (Batch, num_heads, seq_len, head_dim/2)
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))  

        # (seq_len, head_dim/2) -> (1, 1, seq_len, head_dim/2)
        frequency_complex = self.frequency_complex[:seq_len].unsqueeze(0).unsqueeze(0)  

        # shape: (Batch, num_heads, seq_len, head_dim/2)
        x_rotated = x_complex * frequency_complex  

        # Convert  back to real representation
        x_out = torch.view_as_real(x_rotated).reshape(batch_size, num_heads, seq_len, head_dim)  # shape: (Batch, num_heads, seq_len, head_dim)
        x_out = x_out.reshape(*x.shape)
        return x_out.type_as(x) # Ensure the output has the same dtype as the input    




class LayerNormalization(nn.Module):
    def __init__(self, d_model: int = 512, eps=1e-6):
        super(LayerNormalization, self).__init__()
        self.d_model = d_model
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(1)) # bias term

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return self.alpha * (x - mean) / (std + self.eps) + self.beta


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff) 
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)


    def forward(self, x):
        #(Batch, no_token, d_model) -> (Batch, no_token, d_ff) -> (Batch, no_token, d_model)
        x = self.linear1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x
    

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1, rope: RoPE = None):
        super().__init__()
        self.d_model= d_model
        self.num_heads = num_heads
        self.rope = rope

        if(d_model % num_heads != 0):
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model) # query matrix
        self.w_k = nn.Linear(d_model, d_model) # key matrix 
        self.w_v = nn.Linear(d_model, d_model) # value matrix

        self.w_o = nn.Linear(d_model, d_model) # output projection matrix
        self.dropout = nn.Dropout(dropout)



    @staticmethod
    def attention(query, key, value, mask=None, dropout=None):
        attention_scores = (query @ key.transpose(-2,-1)) / math.sqrt(query.size(-1)) 
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, float('-inf'))
        attention_scores  = torch.softmax(attention_scores, dim = -1)

        if dropout is not None:
            attention_scores = dropout(attention_scores)

        return (attention_scores @ value) , attention_scores
    
        
    def forward(self, q, k, v, mask= None):

        query = self.w_q(q) # (Batch, no_token, d_model)
        key = self.w_k(k)     # (Batch, no_token, d_model)
        value = self.w_v(v) # (Batch, no_token, d_model)

        # (batch, no_token, d_model) --> (batch, no_token, num_heads, d_k) --> (batch, num_heads, no_token, d_k)

        query = query.view(query.shape[0], query.shape[1], self.num_heads, self.d_k).transpose(1,2) # (Batch, num_heads, no_token, d_k)
        key = key.view(key.shape[0], key.shape[1], self.num_heads, self.d_k).transpose(1,2) # (Batch, num_heads, no_token, d_k)
        value = value.view(value.shape[0], value.shape[1], self.num_heads, self.d_k).transpose(1,2) # (Batch, num_heads, no_token, d_k) 

        # Apply RoPE to the query and key tensors
        if self.rope is not None:
            query = self.rope(query) # (Batch, num_heads, no_token, d_k)
            key = self.rope(key) # (Batch, num_heads, no_token, d_k)

        x,  self.attention_scores = MultiHeadAttention.attention(query, key, value, mask, self.dropout) # (Batch, num_heads, no_token, d_k )

        # (Batch, num_heads, no_tokens, d_k) --> (Batch, no_tokens, num_heads, d_k) --> (Batch, no_tokens, d_model)

        # x = x.transpose(1,2).contiguous().view(x.shape[0], x.shape[2] , self.d_model) # (Batch, no_token, d_model)
        x = x.transpose(1,2).contiguous()
        x = x.view(x.shape[0], x.shape[1], self.d_model) # (Batch, no_token, d_model)

        output = self.w_o(x) # (Batch, no_token, d_model)
        return output
    

class ResidualConnection(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization()  # Assuming d_model is 512, you can change it as needed


    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class EncoderBlock(nn.Module):
    def __init__(self, self_attention_block: MultiHeadAttention, feed_forward_block: FeedForward, dropout: float) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connection1 = nn.ModuleList([ResidualConnection(dropout) for _ in range(2)])  # Two residual connections


    def forward(self, x, src_mask):
        x = self.residual_connection1[0](x, lambda x: self.self_attention_block(x, x, x, src_mask))
        x = self.residual_connection1[1](x, self.feed_forward_block)
        return x


class Encoder(nn.Module):
    def __init__(self, layers : nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()  # Assuming d_model is 512, you can change it as needed

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x , src_mask)
        return self.norm(x)
    


class DecoderBlock(nn.Module):
    def __init__(self, self_attention_block: MultiHeadAttention, cross_attention_block: MultiHeadAttention, feed_forward_block: FeedForward, dropout: float) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connection = nn.ModuleList([ResidualConnection(dropout) for _ in range(3)])  # Three residual connections 
        self.dropout = nn.Dropout(dropout)

    def forward(self, x , encoder_output , src_mask , tgt_mask):
        x = self.residual_connection[0](x, lambda x: self.self_attention_block(x, x, x, tgt_mask))
        x = self.residual_connection[1](x, lambda x: self.cross_attention_block(x, encoder_output, encoder_output, src_mask))
        x = self.residual_connection[2](x, self.feed_forward_block)
        return x


class Decoder(nn.Module):

    def __init__(self, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()

    def forward(self, x, encoder_output, src_mask ,tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)


class ProjectionLayer(nn.Module):

    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.linear = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        return torch.log_softmax(self.linear(x), dim=-1)


class Transformer(nn.Module):

    def __init__(self, encoder: Encoder, decoder: Decoder, src_embed: InputEmbedding, tgt_embed: InputEmbedding, projection_layer: ProjectionLayer):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.projection_layer = projection_layer

    def encode(self, src, src_mask):
        src = self.src_embed(src)
        # src = self.src_pos(src) Using RoPE
        return self.encoder(src, src_mask)

    def decode(self, encoder_output, src_mask, tgt, tgt_mask):
        tgt = self.tgt_embed(tgt)
        # tgt = self.tgt_pos(tgt) Using RoPE
        return self.decoder(tgt, encoder_output, src_mask, tgt_mask)

    def project(self, x):
        return self.projection_layer(x)

def build_transformer(src_vocab_size: int, tgt_vocab_size: int, src_seq_length: int, tgt_seq_length: int, d_model: int, N: int =6, num_heads: int = 8, d_ff: int = 2048, dropout: float = 0.1) -> Transformer:
    src_embed = InputEmbedding(src_vocab_size, d_model)
    tgt_embed = InputEmbedding(tgt_vocab_size, d_model)
    # src_pos = PositionalEncoding(d_model, src_seq_length, dropout)
    # tgt_pos = PositionalEncoding(d_model, tgt_seq_length, dropout)
    rope = RoPE(seq_len=max(src_seq_length, tgt_seq_length), head_dim=d_model // num_heads)
    encoder_blocks = []
    for _ in range(N):
        self_attention_block = MultiHeadAttention(d_model, num_heads, dropout, rope)
        feed_forward_block = FeedForward(d_model, d_ff, dropout)
        encoder_block = EncoderBlock(self_attention_block, feed_forward_block, dropout)
        encoder_blocks.append(encoder_block)

    decoder_blocks = []
    for _ in range(N):
        self_attention_block = MultiHeadAttention(d_model, num_heads, dropout, rope)
        cross_attention_block = MultiHeadAttention( d_model, num_heads, dropout, rope=None)
        feed_forward_block = FeedForward(d_model, d_ff, dropout)
        decoder_block = DecoderBlock(self_attention_block, cross_attention_block, feed_forward_block, dropout)
        decoder_blocks.append(decoder_block)

    # optional: you can use nn.ModuleList to hold the encoder and decoder blocks
    # encoder_layers = nn.ModuleList([EncoderBlock(self_attention_block, feed_forward_block, dropout) for _ in range(N)])
    # decoder_layers = nn.ModuleList([DecoderBlock(self_attention_block, cross_attention_block, feed_forward_block, dropout) for _ in range(N)])

    encoder = Encoder(nn.ModuleList(encoder_blocks))
    decoder = Decoder(nn.ModuleList(decoder_blocks))

    projection_layer = ProjectionLayer(d_model, tgt_vocab_size)

    transformer = Transformer(encoder, decoder, src_embed, tgt_embed, projection_layer)

    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer