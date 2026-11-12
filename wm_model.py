# Similar to dit model but takes in a history of observations and actions to predict the next frame.

import torch
import torch.nn as nn
import math

""" Module to encode the past n frames """
class HistoryEncoder(nn.Module):
    def __init__(self, history_len:int, in_channels_z:int):
        super().__init__()

        self.hist_encoder = nn.Sequential(
            nn.Conv2d(history_len*in_channels_z, max(1, history_len // 2)*in_channels_z, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(max(1, history_len // 2)*in_channels_z, in_channels_z, kernel_size=1)
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B, T * C, H, W)
        x = self.hist_encoder(x)
        return x

class SinusoidalTimeEmbedding(nn.Module):
    """DiT-style timestep embedding: fixed sinusoidal features, then a learned MLP.
    Nearby timesteps get similar features, so they share what they learn."""
    def __init__(self, d_model:int, freq_dim:int=256, max_period:float=10000.0):
        super().__init__()
        half = freq_dim // 2
        self.register_buffer('freqs', torch.exp(-math.log(max_period) * torch.arange(half) / half))
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model)
        )

    def forward(self, t):
        args = t.float()[:, None] * self.freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))

class PatchEmbedding(nn.Module):
    def __init__(self, in_channels:int, d_model:int, patch_size:int=2):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, d_model,kernel_size=patch_size, stride=patch_size)

    def forward(self, z):
        z = self.proj(z)
        z = z.flatten(2).transpose(1,2)
        return z

class PositionEncoding(nn.Module):
    def __init__(self, d_model:int, seq_len:int):
        super().__init__()
        self.pos = torch.zeros(seq_len,d_model)
        # 1. Create a matrix of zeros with shape (max_len, d_model)
        pe = torch.zeros(seq_len, d_model)
        
        # 2. Create a column vector for positions: [0, 1, 2, ..., max_len-1]
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        
        # 3. Compute the exponential term for the denominator using the dimension index 'i'.
        # We only need to step by 2 because each 'i' generates both a sine and a cosine element.
        # This represents the: 10000^(2i/d_model) term
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        
        # 4. Apply sine to even indices (2i) and cosine to odd indices (2i+1)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 5. Add a batch dimension: shape becomes (1, max_len, d_model)
        pe = pe.unsqueeze(0)
        
        # Register as a buffer so it is saved with the model but not trained by the optimizer
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, d_model)
        # We slice the precomputed matrix to match the current sequence length and add it to x
        return x + self.pe[:, :x.size(1)]

class LatentDiT(nn.Module):
    def __init__(self, d_model:int, heads:int, seq_len:int, dropout:float, no_dit_blocks:int, in_channels_z:int, 
                 patch_size:int, num_timesteps:int, num_labels:int, no_actions:int, obs_len:int, history_len:int,
                 time_embedding:str='learned', history_noise:bool=False):
        super().__init__()
        self.pe = PositionEncoding(d_model, seq_len)
        # 'learned' keeps one free row per timestep (exp001-exp004); 'sinusoidal' is DiT's.
        if time_embedding == 'learned':
            self.time_embedding = nn.Embedding(num_timesteps, d_model)
        elif time_embedding == 'sinusoidal':
            self.time_embedding = SinusoidalTimeEmbedding(d_model)
        else:
            raise ValueError(f'Unknown time_embedding: {time_embedding}')
        self.label_embedding = nn.Embedding(num_labels, d_model)
        self.patch_embedding = PatchEmbedding(2*in_channels_z,d_model,patch_size)

        self.Dit_backbone = nn.ModuleList([
            DiT_Block(d_model, heads, seq_len, dropout)
            for _ in range(no_dit_blocks)
        ])

        self.layer_norm = nn.LayerNorm(d_model)
        self.out_layer = nn.Linear(
            d_model, patch_size * patch_size * in_channels_z
        )

        # Network to encode actions to Dit space
        self.action_encoder = nn.Sequential(
            nn.Linear(history_len*no_actions, d_model),
            nn.SiLU(),
            nn.Linear(d_model,d_model)
        )
        # Network to encode proprioception to Dit space
        self.proprio_encoder = nn.Sequential(
            nn.Linear(obs_len, d_model),
            nn.SiLU(),
            nn.Linear(d_model,d_model)
        )

        self.history_encoder = HistoryEncoder(history_len,in_channels_z)
        # Noise level added to the history (noise augmentation), embedded like a timestep.
        self.history_noise_embedding = SinusoidalTimeEmbedding(d_model) if history_noise else None

    def forward(self, z, ts, l, h, a, o, hn=None):
        B, C, H, W = z.shape
        p = self.patch_embedding.proj.kernel_size[0]
        assert H % p == 0 and W % p == 0, 'Latent dimensions must be divisible by patch size'
        hist = self.history_encoder(h)
        z = torch.cat([z,hist], dim=1)
        z = self.pe(self.patch_embedding(z))

        time_step = self.time_embedding(ts)
        label = self.label_embedding(l)
        act = self.action_encoder(a.flatten(1))
        obs = self.proprio_encoder(o)
        cond = time_step+label+act+obs
        if self.history_noise_embedding is not None:
            level = hn if hn is not None else torch.zeros(B, device=z.device)
            cond = cond + self.history_noise_embedding(level * 1000)

        for block in self.Dit_backbone:
            z = block(z, cond)

        z = self.layer_norm(z)
        out = self.out_layer(z)

        # Restore patch tokens to the original latent grid: [B, C, H, W].
        out = out.reshape(B, H // p, W // p, p, p, C)
        out = out.permute(0, 5, 1, 3, 2, 4).contiguous()
        out = out.reshape(B, C, H, W)

        return out

class DiT_Block(nn.Module):
    def __init__(self, d_model:int, heads:int, seq_len:int, dropout:float, name:str=""):
        super().__init__()
        self.MHA = MultiHeadAttention(d_model, heads, seq_len, dropout)

        self.layer_norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.layer_norm2 = nn.LayerNorm(d_model, elementwise_affine=False)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.GELU(),
            nn.Linear(4*d_model, d_model)
        )
        self.cond_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        ) # Gives scale and shift (Y1,B1,A1) and (Y2,B2,A2)

        # AdaLn-zero makes it spit the same output as input initially
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)

    def forward(self, x, cond):
        y1, b1, a1, y2, b2, a2 = [
            v.unsqueeze(1)
            for v in self.cond_mlp(cond).chunk(6, dim=-1)
        ] # Each is [B, 1, D]

        # x is [B, N, D].
        x1 = self.layer_norm1(x)
        # Scale and Shift
        x1 = x1*(1+y1) + b1

        x1 = self.MHA(x1,x1,x1,None)

        # Scale
        x1 = a1 * x1

        x = x + x1

        x2 = self.layer_norm2(x)
        # Scale and Shift
        x2 = x2*(1+y2) + b2

        x2 = self.ffn(x2)

        # Scale
        x2 = a2 * x2

        x = x + x2

        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model:int, heads:int, seq_len:int, dropout:float):
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.seq_len = seq_len
        assert heads > 0 and d_model % heads == 0
        self.d_k = self.d_model//self.heads

        self.W_Q = nn.Linear(self.d_model, self.d_model)
        self.W_K = nn.Linear(self.d_model, self.d_model)
        self.W_V = nn.Linear(self.d_model, self.d_model)
        self.W_O = nn.Linear(self.d_model, self.d_model)

        self.dropout = nn.Dropout(dropout)

    def attention(self,query, key, value, mask):
        attention_scores = (query @ key.transpose(-2,-1))/math.sqrt(self.d_k)
        if mask is not None: # Write the masked values to low value so after softmax they become zero
            attention_scores.masked_fill_(mask==0, torch.finfo(attention_scores.dtype).min)

        attention_scores = attention_scores.softmax(dim=-1)
        attention_scores = attention_scores @ value

        attention_scores = self.dropout(attention_scores)

        return attention_scores

    def forward(self, q, k, v, mask):
        query = self.W_Q(q)
        key = self.W_K(k)
        value = self.W_V(v)

        # Splitting into different heads
        # (batch,seq_len,d_model) -> (batch, seq_len, h, d_k) -> (batch, h, seq_len, d_k)
        query = query.view(query.shape[0],query.shape[1],self.heads, self.d_k).transpose(1,2)
        key = key.view(key.shape[0],key.shape[1],self.heads, self.d_k).transpose(1,2)
        value = value.view(value.shape[0],value.shape[1],self.heads, self.d_k).transpose(1,2)

        x = self.attention(query, key, value, mask)

        # (batch, h, seq_len, d_k) -> (batch, seq_len, h, d_k) -> (batch, seq_len, d_model)
        x = x.transpose(1,2).contiguous().view(x.shape[0], -1, self.d_model)

        x = self.W_O(x)

        return x


