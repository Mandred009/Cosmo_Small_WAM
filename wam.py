# World-action model (WAM): copied from wm_model.py; jointly predicts the next frame, next
# proprioceptive state and a chunk of future actions.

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

class WAMDiT(nn.Module):
    """World-action model: one DiT that jointly denoises the next frame latent, the next
    proprioceptive state and a chunk of future actions.

    Observations (frame + next state) and actions have separate diffusion timesteps, so
    the same network acts as a world model (actions clean, t_act=0), a policy
    (observations fully noised) or a joint frame+action generator (shared timestep).
    Tokens: 64 frame patches + `action_chunk` action tokens + 1 proprio token.
    """
    def __init__(self, d_model:int, heads:int, seq_len:int, dropout:float, no_dit_blocks:int, in_channels_z:int,
                 patch_size:int, num_timesteps:int, num_labels:int, no_actions:int, obs_len:int, history_len:int,
                 time_embedding:str='sinusoidal', history_noise:bool=False, action_chunk:int=8, text_dim:int=0,
                 history_encoder:str='conv', frame_chunk:int=1):
        super().__init__()
        self.pe = PositionEncoding(d_model, seq_len)
        if time_embedding == 'learned':
            self.time_embedding = nn.Embedding(num_timesteps, d_model)
            self.action_time_embedding = nn.Embedding(num_timesteps, d_model)
        elif time_embedding == 'sinusoidal':
            self.time_embedding = SinusoidalTimeEmbedding(d_model)
            self.action_time_embedding = SinusoidalTimeEmbedding(d_model)
        else:
            raise ValueError(f'Unknown time_embedding: {time_embedding}')
        # Task conditioning: an ID lookup, or (text_dim > 0) a projection of a frozen
        # language-model embedding of the instruction, so unseen tasks can be described.
        if text_dim > 0:
            self.text_projection = nn.Sequential(nn.Linear(text_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        else:
            self.label_embedding = nn.Embedding(num_labels, d_model)
        # History: 'conv' compresses all K frames to one C-channel map with 1x1 convs;
        # 'stack' feeds all K frames' channels straight into the patch embedding.
        self.stack_history = history_encoder == 'stack'
        history_channels = history_len*in_channels_z if self.stack_history else in_channels_z
        # frame_chunk F > 1: the next F frames are generated jointly, stacked as channels
        # (same 64 tokens), with one next-state token per frame.
        self.frame_chunk = frame_chunk
        self.patch_embedding = PatchEmbedding(frame_chunk*in_channels_z + history_channels, d_model, patch_size)

        # Noisy action chunk and noisy next state enter as extra tokens.
        self.action_chunk = action_chunk
        self.action_in = nn.Linear(no_actions, d_model)
        self.action_pos = nn.Parameter(torch.randn(1, action_chunk, d_model) * 0.02)
        self.proprio_in = nn.Linear(obs_len, d_model)
        self.proprio_pos = nn.Parameter(torch.randn(1, frame_chunk, d_model) * 0.02)

        self.Dit_backbone = nn.ModuleList([
            DiT_Block(d_model, heads, seq_len, dropout)
            for _ in range(no_dit_blocks)
        ])

        self.layer_norm = nn.LayerNorm(d_model)
        self.out_layer = nn.Linear(
            d_model, patch_size * patch_size * frame_chunk * in_channels_z
        )
        self.action_out = nn.Linear(d_model, no_actions)
        self.proprio_out = nn.Linear(d_model, obs_len)

        # Past actions (the history_len - 1 actions between history frames) condition the blocks.
        self.past_action_encoder = nn.Sequential(
            nn.Linear(max(1, history_len - 1)*no_actions, d_model),
            nn.SiLU(),
            nn.Linear(d_model,d_model)
        )
        # Network to encode the current proprioception to Dit space
        self.proprio_encoder = nn.Sequential(
            nn.Linear(obs_len, d_model),
            nn.SiLU(),
            nn.Linear(d_model,d_model)
        )

        if not self.stack_history:
            self.history_encoder = HistoryEncoder(history_len,in_channels_z)
        # Noise level added to the history (noise augmentation), embedded like a timestep.
        self.history_noise_embedding = SinusoidalTimeEmbedding(d_model) if history_noise else None

    def forward(self, z, a, o_next, t_obs, t_act, l, h, a_past, o, hn=None):
        """l: task IDs [B], or instruction embeddings [B,text_dim] when text_dim > 0.
        z: noisy next frame [B,C,H,W]; a: noisy action chunk [B,chunk,A]; o_next: noisy
        next state [B,obs]; h: history latents [B,K,C,H,W]; a_past: [B,K-1,A]; o: current state.
        Returns predictions for (frame, actions, next state) in the same shapes."""
        B, C, H, W = z.shape
        p = self.patch_embedding.proj.kernel_size[0]
        assert H % p == 0 and W % p == 0, 'Latent dimensions must be divisible by patch size'
        hist = h.flatten(1, 2) if self.stack_history else self.history_encoder(h)  # [B,K,C,H,W] -> [B,K*C,H,W]
        frame_tokens = self.pe(self.patch_embedding(torch.cat([z,hist], dim=1)))
        action_tokens = self.action_in(a) + self.action_pos
        states = o_next if o_next.dim() == 3 else o_next[:, None]  # [B, F, obs]
        proprio_tokens = self.proprio_in(states) + self.proprio_pos
        n_frame = frame_tokens.shape[1]
        x = torch.cat([frame_tokens, action_tokens, proprio_tokens], dim=1)

        task = self.text_projection(l) if hasattr(self, 'text_projection') else self.label_embedding(l)
        cond = (self.time_embedding(t_obs) + self.action_time_embedding(t_act) + task
                + self.past_action_encoder(a_past.flatten(1)) + self.proprio_encoder(o))
        if self.history_noise_embedding is not None:
            level = hn if hn is not None else torch.zeros(B, device=z.device)
            cond = cond + self.history_noise_embedding(level * 1000)

        for block in self.Dit_backbone:
            x = block(x, cond)

        x = self.layer_norm(x)
        out = self.out_layer(x[:, :n_frame])
        # Restore patch tokens to the original latent grid: [B, C, H, W].
        out = out.reshape(B, H // p, W // p, p, p, C)
        out = out.permute(0, 5, 1, 3, 2, 4).contiguous()
        out = out.reshape(B, C, H, W)

        actions = self.action_out(x[:, n_frame:n_frame + self.action_chunk])
        proprio = self.proprio_out(x[:, -self.frame_chunk:]).reshape(o_next.shape)
        return out, actions, proprio


def v_to_x0_eps(x_t, v, alpha_bar):
    """Convert a v-prediction to (clean sample, noise); alpha_bar broadcasts against x_t."""
    a, s = alpha_bar.sqrt(), (1 - alpha_bar).sqrt()
    return a * x_t - s * v, s * x_t + a * v


@torch.no_grad()
def wam_sample(model, frame_shape, action_shape, proprio_dim, alpha_bars, steps, mode, l, h, a_past, o,
               hn=None, actions=None, generator=None):
    """Deterministic DDIM over the modalities the mode generates (v-prediction).

    mode 'world':  actions given (clean, t_act=0); generate next frame + next state.
    mode 'policy': observations held at maximum noise; generate the action chunk.
    mode 'joint':  generate frame, next state and actions together.
    frame_shape is one frame [B,C,H,W]; with frame_chunk F the frame output is [B,F*C,H,W]
    and the next state [B,F,obs]. Returns (frame, actions, next_state); unused outputs are None.
    """
    device = alpha_bars.device
    B, T = frame_shape[0], len(alpha_bars)
    timesteps = torch.linspace(T - 1, 0, steps, device=device).round().long()
    randn = lambda shape: torch.randn(shape, device=device, generator=generator)
    F = model.frame_chunk
    z = randn((B, F * frame_shape[1], *frame_shape[2:]))
    o_next = randn((B, F, proprio_dim) if F > 1 else (B, proprio_dim))
    a = actions.clone() if mode == 'world' else randn(action_shape)
    obs_fixed_t = torch.full((B,), T - 1, device=device, dtype=torch.long)
    clean_t = torch.zeros(B, device=device, dtype=torch.long)
    for i, t in enumerate(timesteps):
        tb = t.expand(B)
        t_obs = obs_fixed_t if mode == 'policy' else tb
        t_act = clean_t if mode == 'world' else tb
        v_z, v_a, v_o = model(z, a, o_next, t_obs, t_act, l, h, a_past, o, hn)
        ab = alpha_bars[t]
        ab_prev = alpha_bars[timesteps[i + 1]] if i + 1 < steps else torch.ones((), device=device)
        step = lambda x, v: (lambda x0, eps: ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps)(*v_to_x0_eps(x, v, ab))
        if mode != 'policy':
            z, o_next = step(z, v_z), step(o_next, v_o)
        if mode != 'world':
            a = step(a, v_a)
    return (None if mode == 'policy' else z, None if mode == 'world' else a,
            None if mode == 'policy' else o_next)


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


