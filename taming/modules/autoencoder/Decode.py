import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from fairseq.modules import TransformerDecoderLayer, TransformerEncoderLayer
import math

# https://github.com/pytorch/examples/blob/master/word_language_model/model.py
class PositionalEncoding(nn.Module):
    r"""Inject some information about the relative or absolute position of the tokens
        in the sequence. The positional encodings have the same dimension as
        the embeddings, so that the two can be summed. Here, we use sine and cosine
        functions of different frequencies.
    .. math::
        \text{PosEncoder}(pos, 2i) = sin(pos/10000^(2i/d_model))
        \text{PosEncoder}(pos, 2i+1) = cos(pos/10000^(2i/d_model))
        \text{where pos is the word position and i is the embed idx)
    Args:
        d_model: the embed dim (required).
        dropout: the dropout value (default=0.1).
        max_len: the max. length of the incoming sequence (default=5000).
    Examples:
        >>> pos_encoder = PositionalEncoding(d_model)
    """

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        r"""Inputs of forward function
        Args:
            x: the sequence fed to the positional encoder model (required).
        Shape:
            x: [sequence length, batch size, embed dim]
            output: [sequence length, batch size, embed dim]
        Examples:
            >>> output = pos_encoder(x)
        """

        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class Namespace:
    def __init__(self, argvs):
        for k, v in argvs.items():
            setattr(self, k, v)

class DTA_Decoder(nn.Module):
    def __init__(self, dim, hidden_dim=512, num_experts=4, top_k=2, dropout=0.1):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.task_spec_dta = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(dim)
        )
        self.attn_vector = nn.Linear(dim, 1)
        self.attn_normlayer = nn.LayerNorm(dim)

        self.gate_network = nn.Linear(dim, num_experts)

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim, dim)
            ) for _ in range(num_experts)
        ])

        self.regressor = nn.Sequential(
            nn.Linear(dim, hidden_dim*2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, return_aux=False):
        # x: [B, T, D]
        x = self.task_spec_dta(x)
        weights = F.softmax(self.attn_vector(x), dim=1)   # [B, T, 1]
        x_pooled = (x * weights).sum(dim=1)               # [B, D]
        x_pooled = self.attn_normlayer(x_pooled) # [B, D]

        # gating: softmax over all experts (stable)
        gate_logits = self.gate_network(x_pooled)         # [B, E]
        gate_probs = F.softmax(gate_logits, dim=1)        # [B, E]

        # top-k selection but use gate_probs
        topk_probs, topk_indices = gate_probs.topk(self.top_k, dim=-1)  # [B, k], [B, k]
        # renormalize
        topk_probs = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-9)

        # expert outputs: [B, E, expert_out_dim]
        expert_outputs = torch.stack([expert(x_pooled) for expert in self.experts], dim=1)

        # gather chosen experts
        gather_idx = topk_indices.unsqueeze(-1).expand(-1, -1, expert_outputs.size(-1))
        chosen = expert_outputs.gather(1, gather_idx)    # [B, k, outdim]

        moe_output = (topk_probs.unsqueeze(-1) * chosen).sum(dim=1)  # [B, outdim]
        affinity_pred = self.regressor(moe_output).squeeze(-1)       # [B]

        if return_aux:
            # importance auxiliary loss
            importance = gate_probs.sum(dim=0) / gate_probs.size(0)  # [E], normalized by batch
            importance_loss = (self.num_experts * (importance ** 2)).sum()
            gate_entropy = - (gate_probs * (gate_probs + 1e-12).log()).sum(dim=1).mean()
            aux = {'importance_loss': importance_loss, 'gate_entropy': gate_entropy,
                   'gate_probs': gate_probs.detach()}
            return affinity_pred, aux

        return affinity_pred

class Mol_decoder(nn.Module):
    def __init__(self, dim: int, num_heads: int, ff_dim: int, num_layers: int, m_class:int, dropout: float):
        super().__init__()
        
        # conditional Layernorm
        self.mid_dim = dim // 6
        self.gamma = nn.Sequential( nn.Linear(1, self.mid_dim),
                                    nn.GELU(),
                                    nn.Linear(self.mid_dim, dim))
        self.beta = nn.Sequential( nn.Linear(1 , self.mid_dim),
                                    nn.GELU(),
                                    nn.Linear(self.mid_dim, dim))
        self.c_norm = nn.LayerNorm(dim, elementwise_affine=False)
        
        self.num_heads = num_heads
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(Namespace({
                'decoder_embed_dim': dim,
                'decoder_attention_heads': num_heads,
                'attention_dropout': dropout,
                'dropout': dropout,
                'decoder_normalize_before': True,
                'decoder_ffn_embed_dim': ff_dim,
                "encoder_embed_dim":dim
            })) for i in range(num_layers)
        ])

        self.word_pred = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, m_class)
        )
        self.pos_info = PositionalEncoding(dim, dropout=dropout,max_len=2048)

    def cond_LN(self, x, dta_score):
        """
        conditional LayerNrom for insect conditional info c ~ value

        Paramt
        """
        c_gamma = self.gamma(dta_score) # b c 
        c_beta = self.beta(dta_score)
        c_gamma = rearrange(c_gamma, 'b c -> b 1 c').contiguous()
        c_beta = rearrange(c_beta, 'b c -> b 1 c').contiguous()
        out = c_gamma * self.c_norm(x) + c_beta  

        return out
         
    def molecule_sampling(self, logits: torch.Tensor, 
                        top_p: float = 0.9, 
                        t: float = 1.0, 
                        top_k: int = 500, 
                        min_tokens_to_keep: int = 1) -> torch.Tensor:
        """
        Top-k & Top-p for Molecule Generation.
        """
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)
            
        # Temperature Scaling
        if t < 1e-5:
            return torch.argmax(logits, dim=-1, keepdim=True)
        
        # using t ajust Logits
        logits = logits / t
        
        # Top-K 
        if top_k > 0:
            top_k = min(max(top_k, min_tokens_to_keep), logits.size(-1))  
            v, _ = torch.topk(logits, top_k)
            val = v[..., -1].unsqueeze(-1)
            logits = torch.where(logits < val, torch.tensor(float('-inf'), device=logits.device), logits)

        probs = F.softmax(logits, dim=-1)

        if top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

            sorted_indices_to_remove = cumulative_probs > top_p
            
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False 

            if min_tokens_to_keep > 1:
                sorted_indices_to_remove[..., :min_tokens_to_keep] = False

            indices_to_remove = sorted_indices_to_remove.scatter(
                dim=-1, index=sorted_indices, src=sorted_indices_to_remove
            )
            
            probs = probs.masked_fill(indices_to_remove, 0.0)

            probs_sum = probs.sum(dim=-1, keepdim=True)
            probs = probs / (probs_sum + 1e-8)

        if torch.isnan(probs).any() or (probs < 0).any():
            probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
            probs = torch.abs(probs)
            zero_rows = probs.sum(dim=-1) == 0
            if zero_rows.any():
                probs[zero_rows] = 1.0 / probs.size(-1)

        try:
            next_token_id = torch.multinomial(probs, num_samples=1)
        except RuntimeError:
            next_token_id = torch.argmax(probs, dim=-1, keepdim=True)

        return next_token_id
     
    def forward(self, encoder_inputs, dta_score, target_inputs, m_embeding_layer, padding_mask=None, max_len=256, t = 1.0, top_p =0.0):
        # infer need
        start_token_id = torch.tensor([0], dtype=torch.long).to(encoder_inputs.device) 
        closed_token_id = torch.tensor([1], dtype=torch.long).to(encoder_inputs.device)
        batch_size = encoder_inputs.size(0)

        # conditional info layernorm
        if dta_score is not None:
            dta_score = dta_score.to(torch.float32).reshape(batch_size,-1).to(encoder_inputs.device) 
            encoder_inputs = self.cond_LN(encoder_inputs,dta_score)
        encoder_out = encoder_inputs.transpose(0, 1)
                                         
        if target_inputs is not None:
            sz = target_inputs.size(1)
            target_inputs = self.pos_info(target_inputs.transpose(0, 1))
            causal_mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool().to(encoder_inputs.device)
            for layer in self.layers:
                target_inputs = layer(target_inputs, encoder_out = encoder_out, self_attn_mask = causal_mask)[0]
            x = self.word_pred(target_inputs).transpose(0, 1)
            return x
        else:
            generated = m_embeding_layer(start_token_id).unsqueeze(0).expand(batch_size, -1, -1)
            generated_ids = start_token_id.unsqueeze(0).expand(batch_size, 1)  # shape: (batch_size, 1)
            is_finished = torch.zeros(batch_size, 1, dtype=torch.bool).to(encoder_inputs.device)

            for _ in range(max_len - 1):
                sz = generated.size(1)
                gen_mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool().to(encoder_inputs.device)

                target_inputs = self.pos_info(generated.transpose(0, 1))
                for layer in self.layers:
                    target_inputs = layer(target_inputs, encoder_out = encoder_out, self_attn_mask = gen_mask)[0]
                target_inputs = self.word_pred(target_inputs).transpose(0, 1)

                logits = target_inputs[:, -1, :]
                if top_p == 0:
                    logits = logits / t
                    next_token_id = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    next_token_id = self.molecule_sampling(logits, top_p = top_p, t = t, top_k=50) # top_p_sampling

                generated_ids = torch.cat((generated_ids, next_token_id), dim=1)

                generated = torch.cat((generated, m_embeding_layer(next_token_id)), dim=1)

                just_completed = (next_token_id == closed_token_id) 
                is_finished = is_finished | just_completed
                if (is_finished == True).all():
                    break

            return generated_ids

class Pkt_Decoder(nn.Module):
    def __init__(self, hidden_dim: int = 512, dropout: float = 0.2, num_heads=8):
        super().__init__()
        
        self.norm_interaction = nn.LayerNorm(hidden_dim)
        self.norm_original = nn.LayerNorm(hidden_dim)
        
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, 
            num_heads=num_heads, 
            dropout=dropout, 
            batch_first=True
        )
        
        self.conv_block = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.GELU()
        )
        
        self.position_predictor = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim//2, 1)
        )
        self.mask_token = nn.Parameter(torch.randn(hidden_dim)) 

    def forward(self, interaction_embs, original_protein_embs, mask):
        """
        Args:
            interaction_embs: [Batch, 128, Dim] 
            original_protein_embs: [Batch, 896, Dim]
        Returns:
            logits: [Batch, 896, 2]
        """
        # using mask choose 
        mask_token_expanded = self.mask_token.view(1, 1, -1).expand_as(original_protein_embs)
    
        masked_protein_embs = torch.where(
            mask.unsqueeze(-1),               # [B, 896, 1]
            mask_token_expanded,            # [B, 896, D]
            original_protein_embs               # [B, 896, D]
        )
        # prepare Query, Key, Value
        q = self.norm_original(masked_protein_embs) 
        k = v = self.norm_interaction(interaction_embs)
        
        # Cross Attention
        # output shape: [Batch, 896, Dim]
        x_restored, _ = self.cross_attn(query=q, key=k, value=v)
        
        x = x_restored
        
        # Conv1d 
        x = x.transpose(1, 2) 
        x = self.conv_block(x)
        x = x.transpose(1, 2)

        logits = self.position_predictor(x) # [Batch, 896, 1]
        
        return logits

