import torch
import torch.nn as nn
import math

from einops import rearrange
from fairseq.modules import TransformerDecoderLayer, TransformerEncoderLayer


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

class Mid_Module(nn.Module):
    def __init__(self,
                 m_len,
                 p_dim,m_dim,
                 dim,dp_out,
                 q_num_layer, m_num_layer, 
                 q_head, m_head
                 ):
        super().__init__()

        self.dim = dim
        self.m_len = m_len
        self.gelu = nn.GELU()
        
        # conditional Layernorm
        self.mid_dim = dim // 6
        self.gamma = nn.Sequential( nn.Linear(1, self.mid_dim),
                                    nn.GELU(),
                                    nn.Linear(self.mid_dim, dim))
        self.beta = nn.Sequential( nn.Linear(1 , self.mid_dim),
                                    nn.GELU(),
                                    nn.Linear(self.mid_dim, dim))
        self.c_norm = nn.LayerNorm(dim, elementwise_affine=False)

        # postion encode init
        self.pos_encoding = PositionalEncoding(dim, max_len = 2048)
        self.modal_encoding = nn.Embedding(2,dim)
        self.norm_init = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dp_out)
        
        self.query_module = nn.ModuleList([
            TransformerDecoderLayer(Namespace({
                'decoder_embed_dim': dim,
                'decoder_attention_heads': q_head,
                'attention_dropout': dp_out,
                'dropout': dp_out,
                'decoder_normalize_before': True,
                'decoder_ffn_embed_dim': 4* dim,
                "encoder_embed_dim":dim,
            })) for i in range(q_num_layer)
        ])
        
        # Mixed layers for processing combined features
        self.mixed_layer = nn.ModuleList([
            TransformerEncoderLayer(Namespace({
                'encoder_embed_dim': dim,
                'encoder_attention_heads': m_head,
                'attention_dropout': dp_out,
                'dropout': dp_out,
                'encoder_normalize_before': True,
                'encoder_ffn_embed_dim': 4* dim,
            })) for i in range(m_num_layer)
        ])
        
        self.layer_norm = nn.LayerNorm(dim)

        self.p_transfer_layer = nn.Linear(p_dim, dim)  
        self.m_transfer_layer = nn.Linear(m_dim, dim)  


    def cond_LN(self, x, dta_score):
        """
        conditional LayerNrom for insect conditional info c ~ value
        """
        c_gamma = self.gamma(dta_score) # b c 
        c_beta = self.beta(dta_score)
        c_gamma = rearrange(c_gamma, 'b c -> b 1 c').contiguous()
        c_beta = rearrange(c_beta, 'b c -> b 1 c').contiguous()
        out = c_gamma * self.c_norm(x) + c_beta  

        return out
    
    def input_init(self,p, m):
        x = torch.cat((p, m), dim=0)
        modal_inputs = torch.cat([
            torch.zeros(p.shape[0]),
            torch.ones (m.shape[0])]).unsqueeze(1)
        modal_inputs = modal_inputs.to(torch.long).to(x.device)
        
        x = self.pos_encoding(x) + self.modal_encoding(modal_inputs)
        x = self.norm_init(x)
        x = self.dropout(x)
        return x

    def forward(self, query_atts_focus, p_emb, m_emb, dta_score):
        query_atts_focus = torch.cat((query_atts_focus, query_atts_focus), dim=0).bool()
        batch_size = p_emb.shape[0]

        x_simu = torch.randn((m_emb.shape), device=m_emb.device, dtype=m_emb.dtype) # random sample
        x = self.gelu(self.m_transfer_layer(x_simu))
        p_emb = self.gelu(self.p_transfer_layer(p_emb))
        m_emb = self.gelu(self.m_transfer_layer(m_emb)) #dta's m_emb

        # Layernorm insect dtascore
        dta_score = dta_score.to(torch.float32).reshape(batch_size,-1).to(p_emb.device) 
        m_emb_hat = self.cond_LN(x, dta_score)  # simulate dta's m_emb

        # mol and protein concat
        #  sequence-first
        p_emb_seq = torch.cat((p_emb, p_emb), dim=0).transpose(0, 1) # [seq_len, batch, dim]
        m_emb_seq = torch.cat((m_emb, m_emb_hat), dim=0).transpose(0, 1) # [seq_len, batch, dim]

        pocket_emb = m_emb_seq
        for layer in self.query_module:
            pocket_emb = layer(pocket_emb, p_emb_seq, encoder_padding_mask=query_atts_focus)[0]
        embs = rearrange(pocket_emb, 'l b e -> b l e').contiguous()

        # sequence-first
        x = self.input_init(pocket_emb, m_emb_seq) # input: l b e 

        for layer in self.mixed_layer:
            x = layer(x, encoder_padding_mask=None, attn_mask=None)
            
        x = rearrange(x, 'l b e -> b l e').contiguous()
        x = self.layer_norm(x)

        return {"mix_features":x, "pocket_emb":embs, "p_embs":p_emb_seq.transpose(0, 1).contiguous(),"query_focus":query_atts_focus}
    

    @torch.no_grad()
    # for molseed-based inference
    def inference_bymolseed(self, query_atts_focus, p_emb, m_emb, dta_score):
        query_atts_focus = torch.cat((query_atts_focus, query_atts_focus), dim=0).bool()
        batch_size = p_emb.shape[0]

        p_emb = self.gelu(self.p_transfer_layer(p_emb))
        m_emb = self.gelu(self.m_transfer_layer(m_emb)) #dta's m_emb
        x = m_emb.clone() # using input mol as molseed

        # Layernorm insect dtascore
        dta_score = dta_score.to(torch.float32).reshape(batch_size,-1).to(p_emb.device) 
        m_emb_hat = self.cond_LN(x, dta_score)  # simulate dta's m_emb

        # mol and protein concat
        # for sequence-first
        p_emb_seq = torch.cat((p_emb, p_emb), dim=0).transpose(0, 1) # [seq_len, batch, dim]
        m_emb_seq = torch.cat((m_emb, m_emb_hat), dim=0).transpose(0, 1) # [seq_len, batch, dim]

        pocket_emb = m_emb_seq
        for layer in self.query_module:
            pocket_emb = layer(pocket_emb, p_emb_seq, encoder_padding_mask=query_atts_focus)[0]
        embs = rearrange(pocket_emb, 'l b e -> b l e').contiguous()

        # sequence-first
        x = self.input_init(pocket_emb, m_emb_seq) # input: l b e 

        for layer in self.mixed_layer:
            x = layer(x, encoder_padding_mask=None, attn_mask=None)
            
        x = rearrange(x, 'l b e -> b l e').contiguous()
        x = self.layer_norm(x)

        return {"mix_features":x, "pocket_emb":embs, "p_embs":p_emb_seq.transpose(0, 1).contiguous(),"query_focus":query_atts_focus}