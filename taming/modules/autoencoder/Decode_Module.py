import torch
import torch.nn as nn
from taming.modules.autoencoder.Decode import Mol_decoder,DTA_Decoder,Pkt_Decoder

class Decode_Module(nn.Module): 
    def __init__(self,
                 dim=768, num_heads=12, m_layer=8, m_class=2000,
                 p_len=896, m_len = 256, dp_out = 0.1,
                 num_experts=4, top_k=2):
        super().__init__()        
        self.m_len = m_len
        
        # decode module            
        self.mol_decoder = Mol_decoder( dim = dim, 
                                        num_heads = num_heads, 
                                        ff_dim = 4 * dim, 
                                        num_layers = m_layer,
                                        m_class = m_class,
                                        dropout = dp_out)

        self.dta_Decoder = DTA_Decoder( dim = dim, 
                                        num_experts = num_experts,
                                        top_k = top_k,
                                        dropout = dp_out)

        self.pkt_decoder = Pkt_Decoder( hidden_dim = dim,
                                        dropout = dp_out,
                                        num_heads = num_heads)


    def forward(self, mid_outputs, y_m, y_t, m_embeding_layer):
        outputs_2_pm = mid_outputs["mix_features"]
        pocket_2_emb,p_2_embs, query_focus = mid_outputs["pocket_emb"],mid_outputs["p_embs"],mid_outputs["query_focus"]
        
        # pkt decode
        p_probs = self.pkt_decoder(pocket_2_emb,p_2_embs,query_focus)

        batch_size = outputs_2_pm.shape[0]//2
        outputs_2_pm = outputs_2_pm.reshape(2, batch_size, -1, outputs_2_pm.shape[-1])
        dta_task_outputs =  outputs_2_pm[0,:,:,:]
        mols_task_outputs = outputs_2_pm[1,:,:,:]

        # dta decode
        t_probs, dta_aux = self.dta_Decoder(dta_task_outputs, return_aux=True)

        # mols decode
        m_att_mask = y_m["attention_mask"]
        y_padding_mask = m_att_mask.unsqueeze(1).expand(-1, m_att_mask.shape[1], -1)
        y_m_embeding = m_embeding_layer(y_m["input_ids"])
        m_probs = self.mol_decoder(mols_task_outputs, y_t, y_m_embeding, m_embeding_layer, y_padding_mask)
        
        return p_probs, m_probs, t_probs, dta_aux
    
