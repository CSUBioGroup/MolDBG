import torch
import pytorch_lightning as pl
from transformers import AutoModel,AutoTokenizer
from taming.modules.autoencoder.Mask import finetune_mask_build
from main_fintune import instantiate_from_config

class MolDBGModel(pl.LightningModule): 
    def __init__(self,
                 p_len = 1024,
                 m_len = 256,
                 mask_rate = 0.15,
                 proteins_llm="pretrain_model/esm2_t30",
                 mols_llm="pretrain_model/molformer_xl",
                 mid_config = None,
                 decoder_config = None,
                 ):
        super().__init__()
        
        self.p_len = p_len
        self.m_len = m_len
        self.mask_rate = mask_rate
        
        # proteins and mols pretrained model
        self.p_model = AutoModel.from_pretrained(proteins_llm,output_hidden_states=True)
        self.m_model = AutoModel.from_pretrained(mols_llm, deterministic_eval=True, trust_remote_code=True)
        self.p_tokenizer = AutoTokenizer.from_pretrained(proteins_llm)
        self.m_tokenizer = AutoTokenizer.from_pretrained(mols_llm, trust_remote_code=True)   
        self.p_model.eval()
        self.m_model.eval()

        # arctecture and loss init
        self.mid_module = instantiate_from_config(mid_config)
        self.decoder_module = instantiate_from_config(decoder_config)

    def forward(self, proteins, mols, dta, pocket, mix_ratio):
        """
            info notes: p_padding=1, m_padding=2, p_mask=32, m_mask=2,
        """

        # token
        p = self.p_tokenizer(proteins, 
                            max_length = self.p_len, 
                            padding="max_length",
                            truncation=True,
                            return_tensors="pt", 
                            add_special_tokens=True).to(self.p_model.device)
        
        m = self.m_tokenizer(mols, 
                            max_length=self.m_len, 
                            padding="max_length",
                            truncation=True, 
                            return_tensors="pt",
                            add_special_tokens=True).to(self.p_model.device)
        
        if self.mask_rate>0:
            avoid_token = (p["attention_mask"] == 1)
            rand_r = torch.rand((avoid_token.shape[0], avoid_token.shape[1])).to(self.p_model.device)
            mask = avoid_token & (rand_r <= self.mask_rate) 
            p["input_ids"][mask] = 32 # using mask token replace mask

        # embeding 
        with torch.no_grad():
            outputs_m = self.m_model(**m) 
            m_emb = outputs_m.last_hidden_state
            outputs_p = self.p_model(**p) 
            p_emb = outputs_p.last_hidden_state

        p_atts, query_atts_focus, pkt_labels = self.query_atts( p, pocket, mix_ratio)

        # mutimodal mixed
        mid_outputs = self.mid_module(query_atts_focus, p_emb, m_emb, dta)
        p_probs, m_probs, t_probs, dta_aux = self.decoder_module(mid_outputs, m, dta, self.m_model.get_input_embeddings())

        model_out = {
            "p_probs": p_probs,
            "m_probs": m_probs,
            "t_probs": t_probs,
            "dta_aux": dta_aux
        }
        labels = {
            "y_p": pkt_labels,
            "y_m": m,
            "y_t": dta
        }
        return model_out, labels

    def query_atts(self, p, pocket, mix_ratio):
        p_atts = p["attention_mask"]
        if pocket is None:
            query_atts_focus = ~p_atts.bool()
            pkt_labels = None
        else:
            only_pkt = torch.zeros_like(p_atts)
            pkt_labels = p_atts-1  
            pkt_labels[pkt_labels==-1] = 2 
            for i in range(len(pocket)):
                pkt_labels[i,pocket[i]]=1
                only_pkt[i,pocket[i]]=1

            final_mask, _, _ = finetune_mask_build(only_pkt,  
                                    min_win=5, max_win=25,
                                    pocket_extra_open_ratio=0.10, 
                                    mix_full_ratio= mix_ratio) 
         
            query_atts_focus = ~final_mask.bool() | ~p_atts.bool()

        return p_atts, query_atts_focus, pkt_labels

    @torch.no_grad()
    def mix_inference(self, proteins, mols, dta, pocket, mix_ratio):
        p = self.p_tokenizer(proteins, 
                            max_length = self.p_len, 
                            padding="max_length",
                            truncation=True,
                            return_tensors="pt", 
                            add_special_tokens=True).to(self.p_model.device)
        
        m = self.m_tokenizer(mols, 
                            max_length=self.m_len, 
                            padding="max_length",
                            truncation=True, 
                            return_tensors="pt",
                            add_special_tokens=True).to(self.p_model.device)
        # embedding 
        with torch.no_grad():
            outputs_m = self.m_model(**m) 
            m_emb = outputs_m.last_hidden_state
            outputs_p = self.p_model(**p) 
            p_emb = outputs_p.last_hidden_state

        p_atts, query_atts_focus, pkt_labels = self.query_atts(p, pocket, mix_ratio)

        # mutimodal mixed
        mid_outputs = self.mid_module(query_atts_focus, p_emb, m_emb, dta)

        model_out = mid_outputs
        labels = {
            "y_p": pkt_labels,
            "y_m": m,
            "y_t": dta
        }
        return model_out, labels

    @torch.no_grad()
    # for dta task validation
    def dta_task(self, mid_outputs):

        outputs_2_pm = mid_outputs["mix_features"]
        pocket_2_emb,p_2_embs, query_2_focus = mid_outputs["pocket_emb"],mid_outputs["p_embs"],mid_outputs["query_focus"]

        batch_size = outputs_2_pm.shape[0]//2
        outputs_dta_pm ,pocket_dta_emb, p_dta_emb, query_mask= outputs_2_pm[:batch_size,:,:],pocket_2_emb[:batch_size,:,:],p_2_embs[:batch_size,:,:],query_2_focus[:batch_size,:]

        p_probs = self.decoder_module.pkt_decoder(pocket_dta_emb,p_dta_emb, query_mask) # dta pkt
        t_probs, dta_aux = self.decoder_module.dta_Decoder(outputs_dta_pm, return_aux=True)

        return p_probs, t_probs

    @torch.no_grad()
    # for mols task validation
    def mols_task(self, mid_outputs, dta, t = 1.0, top_p=0.999):
        m_embeding_layer = self.m_model.get_input_embeddings()

        outputs_2_pm = mid_outputs["mix_features"]
        pocket_2_emb,p_2_embs, query_2_focus = mid_outputs["pocket_emb"],mid_outputs["p_embs"],mid_outputs["query_focus"]
        
        batch_size = outputs_2_pm.shape[0]//2
        outputs_mols_pm ,pocket_mols_emb, p_mols_emb,query_mask= outputs_2_pm[batch_size:,:,:],pocket_2_emb[batch_size:,:,:],p_2_embs[batch_size:,:,:],query_2_focus[:batch_size,:]

        p_probs = self.decoder_module.pkt_decoder(pocket_mols_emb,p_mols_emb,query_mask) # pkt decode
        m_pre = self.decoder_module.mol_decoder(outputs_mols_pm, dta, None, m_embeding_layer, t = t, top_p=top_p) # mols decode

        return p_probs, m_pre
    
    @torch.no_grad()
    # no mask_rate for inference
    def inference(self, proteins, mols, dta, pocket, mix_ratio):
        """
            info notes: p_padding=1, m_padding=2, p_mask=32, m_mask=2,
        """

        p = self.p_tokenizer(proteins, 
                            max_length = self.p_len, 
                            padding="max_length",
                            truncation=True,
                            return_tensors="pt", 
                            add_special_tokens=True).to(self.p_model.device)
        
        m = self.m_tokenizer(mols, 
                            max_length=self.m_len, 
                            padding="max_length",
                            truncation=True, 
                            return_tensors="pt",
                            add_special_tokens=True).to(self.p_model.device)
        
        # embeding 
        with torch.no_grad():
            outputs_m = self.m_model(**m) 
            m_emb = outputs_m.last_hidden_state
            outputs_p = self.p_model(**p) 
            p_emb = outputs_p.last_hidden_state

        p_atts, query_atts_focus, pkt_labels = self.query_atts( p, pocket, mix_ratio)

        # mutimodal mixed
        mid_outputs = self.mid_module(query_atts_focus, p_emb, m_emb, dta)
        p_probs, m_probs, t_probs, dta_aux = self.decoder_module(mid_outputs, m, dta, self.m_model.get_input_embeddings())

        model_out = {
            "p_probs": p_probs,
            "m_probs": m_probs,
            "t_probs": t_probs,
            "dta_aux": dta_aux
        }
        labels = {
            "y_p": pkt_labels,
            "y_m": m,
            "y_t": dta
        }
        return model_out, labels
    
    @torch.no_grad()
    # for molseed-based inference
    def mid_inference_bymolseed(self, proteins, mols, dta, pocket, mix_ratio):
        p = self.p_tokenizer(proteins, 
                            max_length = self.p_len, 
                            padding="max_length",
                            truncation=True,
                            return_tensors="pt", 
                            add_special_tokens=True).to(self.p_model.device)
        
        m = self.m_tokenizer(mols, 
                            max_length=self.m_len, 
                            padding="max_length",
                            truncation=True, 
                            return_tensors="pt",
                            add_special_tokens=True).to(self.p_model.device)
        # embedding 
        with torch.no_grad():
            outputs_m = self.m_model(**m) 
            m_emb = outputs_m.last_hidden_state
            outputs_p = self.p_model(**p) 
            p_emb = outputs_p.last_hidden_state

        p_atts, query_atts_focus, pkt_labels = self.query_atts(p, pocket, mix_ratio)

        # multimodal mixed
        mid_outputs = self.mid_module.inference_bymolseed(query_atts_focus, p_emb, m_emb, dta)

        model_out = mid_outputs
        labels = {
            "y_p": pkt_labels,
            "y_m": m,
            "y_t": dta
        }
        return model_out, labels


