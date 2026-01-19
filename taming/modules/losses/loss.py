import torch
import torch.nn as nn
from taming.modules.eval.EMP import DiceLoss, WBCELoss

class DummyLoss(nn.Module):
    def __init__(self):
        super().__init__()


class MolDBG_Loss(nn.Module): 
    def __init__(self,
                 p_weight= 1.0 ,
                 m_weight=1.0,
                 t_weight= 1.0, 
                 lamda=1.0,
                 posi_wt=10.0):
        super().__init__()   

        # loss weight 
        self.p_weight=p_weight
        self.m_weight=m_weight
        self.t_weight=t_weight
        self.lamda = lamda

        # loss fun
        self.ce_loss_p = WBCELoss(pos_weight_value=posi_wt, reduction="mean", ignore_index=2)
        self.dice_loss = DiceLoss(
            mode='single',
            from_logits=True,
            ignore_index=2,
            smooth=1e-6,
            eps=1e-7,
        )
        self.ce_loss_m = nn.CrossEntropyLoss(reduction="mean", ignore_index=2)
        self.mseloss_dta = nn.MSELoss(reduction="mean")

    def forward(self, model_out, labels, split="train" ):
        
        p_probs, m_probs, t_probs, dta_aux = model_out["p_probs"], model_out["m_probs"], model_out["t_probs"], model_out["dta_aux"]
        y_p, y_m, y_t = labels["y_p"], labels["y_m"], labels["y_t"]

        # dta loss
        t_labels = y_t.reshape(-1).to(torch.float32)
        t_pre = t_probs.reshape(-1)
        coeff_balance = 1e-2
        t_loss = self.mseloss_dta(t_pre, t_labels) + coeff_balance * dta_aux['importance_loss'] 

        # mols loss
        y_m_shifted = torch.roll(y_m["input_ids"], shifts=-1, dims=1)
        y_m_shifted[:, -1] = 2
        m_labels = y_m_shifted.reshape(-1)
        m_pre = m_probs.reshape(-1,m_probs.size(-1))
        m_celoss = self.ce_loss_m(m_pre, m_labels)

        if y_p is not None:
            # pocket loss
            y_p = torch.cat((y_p, y_p), dim=0) 
            dice_loss_value = self.dice_loss(p_probs, y_p)

            p_labels = y_p.reshape(-1) 
            p_pre = p_probs.reshape(-1,p_probs.size(-1))
            
            p_loss = self.ce_loss_p(p_pre, p_labels) + dice_loss_value

        else:
            p_loss = torch.tensor(0.0).to(m_celoss.device)

        # total loss
        loss = m_celoss * self.m_weight + p_loss * self.p_weight + t_loss * self.t_weight

        log = {"{}/total_loss".format(split): loss.clone().detach(),
                "{}/dta_loss".format(split): t_loss.detach(),
                "{}/pocket_loss".format(split): p_loss.detach(),
                "{}/mols_loss".format(split): m_celoss.detach(),
                "{}/dta_aux_importance_loss".format(split): dta_aux['importance_loss'].detach(),
                "{}/dta_aux_gate_entropy".format(split): dta_aux['gate_entropy'].detach()}

        return loss, log 

