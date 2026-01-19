

import torch
import torch.nn.functional as F

def pocket_mask_build(mask, min_win=2, max_win=3):
    """
    mask: [batch, token_len] 
    min_win: int, min windows 
    max_win: int, max windows
    """
    
    batch, L = mask.shape
    
    expand_pkts = torch.randint(min_win, max_win+1, (batch,), device=mask.device) 
    max_expand = expand_pkts.max().item()
    max_window = 2*max_expand + 1

    half_win = torch.div(expand_pkts, 2, rounding_mode='floor')  
    max_offset = half_win
    offsets = torch.randint(-max_offset.max().item(), max_offset.max().item()+1, (batch,), device=mask.device)
    offsets = torch.clamp(offsets, -half_win, half_win)

    x = mask.unsqueeze(0).float()            # [1, batch, L]
    x = x.unsqueeze(2)                       # [1, batch, 1, L]

    idx = torch.arange(max_window, device=mask.device).view(1, -1)  # [1, max_window]
    centers = torch.full((batch,1), max_expand, device=mask.device)
    left = centers - expand_pkts.view(-1,1)
    right = centers + expand_pkts.view(-1,1)
    kernels = ((idx >= left) & (idx <= right)).float()
    kernels = kernels.view(batch, 1, 1, max_window)  # [batch,1,1,max_window]
    
    # ---------------------------
    # Conv2d to expand the pocket
    # ---------------------------
    conv_out = F.conv2d(x, kernels, padding=(0,max_expand), groups=batch)
    conv_out = (conv_out > 0).squeeze(0).squeeze(1).long()  # [batch, L]

    # ---------------------------
    # shifted define 
    # ---------------------------
    arange = torch.arange(L, device=mask.device).unsqueeze(0).expand(batch, -1)  # [B,L]
    shifted_idx = arange - offsets.view(-1,1) 
    shifted_idx = shifted_idx.clamp(0, L-1)   
    out = conv_out.gather(1, shifted_idx)

    rand2 = {
        "expand_pkts":expand_pkts,
        "offsets":offsets
    }
    return out,rand2
  
def finetune_mask_build(binding_sites,
                        min_win=2, max_win=5,
                        pocket_extra_open_ratio=0.10,
                        mix_full_ratio=0.50,
                        full_close_ratio=0.15):
    """
    input: 
        binding_sites: [B, L]  0/1 tensor to repres binding sites, 1 is the binding sites,other is 0
        min_win, max_win: for dilate_conv2d
        pocket_extra_open_ratio: extra_open_ratio; like 0.10
        mix_full_ratio: like 0.50
        full_close_ratio: like 0.15
    return:
        final_mask: [B, L],float,1=open,0=mask
        mode_flags: [B],bool,True 
    """
    

    B, L = binding_sites.shape
    device = binding_sites.device

    if mix_full_ratio == 1:
        # one for protein-based val
        full_mask = torch.ones(B, L, device=device, dtype=torch.long)
        return full_mask, None, None
    elif mix_full_ratio == 0:
        # zero for pocket-based val
        pocket_mask, _ = pocket_mask_build(binding_sites, min_win=min_win, max_win=max_win) # [B,L], 0/1
        pocket_mask = pocket_mask.long() 
        return pocket_mask, None, None
    else:
        # ---- pocket open and another about 10% ----
        pocket_mask, rand2 = pocket_mask_build(binding_sites, min_win=min_win, max_win=max_win) # [B,L], 0/1
        pocket_mask = pocket_mask.float() 

        if pocket_extra_open_ratio > 0:
            k_open = max(1, int(round(pocket_extra_open_ratio * L)))
            zeros = (pocket_mask == 0)
            scores = torch.rand(B, L, device=device)
            scores = scores.masked_fill(~zeros, float('-inf')) 
            topk_idx = torch.topk(scores, k=k_open, dim=1).indices  # [B, k_open]
            pocket_mask.scatter_(1, topk_idx, 1.0)

        # ---- open protein：full 1，and close about 15% ----
        k_close = max(1, int(round(full_close_ratio * L)))
        full_scores = torch.rand(B, L, device=device)
        close_idx = torch.topk(full_scores, k=k_close, dim=1).indices  # [B, k_close]  topk close
        full_mask = torch.ones(B, L, device=device, dtype=torch.float)
        full_mask.scatter_(1, close_idx, 0.0)

        # ---- mix traning  ----
        mode_flags = (torch.rand(B, device=device) < mix_full_ratio)  # True=open all
        mode_flags_exp = mode_flags.unsqueeze(1).expand(B, L)
        final_mask = torch.where(mode_flags_exp, full_mask, pocket_mask).long()  # [B, L] float

        rand5 = {
            "1_expand_pkts":rand2["expand_pkts"],
            # "2_offsets":rand2["offsets"],
            # "3_scores": scores if scores is not None else None,
            # "4_full_scores":full_scores,
            "5_mode_flags":mode_flags,
        }
    return final_mask, mode_flags, rand5

