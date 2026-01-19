import torch
import torchmetrics
import pytorch_lightning as pl

from taming.modules.eval.EMP import PktMetrics
from taming.modules.eval.metrics import CI, RM2
from main_fintune import instantiate_from_config

class MolDBGModelTrainer(pl.LightningModule): 
    def __init__(self,
                 opt_config,
                 model_config,
                 loss_config,
                 monitor="val/dta_mse",
                 pretrain_flag="train",
                 norm_label=False,
                 mean=None,
                 std=None,
                 model_flag=2,
                 ignore_keys=[],
                 ckpt_path=None,
                 learning_rate=None
                 ):
        super().__init__()

        self.opt_config = opt_config
        self.model = instantiate_from_config(model_config)
        self.loss = instantiate_from_config(loss_config)
        
        self.learning_rate = learning_rate
        self.pretrain_flag = pretrain_flag
        self.model_flag = model_flag 
        self.norm_label = norm_label
        if norm_label:
            self.register_buffer('dta_mean', torch.tensor([mean]))
            self.register_buffer('dta_std', torch.tensor([std]))

        if pretrain_flag=="pretrain":
            self.dta_metrics = torchmetrics.MetricCollection({
                    "dta_pearson": torchmetrics.PearsonCorrCoef(),
                    "dta_spearman": torchmetrics.SpearmanCorrCoef(),
                    "dta_mse": torchmetrics.MeanSquaredError(),
                    "dta_rmse": torchmetrics.MeanSquaredError(squared=False),
            }, prefix="val/")
        else:
            self.dta_metrics = torchmetrics.MetricCollection({
                "dta_pearson": torchmetrics.PearsonCorrCoef(),
                "dta_spearman": torchmetrics.SpearmanCorrCoef(),
                "dta_rm2": RM2(),
                "dta_ci": CI(),
                "dta_mse": torchmetrics.MeanSquaredError(),
                "dta_rmse": torchmetrics.MeanSquaredError(squared=False),
            }, prefix="val/")
            self.pkt_metrics = PktMetrics()

        self.monitor=monitor
        self.best_metric_val = float('inf')
        self.best_metric_epoch = -1

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)

    def forward(self, proteins, mols, dta, pocket_list):

        ratio = self.get_mix_ratio(self.current_epoch, self.trainer.max_epochs, self.model_flag)
        model_out = self.model(proteins, mols, dta, pocket_list, ratio)

        return model_out


    def training_step(self, batch, batch_idx):

        proteins, mols, dta, pocket_list = self.get_input(batch)
        model_out, labels = self(proteins, mols, dta, pocket_list)

        total_loss, dict_pt = self.loss(model_out, labels, split="train")
        self.log_dict(dict_pt, prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        
        if not torch.isfinite(total_loss.detach()):
            print(f"[NaN] rank={self.global_rank}, step={self.global_step} -> use zero loss (connected)")
            total_loss = sum((p.sum() for p in self.parameters() if p.requires_grad)) * 0.0
            return total_loss 

        return total_loss

    def validation_step(self, batch, batch_idx):

        proteins, mols, dta, pocket_list = self.get_input(batch)
        model_out, labels = self(proteins, mols, dta, pocket_list)
        
        # infer
        _, val_dict = self.loss(model_out, labels, split="val")
        self.log_dict(val_dict, prog_bar=False, logger=True, on_step=False, on_epoch=True, sync_dist=True)
        
        # dta evaluate
        t_probs, y_t = model_out["t_probs"], labels["y_t"]
        if self.norm_label:
            t_probs = self.norm_labels(t_probs, False)
            y_t = self.norm_labels(y_t, False) 
        self.dta_metrics.update(preds=t_probs, target = y_t) 
        
        # pkt evaluator
        if self.pretrain_flag != "pretrain":
            p_probs, y_pkt = model_out["p_probs"], labels["y_p"]
            targets = torch.cat((y_pkt, y_pkt), dim=0)
            mask = targets != 2
            preds_masked = p_probs[mask]
            targets_masked = targets[mask]
            self.pkt_metrics.update(preds_masked, targets_masked) 

    def validation_epoch_end(self, outputs):
        metrics = self.dta_metrics.compute()
        self.log_dict(metrics, prog_bar=False, logger=True, on_step=False, on_epoch=True, sync_dist=True)
        self.dta_metrics.reset()
        
        metrics2 = {}
        if self.pretrain_flag != "pretrain":
            metrics2 = self.pkt_metrics.compute()
            self.log_dict(metrics2, prog_bar=False, logger=True, on_step=False, on_epoch=True, sync_dist=True)
            self.pkt_metrics.reset()

        try:
            self.temp_metrics = {
                'epoch': self.current_epoch,
                'metrics': {}
            }
            for metric_name, metric_value in metrics.items():
                self.temp_metrics['metrics'][metric_name] = metric_value.item()
            for metric_name, metric_value in metrics2.items():
                self.temp_metrics['metrics'][metric_name] = metric_value.item()

            current_val = self.temp_metrics['metrics'].get(self.monitor)
            
            is_best = False
            if current_val is not None:
                if current_val < self.best_metric_val:
                    self.best_metric_val = current_val
                    self.best_metric_epoch = self.current_epoch
                    is_best = True

            print("\n" + "="*60)
            print(f">>> VALIDATION REPORT | EPOCH {self.current_epoch}")
            print("="*60)
            
            print("Current Epoch Metrics:")
            for metric_name, metric_value in self.temp_metrics['metrics'].items():
                marker = " (*) " if metric_name == self.monitor else "     "
                print(f"{marker}{metric_name}: {metric_value:.6f}")
            
            print("-" * 60)
            
            if current_val is not None:
                best_marker = " <<< NEW BEST!" if is_best else ""
                print(f"Current Score : {current_val:.6f}{best_marker}")
                print(f"Best Score    : {self.best_metric_val:.6f} (achieved at Epoch {self.best_metric_epoch})")
            else:
                print(f"Warning: Monitor metric '{self.monitor}' not found in computed metrics.")
                print(f"Available keys: {list(self.temp_metrics['metrics'].keys())}")

            print("="*60 + "\n")

        except Exception as e:
            print(f"Error in validation_epoch_end: {e}")
            import traceback
            traceback.print_exc()


    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if ik in k:
                    print(f"Deleting key {k} from state_dict.")
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}") 

    def state_dict(self, *args, **kwargs):
        """
        Override to exclude p_model and m_model parameters from checkpoint.
        """
        orig_state = super().state_dict(*args, **kwargs)
        keys_to_remove = [k for k in orig_state.keys() if "p_model." in k or "m_model." in k]
        for k in keys_to_remove:
            del orig_state[k]
        return orig_state

    def load_state_dict(self, state_dict, strict=True):
        """
        Override to allow loading checkpoints without p_model and m_model params.
        """
        # Remove keys for p_model and m_model if present
        keys_to_remove = [k for k in state_dict.keys() if "p_model." in k or "m_model." in k]
        for k in keys_to_remove:
            del state_dict[k]
        return super().load_state_dict(state_dict, strict)

    def get_input(self, batch):

        protein = [i.upper() for i in batch["protein"]]
        mol = batch["smiles"]
        dta = batch["text"].to(torch.float32)
        if self.norm_label:
            dta = self.norm_labels(dta, True)
        if self.pretrain_flag=="pretrain":
            pocket = None
        else:
            pocket = batch["pocket"]
        return protein, mol, dta, pocket

    def norm_labels(self, dta, flag):
        """
            flag: True为z-score, False为de-z-score
        """
        if flag:
            dta = (dta - self.dta_mean) / self.dta_std
        else:
            dta = dta * self.dta_std + self.dta_mean
        return dta

    def configure_optimizers(self):
        for param in self.model.m_model.parameters():
            param.requires_grad = False
        for param in self.model.p_model.parameters():
            param.requires_grad = False
            
        lr = self.learning_rate
        betas = (self.opt_config.get('beta1', 0.9), self.opt_config.get('beta2', 0.999)) 

        if self.pretrain_flag=="pretrain":
            for param in self.model.decoder_module.pkt_decoder.parameters():
                param.requires_grad = False

            optimizer_groups = [
                {'params': self.model.mid_module.parameters(), 'lr': lr},
                {'params': self.model.decoder_module.dta_Decoder.parameters(), 'lr': lr},
                {'params': self.model.decoder_module.mol_decoder.parameters(), 'lr': lr}
            ]
        elif self.pretrain_flag=="train":
            optimizer_groups = [
                {'params': self.model.mid_module.parameters(), 'lr': lr},
                {'params': self.model.decoder_module.pkt_decoder.parameters(), 'lr': lr}, 
                {'params': self.model.decoder_module.dta_Decoder.parameters(), 'lr': lr},
                {'params': self.model.decoder_module.mol_decoder.parameters(), 'lr': lr}
            ]
        elif self.pretrain_flag=="fintune": # for two-stage training
            optimizer_groups = [
                {'params': self.model.mid_module.parameters(), 'lr': lr * 0.5},
                {'params': self.model.decoder_module.pkt_decoder.parameters(), 'lr': lr }, 
                {'params': self.model.decoder_module.dta_Decoder.parameters(), 'lr': lr},
                {'params': self.model.decoder_module.mol_decoder.parameters(), 'lr': lr * 0.2}
            ]
        else:
            raise ValueError(f"Invalid pretrain_flag: {self.pretrain_flag}")


        opt_dta = torch.optim.Adam(optimizer_groups, betas=betas, eps=1e-9)
        from taming.modules.lr_util import LambdaWarmUpCosineScheduler
        if self.opt_config.get('warm_up_steps') is not None:
            scheduler = LambdaWarmUpCosineScheduler(
                warm_up_steps=self.opt_config.get('warm_up_steps', 50),
                lr_min=self.opt_config.get('lr_min', 1e-6),
                lr_max=self.opt_config.get('lr_max', 1e-4),
                lr_start=self.opt_config.get('lr_start', 1e-5),
                max_decay_steps=self.opt_config.get('max_decay_steps', 1200),
                verbosity_interval=self.opt_config.get('verbosity_interval', 100)
            )

            lr_scheduler = {
                'scheduler': torch.optim.lr_scheduler.LambdaLR(opt_dta, lr_lambda=scheduler),
                'interval': 'step',
                'frequency': 1,
            }
            return [opt_dta], [lr_scheduler]
        else:
            return [opt_dta], [] 

    def on_before_optimizer_step(self, optimizer, optimizer_idx):
        grad_clip_val = self.opt_config.get('grad_clip_val', 1.0)
        torch.nn.utils.clip_grad_norm_(self.parameters(), grad_clip_val)

    def get_mix_ratio(self, epoch, total_epochs, flag=2, start=1.0, end=0.5):
        if flag == 0:
            return 0.0 # for pocket-based validation
        elif flag == 1:
            return 1.0 # for protein-based validation
        else: 
            # for two-stage finetuning
            progress = epoch / total_epochs
            return start + (end - start) * progress
