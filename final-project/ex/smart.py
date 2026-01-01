from typing import Callable, Iterable

import torch

import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer

from ex.base import MultitaskBERT
from optimizer import AdamW


class SmoothRegularizer(MultitaskBERT):
    def __init__(self, config):
        super(SmoothRegularizer, self).__init__(config)

        # SMART super-params, according to paper 4.1.
        self.eta = 1e-3
        self.epsilon = 1e-5
        self.sigma2 = 1e-10
        self.Tx = 5

        self.sst_noise = nn.Linear(config.hidden_size, config.num_labels)
        self.para_noise = nn.Linear(config.hidden_size * 2, 1)  # 2 classify
        self.sts_noise = nn.Linear(config.hidden_size * 2, 1)  # regression

    def predict_sentiment(self, input_ids, attention_mask):
        ### TODO
        cls_embed = self.forward(input_ids, attention_mask)
        cls_hat_embed = None
        if self.training:
            cls_hat_embed = self.generate_perturbed_input(cls_embed, self.sst_noise, "classification")
        else:
            cls_hat_embed = cls_embed
        cls_hat_embed = self.sst_dropout(cls_hat_embed)
        sst_logits = self.sst_head(cls_hat_embed)

        return sst_logits

    def predict_paraphrase(self,
                           input_ids_1, attention_mask_1,
                           input_ids_2, attention_mask_2):
        ### TODO
        cls_embed1 = self.forward(input_ids_1, attention_mask_1)
        cls_embed2 = self.forward(input_ids_2, attention_mask_2)
        cls_embed = torch.cat([cls_embed1, cls_embed2], dim=-1)
        cls_hat_embed = None
        if self.training:
            cls_hat_embed = self.generate_perturbed_input(cls_embed, self.para_noise, "classification")
        else:
            cls_hat_embed = cls_embed
        cls_hat_embed = self.para_dropout(cls_hat_embed)
        para_logits = self.para_head(cls_hat_embed)

        return para_logits

    def predict_similarity(self,
                           input_ids_1, attention_mask_1,
                           input_ids_2, attention_mask_2):
        ### TODO
        cls_embed1 = self.forward(input_ids_1, attention_mask_1)
        cls_embed2 = self.forward(input_ids_2, attention_mask_2)
        cls_embed = torch.cat([cls_embed1, cls_embed2], dim=-1)
        cls_hat_embed = None
        if self.training:
            cls_hat_embed = self.generate_perturbed_input(cls_embed, self.sts_noise, "regression")
        else:
            cls_hat_embed = cls_embed
        cls_hat_embed = self.sts_dropout(cls_hat_embed)
        sts_logits = self.sts_head(cls_hat_embed)

        return sts_logits

    def generate_perturbed_input(self, x, noise_ln, loss_type="classification"):
        device = x.device
        # 初始化扰动
        noise = nn.Parameter(
            torch.normal(0, self.sigma2 ** 0.5, size=x.shape, device=device),
            requires_grad=True
        )
        noise_optimizer = torch.optim.SGD([noise], lr=self.eta)

        # 梯度上升找最大干扰
        for _ in range(self.Tx):
            noise_optimizer.zero_grad()
            x_hat = x + noise
            x_hat = torch.clamp(x_hat.data, x.data - self.epsilon, x.data + self.epsilon)

            out_x = noise_ln(x)
            out_xhat = noise_ln(x_hat)
            loss = -self._symmetric_kl(out_x, out_xhat, loss_type)
            loss.backward()
            noise_optimizer.step()

        x_hat = x + noise.detach()        # 整体反向传播的时候不会更新noise
        x_hat = torch.clamp(x_hat.data, x.data - self.epsilon, x.data + self.epsilon)

        return x_hat

    def _symmetric_kl(self, p, q, loss_type):
        if loss_type == "classification":
            kl_pq = F.kl_div(F.log_softmax(p, dim=-1), F.softmax(q, dim=-1), reduction='batchmean')
            kl_qp = F.kl_div(F.log_softmax(q, dim=-1), F.softmax(p, dim=-1), reduction='batchmean')
            return (kl_pq + kl_qp) / 2
        else:
            return F.mse_loss(p, q, reduction='mean')


class Bregman(Optimizer):
    def __init__(
            self,
            params: Iterable[torch.nn.parameter.Parameter],
            lr: float = 1e-5,
            beta_initial: float = 0.99,
            beta_later: float = 0.999,
            total_steps: int = None
    ):
        if total_steps is None:
            assert "total_steps paramter can't be None."
        params_list = list(params)
        params4adam = params_list.copy()
        defaults = dict(lr=lr, beta_initial=beta_initial, beta_later=beta_later, total_steps=total_steps)
        super().__init__(params_list, defaults)

        self.adam_optimizer = AdamW(params4adam, lr)

        self.beta_initial = beta_initial
        self.beta_later = beta_later
        self.total_steps = total_steps
        self.current_step = 0

        self.momentum_params = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.requires_grad:
                    self.state[p] = {
                        'momentum': p.detach().clone()
                    }
                else:
                    self.state[p] = {}
    
    def step(self, closure: Callable = None):
        self.adam_optimizer.step()
        beta = None
        if self.current_step < 0.1 * self.total_steps:
            beta = self.beta_initial
        else:
            beta = self.beta_later

        for group in self.param_groups:
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                p.data = (1 - beta) * p.data + beta * self.state[p]['momentum']
                self.state[p]['momentum'] = p.detach().clone()

        self.current_step += 1