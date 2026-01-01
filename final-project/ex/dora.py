import torch
import torch.nn as nn
import torch.nn.functional as F

from functools import partial

from bert import BertModel


class LoRAConfig(object):
    ft_type = "dora"

    def __init__(self,
                 in_dim: int=768,
                 out_dim: int=768,   # 768 / 12 = 64
                 single_head_dim: int=12,
                 rank: int=8,
                 target_layer=None):
        if target_layer is None:
            target_layer = ["query", "key", "value"]
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.single_head_dim = single_head_dim
        self.rank = rank    # 12个头，每个头64维度，按头分配低秩矩阵，这里取默认值8
        self.target_layer = target_layer


class LoRALayer(nn.Module):
    config_class = LoRAConfig

    def __init__(self, config: LoRAConfig):
        super(LoRALayer, self).__init__()
        std = 1 / torch.sqrt(torch.tensor(config.rank).float())
        self.A = nn.Parameter(torch.randn(config.in_dim, config.rank) * std)
        self.B = nn.Parameter(torch.zeros(config.rank, config.out_dim))

        self.config = config

    def forward(self, x):
        out = x @ self.A @ self.B

        return out


class LinearWithDoRA(nn.Module):
    config_class = LoRAConfig

    def __init__(self, linear, config: LoRAConfig):
        super(LinearWithDoRA, self).__init__()

        self.config = config
        self.linear = linear
        self.num_heads = config.in_dim // config.single_head_dim
        self.lora_layer = LoRALayer(config)
        self.m = nn.Parameter(torch.randn(1, self.num_heads, config.single_head_dim))

    def forward(self, x: torch.Tensor):
        bs, seq_len, hidden_size = x.shape
        single_head_dim = self.config.single_head_dim

        lora_out = self.lora_layer(x)  # [bs, seq_len, 768]
        lora_out = lora_out.view(bs, seq_len, self.num_heads, single_head_dim)   # [bs, seq_len, 12, 64]

        original_out = self.linear(x).view(bs, seq_len, self.num_heads, single_head_dim)
        combined_out = lora_out + original_out
        combined_norm = combined_out.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        dora_out = combined_out * self.m / combined_norm
        dora_out = dora_out.view(bs, seq_len, hidden_size)

        return dora_out


class LinearWithLoRA(nn.Module):
    config_class = LoRAConfig

    def __init__(self, linear, config):
        super(LinearWithLoRA).__init__()

        self.linear = linear
        self.lora = LoRALayer(config)

    def forward(self, x: torch.Tensor):
        out = self.linear(x) + self.lora(x)

        return out


class BERTWithDoRA(nn.Module):
    def __init__(self, train_config):
        super(BERTWithDoRA, self).__init__()
        self.train_config = train_config
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        assert (self.train_config.fine_tune_mode == 'last-linear-layer')

        hidden_size = self.bert.config.hidden_size                  # 768
        # num_hidden_layers = self.bert.config.num_hidden_layers      # 12
        num_attention_heads = self.bert.config.num_attention_heads  # 12
        outdim_per_head = hidden_size // num_attention_heads         # 768 / 12 = 64

        target_layer = ["query", "key", "value"]
        self.lora_config = LoRAConfig(
            in_dim=hidden_size,
            out_dim=hidden_size,
            single_head_dim=outdim_per_head,
            target_layer=target_layer,
            rank=8
        )
        dora_func = partial(LinearWithDoRA, config=self.lora_config)

        for param in self.bert.parameters():
            param.requires_grad_(False)

        for layer in self.bert.bert_layers:
            if "query" in self.lora_config.target_layer:
                layer.self_attention.query = dora_func(layer.self_attention.query)
            if "key" in self.lora_config.target_layer:
                layer.self_attention.key = dora_func(layer.self_attention.key)
            if "value" in self.lora_config.target_layer:
                layer.self_attention.value = dora_func(layer.self_attention.value)

        self.sst_head = nn.Linear(train_config.hidden_size, train_config.num_labels)
        self.sst_dropout = nn.Dropout(train_config.hidden_dropout_prob)

        self.para_head = nn.Linear(train_config.hidden_size * 2, 1)  # 2 classify
        self.para_dropout = nn.Dropout(train_config.hidden_dropout_prob)

        self.sts_head = nn.Linear(train_config.hidden_size * 2, 1)  # regression
        self.sts_dropout = nn.Dropout(train_config.hidden_dropout_prob)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids, attention_mask)
        cls_embed = outputs['pooler_output']

        return cls_embed

    def predict_sentiment(self, input_ids, attention_mask):
        cls_embed = self.forward(input_ids, attention_mask)
        cls_embed = self.sst_dropout(cls_embed)
        sst_logits = self.sst_head(cls_embed)

        return sst_logits

    def predict_paraphrase(self,
                           input_ids_1, attention_mask_1,
                           input_ids_2, attention_mask_2):
        cls_embed1 = self.forward(input_ids_1, attention_mask_1)
        cls_embed2 = self.forward(input_ids_2, attention_mask_2)
        cls_embed = torch.cat([cls_embed1, cls_embed2], dim=-1)
        cls_embed = self.para_dropout(cls_embed)
        para_logits = self.para_head(cls_embed)

        return para_logits

    def predict_similarity(self,
                           input_ids_1, attention_mask_1,
                           input_ids_2, attention_mask_2):
        cls_embed1 = self.forward(input_ids_1, attention_mask_1)
        cls_embed2 = self.forward(input_ids_2, attention_mask_2)
        cls_embed = torch.cat([cls_embed1, cls_embed2], dim=-1)
        cls_embed = self.sts_dropout(cls_embed)
        sts_logits = self.sts_head(cls_embed)

        return sts_logits