import torch
import torch.nn as nn
from bert import BertModel


class MultitaskBERT(nn.Module):
    def __init__(self, config):
        super(MultitaskBERT, self).__init__(config)
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        # last-linear-layer mode does not require updating BERT paramters.
        assert config.fine_tune_mode in ["last-linear-layer", "full-model"]
        for param in self.bert.parameters():
            if config.fine_tune_mode == 'last-linear-layer':
                param.requires_grad = False
            elif config.fine_tune_mode == 'full-model':
                param.requires_grad = True
        # You will want to add layers here to perform the downstream tasks.
        ### TODO
        self.sst_head = nn.Linear(config.hidden_size, config.num_labels)
        self.sst_dropout = nn.Dropout(config.hidden_dropout_prob)

        self.para_head = nn.Linear(config.hidden_size * 2, 1)  # 2 classify
        self.para_dropout = nn.Dropout(config.hidden_dropout_prob)

        self.sts_head = nn.Linear(config.hidden_size * 2, 1)  # regression
        self.sts_dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids, attention_mask):
        """Takes a batch of sentences and produces embeddings for them."""
        # The final BERT embedding is the hidden state of [CLS] token (the first token)
        # Here, you can start by just returning the embeddings straight from BERT.
        # When thinking of improvements, you can later try modifying this
        # (e.g., by adding other layers).
        ### TODO
        outputs = self.bert(input_ids, attention_mask)
        cls_embed = outputs['pooler_output']

        return cls_embed

    def predict_sentiment(self, input_ids, attention_mask):
        """Given a batch of sentences, outputs logits for classifying sentiment.
                There are 5 sentiment classes:
                (0 - negative, 1- somewhat negative, 2- neutral, 3- somewhat positive, 4- positive)
                Thus, your output should contain 5 logits for each sentence.
                """
        ### TODO
        cls_embed = self.forward(input_ids, attention_mask)
        cls_embed = self.sst_dropout(cls_embed)
        sst_logits = self.sst_head(cls_embed)

        return sst_logits

    def predict_paraphrase(self,
                           input_ids_1, attention_mask_1,
                           input_ids_2, attention_mask_2):
        """Given a batch of pairs of sentences, outputs a single logit for predicting whether they are paraphrases.
                Note that your output should be unnormalized (a logit); it will be passed to the sigmoid function
                during evaluation.
                """
        ### TODO
        cls_embed1 = self.forward(input_ids_1, attention_mask_1)
        cls_embed2 = self.forward(input_ids_2, attention_mask_2)
        cls_embed = torch.cat([cls_embed1, cls_embed2], dim=-1)
        cls_embed = self.para_dropout(cls_embed)
        para_logits = self.para_head(cls_embed)

        return para_logits

    def predict_similarity(self,
                           input_ids_1, attention_mask_1,
                           input_ids_2, attention_mask_2):
        """Given a batch of pairs of sentences, outputs a single logit corresponding to how similar they are.
                Note that your output should be unnormalized (a logit).
                """
        ### TODO
        cls_embed1 = self.forward(input_ids_1, attention_mask_1)
        cls_embed2 = self.forward(input_ids_2, attention_mask_2)
        cls_embed = torch.cat([cls_embed1, cls_embed2], dim=-1)
        cls_embed = self.sts_dropout(cls_embed)
        sts_logits = self.sts_head(cls_embed)

        return sts_logits
