import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig


class RewardModel(nn.Module):
    def __init__(self, model_name="distilroberta-base"):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.config.hidden_size
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # use [CLS] token representation
        pooled = out.last_hidden_state[:, 0]
        score = self.value_head(pooled).squeeze(-1)
        return score
