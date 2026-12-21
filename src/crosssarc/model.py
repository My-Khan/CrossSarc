"""CrossSarc: two XLM-R encoders joined by bidirectional cross-attention (Section 5.4)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


def load_encoder_fp32(name_or_dir):
    try:
        return AutoModel.from_pretrained(name_or_dir, dtype=torch.float32)
    except TypeError:
        return AutoModel.from_pretrained(name_or_dir, torch_dtype=torch.float32)


class CrossSarcModel(nn.Module):
    def __init__(self, encoder_name="xlm-roberta-base", proj_dim=256, num_labels=2,
                 dropout=0.1, num_heads=8):
        super().__init__()
        self.urdu_encoder = load_encoder_fp32(encoder_name)
        self.roman_encoder = load_encoder_fp32(encoder_name)
        hidden = self.urdu_encoder.config.hidden_size
        # Each script's [CLS] vector attends over the full token sequence of the other script.
        self.cross_attn_u2r = nn.MultiheadAttention(embed_dim=hidden, num_heads=num_heads, batch_first=True)
        self.cross_attn_r2u = nn.MultiheadAttention(embed_dim=hidden, num_heads=num_heads, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(hidden * 4, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.projection = nn.Sequential(nn.Linear(hidden, proj_dim), nn.ReLU())
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_labels))

    def forward(self, urdu_input_ids, urdu_attention_mask, roman_input_ids, roman_attention_mask):
        u_out = self.urdu_encoder(input_ids=urdu_input_ids, attention_mask=urdu_attention_mask).last_hidden_state
        r_out = self.roman_encoder(input_ids=roman_input_ids, attention_mask=roman_attention_mask).last_hidden_state
        u_cls, r_cls = u_out[:, 0:1, :], r_out[:, 0:1, :]
        attn_u, _ = self.cross_attn_u2r(query=u_cls, key=r_out, value=r_out,
                                        key_padding_mask=(roman_attention_mask == 0))
        attn_r, _ = self.cross_attn_r2u(query=r_cls, key=u_out, value=u_out,
                                        key_padding_mask=(urdu_attention_mask == 0))
        u_cls, r_cls = u_cls.squeeze(1), r_cls.squeeze(1)
        fused = self.fusion(torch.cat([u_cls, r_cls, attn_u.squeeze(1), attn_r.squeeze(1)], dim=-1))
        logits = self.classifier(fused)
        return logits, self.projection(u_cls), self.projection(r_cls)


def supervised_contrastive_loss(proj_u, proj_r, labels, temperature=0.07):
    features = torch.cat([F.normalize(proj_u.float(), dim=1), F.normalize(proj_r.float(), dim=1)], dim=0)
    labels2 = torch.cat([labels, labels], dim=0)
    sim = torch.matmul(features, features.T) / temperature
    self_mask = torch.eye(sim.size(0), device=sim.device, dtype=torch.bool)
    sim = sim.masked_fill(self_mask, torch.finfo(sim.dtype).min)
    pos_mask = (labels2.unsqueeze(0) == labels2.unsqueeze(1)) & (~self_mask)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_count = pos_mask.sum(1).clamp(min=1)
    return (-(log_prob * pos_mask).sum(1) / pos_count).mean()


def consistency_loss(proj_u, proj_r):
    return F.mse_loss(proj_u.float(), proj_r.float())


def total_loss(logits, proj_u, proj_r, labels, cfg, aux_scale=1.0):
    ce = F.cross_entropy(logits.float(), labels, label_smoothing=cfg.label_smoothing)
    con = supervised_contrastive_loss(proj_u, proj_r, labels, cfg.contrastive_temperature)
    cons = consistency_loss(proj_u, proj_r)
    loss = ce + aux_scale * (cfg.lambda_contrastive * con + cfg.lambda_consistency * cons)
    return loss, {"ce": ce.item(), "contrastive": con.item(), "consistency": cons.item()}
