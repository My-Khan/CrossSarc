"""Training configuration for CrossSarc.

Defaults follow Table 12 of the paper. The single-run headline result (E6, seed 42)
was produced with ``epochs=10`` (see notebooks/crosssarc_E6_headline_kaggle.ipynb);
the three-seed check used ``epochs=6``. Pass ``--epochs`` to reproduce either.
"""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    data_path: str = "data/SarcasmDT.csv"
    output_dir: str = "outputs/CrossSarc/E6"
    encoder_name: str = "xlm-roberta-base"
    max_len: int = 128
    lr: float = 2e-5              # encoder learning rate
    head_lr: float = 5e-5         # cross-attention, fusion and classifier
    batch_size: int = 4
    grad_accum_steps: int = 8     # effective batch size 32
    epochs: int = 6
    weight_decay: float = 0.01
    patience: int = 3
    scheduler: str = "cosine"
    warmup_frac: float = 0.1
    fp16: bool = True
    seed: int = 42
    lambda_contrastive: float = 0.5
    lambda_consistency: float = 0.5
    contrastive_temperature: float = 0.07
    label_smoothing: float = 0.05
    aux_loss_warmup_frac: float = 0.3
    proj_dim: int = 256
    num_attention_heads: int = 8
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)
