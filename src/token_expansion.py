import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# Config
# =========================
class ExpansionConfig:
    def __init__(
        self,
        target_layers=(6,),
        r=8,
        s=2,
        alpha=0.01,
        track_tokens=False,
        scale_by_sqrt_s=False,
    ):
        self.target_layers = list(target_layers)
        self.r = int(r)
        self.s = int(s)
        self.alpha = float(alpha)
        self.track_tokens = bool(track_tokens)
        self.scale_by_sqrt_s = bool(scale_by_sqrt_s)


# =========================
# Adapter
# =========================
class TokenExpansionAdapter(nn.Module):
    def __init__(self, dim, s, scale_by_sqrt_s=False):
        super().__init__()
        self.s = s
        self.scale_by_sqrt_s = scale_by_sqrt_s

        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            ) for _ in range(s)
        ])

        self.slot = nn.Parameter(torch.randn(s, dim) * 0.02)

    def forward(self, x):
        # x: [B, r, D]
        outs = []
        for j in range(self.s):
            t = x + self.mlps[j](x) + self.slot[j]
            if self.scale_by_sqrt_s:
                t = t / (self.s ** 0.5)
            outs.append(t)

        groups = torch.stack(outs, dim=2)      # [B, r, s, D]
        out = groups.view(x.shape[0], -1, x.shape[-1])  # [B, r*s, D]
        return out, groups


# =========================
# Diversity Loss
# =========================
def diversity_loss(groups):
    # groups: [B, r, s, D]
    groups = F.normalize(groups, dim=-1)
    B, r, s, D = groups.shape

    if s <= 1:
        return groups.new_tensor(0.0)

    loss = 0.0
    cnt = 0
    for j in range(s):
        for k in range(j + 1, s):
            loss = loss + (groups[:, :, j] * groups[:, :, k]).sum(-1).mean()
            cnt += 1
    return loss / max(cnt, 1)


# =========================
# Utils
# =========================
def batched_index_select(x, idx):
    # x: [B, N, D], idx: [B, r]
    B, N, D = x.shape
    idx_expanded = idx.unsqueeze(-1).expand(-1, -1, D)
    return torch.gather(x, 1, idx_expanded)


def remove_indices(x, idx):
    # x: [B, N, D], idx: [B, r]
    B, N, D = x.shape
    mask = torch.ones(B, N, dtype=torch.bool, device=x.device)
    mask.scatter_(1, idx, False)

    out = []
    for b in range(B):
        out.append(x[b][mask[b]])
    return torch.stack(out, dim=0)  # [B, N-r, D]


def update_tracking(A, idx, s):
    # A: [B, N_cur, N_orig]
    # idx: [B, r]
    # return: [B, N_new, N_orig]
    B, N, M = A.shape
    selected = batched_index_select(A, idx)            # [B, r, M]
    expanded = selected.unsqueeze(2).repeat(1, 1, s, 1)  # [B, r, s, M]
    expanded = expanded.view(B, -1, M)                 # [B, r*s, M]
    remain = remove_indices(A, idx)                    # [B, N-r, M]
    return torch.cat([remain, expanded], dim=1)        # [B, (N-r)+r*s, M]


# =========================
# Wrapper (HF ViT)
# =========================
class ViTWithExpansion(nn.Module):
    """
    Wraps a Hugging Face ViTForImageClassification model.
    Performs: Attention -> Split -> FFN at selected layers.
    """
    def __init__(self, hf_model, config: ExpansionConfig):
        super().__init__()
        self.model = hf_model
        self.config = config

        dim = hf_model.config.hidden_size
        self.adapters = nn.ModuleDict({
            str(i): TokenExpansionAdapter(
                dim, config.s, scale_by_sqrt_s=config.scale_by_sqrt_s
            ) for i in config.target_layers
        })

        self._last_tracking = None  # for optional inspection

    def forward(self, pixel_values, labels=None, return_tracking=False):
        # ---- embeddings ----
        x = self.model.vit.embeddings(pixel_values)  # [B, N, D]
        B, N, D = x.shape

        # tracking matrix over non-CLS tokens
        if self.config.track_tokens:
            # exclude CLS -> initial N_orig = N-1
            N_orig = N - 1
            A = torch.eye(N_orig, device=x.device).unsqueeze(0).repeat(B, 1, 1)
        else:
            A = None

        total_div = 0.0

        # ---- encoder ----
        for i, layer in enumerate(self.model.vit.encoder.layer):

            # ---- Attention (PRE-NORM) ----
            x_norm = layer.layernorm_before(x)

            attn_outputs = layer.attention(
                x_norm,
                output_attentions=True
            )

            attn_out = attn_outputs[0]
            attn_weights = attn_outputs[1]

            x = x + attn_out

            # ---- Token Expansion (CORRECT PLACE) ----
            if i in self.config.target_layers:

                cls = x[:, :1]
                tokens = x[:, 1:]

                cls_attn = attn_weights[:, :, 0, 1:].mean(dim=1)

                r = min(self.config.r, tokens.shape[1])
                idx = cls_attn.topk(r, dim=1).indices

                selected = batched_index_select(tokens, idx)

                adapter = self.adapters[str(i)]
                expanded, groups = adapter(selected)

                total_div += diversity_loss(groups)

                tokens_remain = remove_indices(tokens, idx)
                tokens = torch.cat([tokens_remain, expanded], dim=1)

                x = torch.cat([cls, tokens], dim=1)

            # ---- FFN (PRE-NORM) ----
            x_norm2 = layer.layernorm_after(x)

            mlp_out = layer.intermediate(x_norm2)
            x = layer.output(mlp_out, x)

        # ---- head ----
        x = self.model.vit.layernorm(x)
        cls = x[:, 0]
        logits = self.model.classifier(cls)

        if labels is not None:
            loss_task = F.cross_entropy(logits, labels)
            loss = loss_task + self.config.alpha * total_div
            if return_tracking:
                return logits, loss, A
            return logits, loss

        if return_tracking:
            return logits, A
        return logits


# =========================
# Public API
# =========================
def inject_token_expansion(hf_model, config: ExpansionConfig):
    return ViTWithExpansion(hf_model, config)