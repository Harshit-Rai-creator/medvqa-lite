"""
Model architecture for MedVQALite — Phase 1 (closed yes/no questions).

Vision encoder: ViT-B/16 (frozen)
Text encoder:   PubMedBERT + LoRA (r=4, query/value)
Fusion:         Bidirectional cross-modal attention + learned gated fusion
Head:           Single logit (sigmoid -> Yes/No)
"""

import torch
import torch.nn as nn


class CrossModalAttention(nn.Module):
    def __init__(self, dim=768, num_heads=8):
        super().__init__()
        self.text_to_image = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True
        )
        self.image_to_text = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, image_embeds, text_embeds, text_padding_mask=None):
        """
        text_padding_mask: bool [batch, text_len], True where the token is
        padding. Without it the image->text branch attends to [PAD] tokens
        (questions are padded to a fixed length).
        """
        tv_out, _ = self.text_to_image(
            query=text_embeds, key=image_embeds, value=image_embeds
        )
        tv_out = self.norm1(text_embeds + tv_out)

        vt_out, _ = self.image_to_text(
            query=image_embeds, key=text_embeds, value=text_embeds,
            key_padding_mask=text_padding_mask,
        )
        vt_out = self.norm2(image_embeds + vt_out)

        cls_tv = tv_out[:, 0, :]
        cls_vt = vt_out[:, 0, :]
        return cls_tv, cls_vt


class GatedFusion(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.gate = nn.Linear(dim * 2, 2)
        self.dropout = nn.Dropout(0.3)
        self.norm = nn.LayerNorm(dim)

    def forward(self, cls_tv, cls_vt):
        combined = torch.cat([cls_tv, cls_vt], dim=-1)
        gates = torch.sigmoid(self.gate(combined))
        alpha = gates[:, 0:1]
        beta = gates[:, 1:2]

        fused = alpha * cls_tv + beta * cls_vt
        fused = self.dropout(fused)
        fused = self.norm(fused)
        return fused, alpha, beta


class ClosedHead(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.fc = nn.Linear(dim, 1)

    def forward(self, fused):
        return self.fc(fused)


class MedVQALite(nn.Module):
    """
    ablate: None (full model), "no_image" (image embeddings zeroed) or
    "no_text" (question embeddings zeroed). The ablations give the
    question-only / image-only baselines needed to show the model uses
    both modalities.
    """

    def __init__(self, vit, pubmedbert_lora, ablate=None):
        super().__init__()
        if ablate not in (None, "no_image", "no_text"):
            raise ValueError(f"unknown ablate option: {ablate!r}")
        self.ablate = ablate
        self.vit = vit
        self.vit.eval()
        self.text_encoder = pubmedbert_lora

        self.cross_attn = CrossModalAttention(dim=768, num_heads=8)
        self.fusion = GatedFusion(dim=768)
        self.closed_head = ClosedHead(dim=768)

    def train(self, mode=True):
        super().train(mode)
        self.vit.eval()  # vision encoder always stays frozen
        return self

    def forward(self, pixel_values, input_ids, attention_mask):
        with torch.no_grad():
            image_out = self.vit(pixel_values=pixel_values)
        image_embeds = image_out.last_hidden_state

        text_out = self.text_encoder(
            input_ids=input_ids, attention_mask=attention_mask
        )
        text_embeds = text_out.last_hidden_state

        if self.ablate == "no_image":
            image_embeds = torch.zeros_like(image_embeds)
        elif self.ablate == "no_text":
            text_embeds = torch.zeros_like(text_embeds)

        cls_tv, cls_vt = self.cross_attn(
            image_embeds, text_embeds, text_padding_mask=(attention_mask == 0)
        )
        fused, alpha, beta = self.fusion(cls_tv, cls_vt)
        closed_logit = self.closed_head(fused)

        return closed_logit, alpha, beta
