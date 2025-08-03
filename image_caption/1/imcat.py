import math

import torch
from torch import nn
from torch.nn import MultiheadAttention as MHA
from torchvision import models


class ResNet50WithFinetuning(nn.Module):
    def __init__(self, d_model=512, freeze_layers=5):
        super().__init__()
        self.resnet50 = models.resnet50(pretrained=False)

        # Замораживаем параметры, кроме последнего блока
        for param in self.resnet50.parameters():
            param.requires_grad = False
        for param in self.resnet50.layer4.parameters():
            param.requires_grad = True

        # Проекционный слой
        self.proj = nn.Conv2d(2048, d_model, kernel_size=1)

    def forward(self, x):
        # Извлекаем выходы из layer4
        x = self.resnet50.conv1(x)
        x = self.resnet50.bn1(x)
        x = self.resnet50.relu(x)
        x = self.resnet50.maxpool(x)

        x = self.resnet50.layer1(x)
        x = self.resnet50.layer2(x)
        x = self.resnet50.layer3(x)
        features = self.resnet50.layer4(x)  # Теперь здесь будет размерность [B, 2048, H, W]
        img_emb = self.proj(features)  # [B, d_model, 1, 1]
        return img_emb


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)  # [max_len, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))  # [d_model//2]

        pe = torch.zeros(max_len, d_model)  # [max_len, d_model]
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # [1, max_len, d_model], чтобы потом можно было broadcast
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch_size, seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return x


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.2):
        super().__init__()
        self.cross_attn = MHA(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x, context):
        # Cross-attention
        attn_out, _ = self.cross_attn(
            query=x,
            key=context,
            value=context
        )
        x = x + attn_out
        x = self.norm(x)
        
        # FFN
        x = x + self.ffn(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.2):
        super().__init__()
        self.mha = MHA(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x, attn_mask=None):
        # Self-attention
        attn_output, _ = self.mha(x, x, x, attn_mask=attn_mask)
        x = x + attn_output
        x = self.norm1(x)
        
        # FFN
        ffn_output = self.ffn(x)
        x = x + ffn_output
        x = self.norm2(x)
        
        return x


class ImCaT(nn.Module):
    def __init__(self, d_model=512, vocab_size=8000, num_layers=5, nhead=8, num_img_tokens=64):
        super().__init__()
        self.d_model = d_model
        self.num_img_tokens = num_img_tokens

        self.text_embedding = nn.Embedding(vocab_size, d_model)
        self.text_pos_enc = PositionalEncoding(d_model)

        self.resnet50_finetuned = ResNet50WithFinetuning(d_model=d_model)

        self.decoder_blocks = nn.ModuleList([
            nn.ModuleList([
                CrossAttentionBlock(d_model, nhead),
                TransformerBlock(d_model, nhead)
            ])
            for _ in range(num_layers)
        ])

        self.lm_head = nn.Linear(d_model, vocab_size)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            
    def generate(self, img_emb, max_length=50, img=None):
        if img is not None:
            img_emb = self.get_img_embedding(img)
        
        device = next(self.parameters()).device
        batch_size = img_emb.size(0)

        bos_token_id = 0
        eos_token_id = 2

        generated = torch.full((batch_size, 1), bos_token_id, dtype=torch.long, device=device)
        img_emb = img_emb.to(device)

        for _ in range(max_length - 1):
            with torch.no_grad():
                logits = self(generated, img_emb=img_emb)
            next_token_logits = logits[:, -1, :]
            next_tokens = next_token_logits.argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_tokens], dim=1)

            if eos_token_id != -1 and (next_tokens == eos_token_id).all():
                break

        generated_tokens = []
        for seq in generated:
            token_ids = seq.tolist()
            if eos_token_id != -1 and eos_token_id in token_ids:
                token_ids = token_ids[:token_ids.index(eos_token_id)]
            if bos_token_id in token_ids:
                token_ids = token_ids[1:]
            generated_tokens.append(token_ids)

        return generated_tokens

    def forward(self, text_tokens, img=None, img_emb=None):
        B, T = text_tokens.size()

        if img_emb is None:
            img_emb = self.get_img_embedding(img)

        # img_emb теперь имеет размерность [B, d_model, 7, 7], мы хотим передать эти пространственные признаки

        # Изменение формы для cross-attention, чтобы работать с каждым пикселем как с отдельным токеном
        img_emb = img_emb.flatten(2).transpose(1, 2)  # [B, 49, d_model] (7x7=49 "токенов")

        text_emb = self.text_embedding(text_tokens)
        text_emb = self.text_pos_enc(text_emb)

        causal_mask = torch.triu(torch.ones(T, T, device=text_tokens.device), diagonal=1).bool()

        x = text_emb
        for cross_attn, transformer in self.decoder_blocks:
            x = cross_attn(x, img_emb)  # Здесь img_emb будет использован как контекстный (с пространственными признаками)
            x = transformer(x, attn_mask=causal_mask)

        logits = self.lm_head(x)
        return logits

    def get_img_embedding(self, img):
        return self.resnet50_finetuned(img)