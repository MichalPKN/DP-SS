import torch
import torch.nn as nn

from ss_baselines.av_nav.models.visual_cnn import layer_init


class SpatialDepthEncoder(nn.Module):
    def __init__(self, observation_space, output_size):
        super().__init__()
        if "depth" not in observation_space.spaces:
            raise ValueError("Stereo-aware fusion requires a depth observation.")

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=8, stride=4),
            nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(True),
            nn.Conv2d(64, 32, kernel_size=3, stride=1),
            nn.ReLU(True),
            nn.Conv2d(32, output_size, kernel_size=1),
        )
        layer_init(self.cnn)

    def forward(self, observations):
        depth = observations["depth"].permute(0, 3, 1, 2)
        features = self.cnn(depth)
        return features.flatten(2).transpose(1, 2)


class AudioGuidedVisualFusion(nn.Module):
    def __init__(self, hidden_size, num_heads=8):
        super().__init__()
        self.visual_attention = nn.MultiheadAttention(
            hidden_size, num_heads=num_heads, batch_first=True
        )
        self.audio_visual_attention = nn.MultiheadAttention(
            hidden_size, num_heads=num_heads, batch_first=True
        )
        self.visual_norm = nn.LayerNorm(hidden_size)
        self.fusion_norm = nn.LayerNorm(hidden_size)
        self.modality_gate = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, audio_features, visual_tokens):
        visual_context, _ = self.visual_attention(
            visual_tokens,
            visual_tokens,
            visual_tokens,
            need_weights=False,
        )
        visual_tokens = self.visual_norm(visual_tokens + visual_context)

        audio_query = audio_features.unsqueeze(1)
        attended_visual, _ = self.audio_visual_attention(
            audio_query,
            visual_tokens,
            visual_tokens,
            need_weights=False,
        )
        attended_visual = attended_visual.squeeze(1)

        gate = torch.sigmoid(
            self.modality_gate(
                torch.cat([audio_features, attended_visual], dim=1)
            )
        )
        fused = gate * audio_features + (1.0 - gate) * attended_visual
        return self.fusion_norm(fused)
