#!/usr/bin/env python3

# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import torch
import torch.nn as nn

from ss_baselines.common.utils import Flatten
from ss_baselines.av_nav.models.visual_cnn import conv_output_dim, layer_init


class AudioCNN(nn.Module):
    r"""A Simple 3-Conv CNN for processing audio spectrogram

    Args:
        observation_space: The observation_space of the agent
        output_size: The size of the embedding vector
    """

    def __init__(self, observation_space, output_size):
        super().__init__()
        self._n_input_audio = observation_space.spaces["spectrogram"].shape[2]

        cnn_dims = np.array(
            observation_space.spaces["spectrogram"].shape[:2], dtype=np.float32
        )

        if cnn_dims[0] < 30 or cnn_dims[1] < 30:
            self._cnn_layers_kernel_size = [(5, 5), (3, 3), (3, 3)]
            self._cnn_layers_stride = [(2, 2), (2, 2), (1, 1)]
        else:
            self._cnn_layers_kernel_size = [(8, 8), (4, 4), (3, 3)]
            self._cnn_layers_stride = [(4, 4), (2, 2), (1, 1)]

        for kernel_size, stride in zip(
            self._cnn_layers_kernel_size, self._cnn_layers_stride
        ):
            cnn_dims = conv_output_dim(
                dimension=cnn_dims,
                padding=np.array([0, 0], dtype=np.float32),
                dilation=np.array([1, 1], dtype=np.float32),
                kernel_size=np.array(kernel_size, dtype=np.float32),
                stride=np.array(stride, dtype=np.float32),
            )

        self.cnn = nn.Sequential(
            nn.Conv2d(
                in_channels=self._n_input_audio,
                out_channels=32,
                kernel_size=self._cnn_layers_kernel_size[0],
                stride=self._cnn_layers_stride[0],
            ),
            nn.ReLU(True),
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=self._cnn_layers_kernel_size[1],
                stride=self._cnn_layers_stride[1],
            ),
            nn.ReLU(True),
            nn.Conv2d(
                in_channels=64,
                out_channels=32,
                kernel_size=self._cnn_layers_kernel_size[2],
                stride=self._cnn_layers_stride[2],
            ),
            #  nn.ReLU(True),
            Flatten(),
            nn.Linear(32 * cnn_dims[0] * cnn_dims[1], output_size),
            nn.ReLU(True),
        )

        layer_init(self.cnn)

    def forward(self, observations):
        cnn_input = []

        audio_observations = observations["spectrogram"]
        # permute tensor to dimension [BATCH x CHANNEL x HEIGHT X WIDTH]
        audio_observations = audio_observations.permute(0, 3, 1, 2)
        cnn_input.append(audio_observations)

        cnn_input = torch.cat(cnn_input, dim=1)

        return self.cnn(cnn_input)


class StereoAwareAudioCNN(nn.Module):
    def __init__(self, observation_space, output_size):
        super().__init__()
        spectrogram_shape = observation_space.spaces["spectrogram"].shape
        if spectrogram_shape[2] != 4:
            raise ValueError(
                "Stereo-aware audio expects four spectrogram channels "
                "(left/right magnitude and IPD cosine/sine)."
            )

        cnn_dims = np.array(spectrogram_shape[:2], dtype=np.float32)
        if cnn_dims[0] < 30 or cnn_dims[1] < 30:
            kernel_sizes = [(5, 5), (3, 3), (3, 3)]
            strides = [(2, 2), (2, 2), (1, 1)]
        else:
            kernel_sizes = [(8, 8), (4, 4), (3, 3)]
            strides = [(4, 4), (2, 2), (1, 1)]

        def make_stem(in_channels):
            return nn.Sequential(
                nn.Conv2d(
                    in_channels, 32, kernel_size=kernel_sizes[0],
                    stride=strides[0]
                ),
                nn.ReLU(True),
                nn.Conv2d(
                    32, 64, kernel_size=kernel_sizes[1], stride=strides[1]
                ),
                nn.ReLU(True),
                nn.Conv2d(
                    64, 32, kernel_size=kernel_sizes[2], stride=strides[2]
                ),
                nn.ReLU(True),
            )

        self.ear_stem = make_stem(1)
        self.phase_stem = make_stem(2)
        self.stereo_attention = nn.MultiheadAttention(
            embed_dim=32, num_heads=4, batch_first=True
        )
        self.stereo_norm = nn.LayerNorm(32)
        self.projection = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1),
            nn.ReLU(True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, output_size),
            nn.ReLU(True),
        )

        for module in (self.ear_stem, self.phase_stem, self.projection):
            layer_init(module)

    def forward(self, observations):
        spectrogram = observations["spectrogram"].permute(0, 3, 1, 2)
        left = self.ear_stem(spectrogram[:, 0:1])
        right = self.ear_stem(spectrogram[:, 1:2])
        phase = self.phase_stem(spectrogram[:, 2:4])

        left_tokens = left.flatten(2).transpose(1, 2)
        right_tokens = right.flatten(2).transpose(1, 2)
        attended, _ = self.stereo_attention(
            query=left_tokens,
            key=right_tokens,
            value=right_tokens,
            need_weights=False,
        )
        attended = self.stereo_norm(left_tokens + attended)
        attended = attended.transpose(1, 2).reshape_as(left)

        stereo_features = torch.cat(
            [left, right, attended, phase], dim=1
        )
        return self.projection(stereo_features)
