"""Task and contrastive training objectives for public-data FSKD teachers."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class TeacherObjective(nn.Module):
    def __init__(self, model, spec):
        super().__init__()
        self.model = model
        self.channel = spec['channel']
        self.classification = spec['dataset'] == 'classification'
        config = spec.get('teacher_config', {})
        self.alpha = config.get('alpha', 1.)
        self.weight = .1 if self.classification else config.get('contrast_weight', .05)
        self.temperature = config.get('contrast_temperature', .1)
        self.project = nn.Sequential(nn.Linear(32, 32), nn.GELU())

    def classification_view(self, wave, indices):
        encoder = self.model.encoder
        hidden = encoder.conv_norm_first(wave)
        hidden = encoder.conv2(F.gelu(encoder.conv_norm1(encoder.conv1(hidden))))
        hidden = hidden.gather(1, indices[..., None].expand_as(hidden))
        available = wave[:, self.channel:self.channel + 1]
        hidden = torch.cat((encoder.conv3(hidden), available), dim=1)
        hidden = encoder.input_norm(hidden).transpose(1, 2)
        for recurrent, norm in zip(encoder.gru_layers, encoder.norm_layers):
            feature, _ = recurrent(hidden)
            feature = norm(feature.transpose(1, 2)).transpose(1, 2)
            hidden = encoder.dropout(feature)
        return encoder.output_norm(encoder.fc(feature[:, -1]))

    def regression_view(self, wave, weights):
        wave = self.model.input_pool(wave)
        mixed = self.model.merge(self.model.excite(wave) * weights.unsqueeze(-1))
        available = wave[:, self.channel:self.channel + 1]
        feature, _ = self.model.encoder(torch.cat((mixed, available), dim=1))
        return self.model.head(feature), feature

    def forward(self, x, y):
        if self.classification:
            indices = torch.randint(8, (2, len(x), 8), device=x.device)
            first, second = (self.classification_view(x, index) for index in indices.unbind(0))
            task = F.cross_entropy(self.model.decoder(first), y)
        else:
            distribution = torch.distributions.Dirichlet(x.new_full((4,), self.alpha), validate_args=False)
            weights = distribution.sample((2, len(x))) * 4.
            (p1, first), (p2, second) = (self.regression_view(x, view) for view in weights.unbind(0))
            task = (F.mse_loss(p1, y) + F.mse_loss(p2, y)) / 2.
        first = F.normalize(self.project(first), dim=-1)
        second = F.normalize(self.project(second), dim=-1)
        similarities = (first @ second.T) / self.temperature
        pairs = torch.arange(len(x), device=x.device)
        contrast = (F.cross_entropy(similarities, pairs) + F.cross_entropy(similarities.T, pairs)) / 2.
        return task + self.weight * contrast


def learning_rate(epoch, epochs, classification, initial):
    if classification:
        return initial * .8 ** ((epoch - 1) // 200)
    return initial * (.55 + .45 * math.cos(math.pi * (epoch - 1) / epochs))
