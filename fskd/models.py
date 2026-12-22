"""Public classification and regression encoders and heads."""

import torch
from torch import nn
from torch.nn import functional as F


class MultiLayerGRUEncoder(nn.Module):

    def __init__(self, in_chans=1, hidden=32, num_layers=2, dropout=0.2, output_dim=32, ty=False, seq_len=200, if_test=False):
        super().__init__()
        self.num_layers = num_layers
        self.seq_len = seq_len
        self.gru_layers = nn.ModuleList()
        self.norm_layers = nn.ModuleList()
        self.input_norm = nn.BatchNorm1d(in_chans)
        for i in range(num_layers):
            input_size = in_chans if i == 0 else hidden
            gru = nn.GRU(input_size=input_size, hidden_size=hidden, num_layers=1, batch_first=True, dropout=0)
            self.gru_layers.append(gru)
            norm = nn.BatchNorm1d(hidden)
            self.norm_layers.append(norm)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, output_dim)
        self.output_norm = nn.LayerNorm(output_dim)
        self.ty = ty
        self.if_test = if_test
        if ty == True:
            self.conv_norm_first = nn.BatchNorm1d(8)
            self.conv1 = nn.Conv1d(8, 8 * 4, kernel_size=9, stride=1, padding=4, groups=8)
            self.conv_norm1 = nn.BatchNorm1d(8 * 4)
            self.conv2 = nn.Conv1d(8 * 4, 8, kernel_size=9, stride=1, padding=4, groups=8)
            self.conv3 = nn.Conv1d(8, 1, 9, 1, 4)

    def forward(self, x):
        all_layer_outputs = []
        channel_indices = []
        if self.ty == True:
            temp_output_1 = x[:, -1].unsqueeze(1)
            temp_output_0 = x[:, :-1]
            temp_output_0 = self.conv_norm_first(temp_output_0)
            temp_output_0 = F.gelu(self.conv_norm1(self.conv1(temp_output_0)))
            temp_output_0 = self.conv2(temp_output_0)
            temp_output_0 = self.conv3(temp_output_0)
            temp_output = torch.cat([temp_output_0, temp_output_1], 1)
            x = temp_output
        x = self.input_norm(x)
        x = x.transpose(1, 2)
        for i, (gru_layer, norm_layer) in enumerate(zip(self.gru_layers, self.norm_layers)):
            output, h_n = gru_layer(x)
            output = norm_layer(output.transpose(1, 2)).transpose(1, 2)
            all_layer_outputs.append(output)
            x = self.dropout(output)
        last_hidden = all_layer_outputs[-1][:, -1, :]
        output = self.fc(last_hidden)
        output = self.output_norm(output)
        return (output, all_layer_outputs, channel_indices)


class ClassificationDecoder(nn.Module):
    """分类解码器（含多层感知机）[6,11](@ref)"""

    def __init__(self, d_model=32, output_dim=10, dropout=0.1, ty=False):
        super().__init__()
        self.mlp = nn.Sequential(nn.GELU(), nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model // 2, output_dim))

    def forward(self, x):
        x = x.reshape(x.shape[0], -1)
        return self.mlp(x)


class Encoder(nn.Module):

    def __init__(self, backbone='LSTM', channels=1, hidden=32, layers=1, feature_dim=32, dropout=0.2):
        super().__init__()
        self.norm_in = nn.BatchNorm1d(channels)
        recurrent = nn.LSTM if backbone == 'LSTM' else nn.GRU
        self.recurrent = nn.ModuleList([recurrent(channels if i == 0 else hidden, hidden, batch_first=True) for i in range(layers)])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)
        self.feature = nn.Sequential(nn.Linear(hidden, feature_dim), nn.LayerNorm(feature_dim))

    def forward(self, x, taps=()):
        x = self.norm_in(x).transpose(1, 2)
        for i, (rnn, norm) in enumerate(zip(self.recurrent, self.norms)):
            x, _ = rnn(x)
            x = norm(x.transpose(1, 2)).transpose(1, 2)
            attention = x.square().mean(dim=2)
            if i < len(self.recurrent) - 1:
                x = self.dropout(x)
        terminal = self.feature(x[:, -1])
        if taps:
            return (terminal, attention, self.feature(torch.stack([x[:, step] for step in taps], dim=1)))
        return (terminal, attention)


class CompactEncoder(nn.Module):
    """Encode contiguous time-bin level and slope, with a skip path for long transients."""

    def __init__(self, backbone, channels, hidden, layers, bins, dropout):
        super().__init__()
        self.bins = bins
        self.temporal = Encoder(backbone, 2 * channels, hidden, layers, dropout=dropout)
        self.summary = nn.Sequential(nn.Flatten(), nn.Linear(2 * channels * bins, 64), nn.GELU(), nn.Linear(64, 32))
        self.output_norm = nn.LayerNorm(32)

    def forward(self, x):
        segments = x.unflatten(-1, (self.bins, -1))
        level = segments.mean(dim=-1)
        middle = segments.shape[-1] // 2
        slope = segments[..., middle:].mean(dim=-1) - segments[..., :middle].mean(dim=-1)
        sequence = torch.cat([level, 4 * slope], dim=1)
        temporal, attention = self.temporal(sequence)
        return (self.output_norm(temporal + self.summary(sequence)), attention)


class Model(nn.Module):

    def __init__(self, backbone='LSTM', sensor=0, teacher=False, mixing=True, alpha=1.0, hidden=None, layers=None, dropout=0.2):
        super().__init__()
        self.teacher, self.sensor, self.mixing, self.alpha = (teacher, sensor, mixing, alpha)
        self.input_pool = nn.Identity()
        if teacher:
            self.excite = nn.Sequential(nn.BatchNorm1d(4), nn.Conv1d(4, 16, 9, padding=4, groups=4), nn.BatchNorm1d(16), nn.GELU(), nn.Conv1d(16, 4, 9, padding=4, groups=4))
            self.merge = nn.Conv1d(4, 1, 9, padding=4)
        self.encoder = Encoder(backbone, 2 if teacher else 1, hidden or (64 if teacher else 32), layers or (2 if teacher else 1), dropout=dropout)
        self.head = nn.Sequential(nn.GELU(), nn.Linear(32, 16), nn.GELU(), nn.Dropout(dropout), nn.Linear(16, 2))

    def forward(self, x, taps=()):
        if self.teacher:
            x = self.input_pool(x)
            h = self.excite(x)
            if self.training and self.mixing:
                concentration = h.new_full((4,), self.alpha)
                weights = torch.distributions.Dirichlet(concentration).sample((len(x),))
                h = h * weights.unsqueeze(-1) * 4
            mixed = self.merge(h)
            x = torch.cat([mixed, x[:, self.sensor:self.sensor + 1]], dim=1)
        else:
            x = x[:, self.sensor:self.sensor + 1]
        if taps:
            feature, attention, intermediate = self.encoder(x, taps)
            return (self.head(feature), feature, attention, intermediate)
        feature, attention = self.encoder(x)
        return (self.head(feature), feature, attention)


class Classifier(nn.Module):
    def __init__(self, backbone, teacher=False, channels=1):
        super().__init__()
        width, layers = (64, 2) if teacher else (32, 1)
        inputs = 2 if teacher else channels
        self.encoder = MultiLayerGRUEncoder(in_chans=inputs, hidden=width, num_layers=layers,
                                           output_dim=32, dropout=.2, ty=teacher, if_test=True)
        if backbone == 'LSTM':
            self.encoder.gru_layers = nn.ModuleList(
                nn.LSTM(inputs if i == 0 else width, width, batch_first=True) for i in range(layers)
            )
        self.decoder = ClassificationDecoder(d_model=32, dropout=.2, ty=teacher)

    def forward(self, values):
        return self.decoder(self.encoder(values)[0])


def build_model(spec, teacher=False):
    if spec['dataset'] == 'classification':
        return Classifier(spec['backbone'], teacher=teacher)
    cfg = spec['teacher_config' if teacher else 'student_config']
    width = cfg.get('teacher_hidden', 64) if teacher else cfg.get('student_hidden', 32)
    layers = cfg.get('teacher_layers', 2) if teacher else cfg.get('student_layers', 1)
    dropout = cfg.get('dropout', .2)
    model = Model(spec['backbone'], sensor=spec['channel'], teacher=teacher,
                  hidden=width, layers=layers, dropout=dropout, alpha=cfg.get('alpha', 1.))
    if cfg.get('time_bins'):
        model.encoder = CompactEncoder(spec['backbone'], 2 if teacher else 1,
                                       width, layers, cfg['time_bins'], dropout)
    if teacher and cfg.get('teacher_input_pool'):
        model.input_pool = nn.AvgPool1d(cfg['teacher_input_pool'])
    return model


def feature_projector():
    return nn.Sequential(nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 32), nn.LayerNorm(32))
