import torch
import torch.nn as nn


def conv_output_lengths(lengths, conv):
    kernel_size, stride, padding, dilation = conv.kernel_size[0], conv.stride[0], conv.padding[0], conv.dilation[0]
    return torch.div(lengths + 2 * padding - dilation * (kernel_size - 1) - 1, stride, rounding_mode='floor') + 1


def valid_steps_mask(x, lengths, conv):
    out_lengths = conv_output_lengths(lengths.to(x.device), conv).clamp(min=1)
    time_steps = torch.arange(x.shape[-1], device=x.device).unsqueeze(0)
    return (time_steps < out_lengths.unsqueeze(1)).unsqueeze(1), out_lengths


def pool_features(x, lengths, conv, masked_mean_pooling):
    if not masked_mean_pooling or lengths is None:
        return x.mean(dim=-1)
    mask, out_lengths = valid_steps_mask(x, lengths, conv)
    return (x * mask).sum(dim=-1) / out_lengths.unsqueeze(1)


class Wav2Vec2Classifier(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

        self.layer_pooling = nn.Linear(kwargs['num_layers'], 1)
        if not kwargs.get('without_hidden', False):
            self.projection = nn.Sequential(
                nn.Linear(kwargs['in_channels'], kwargs['projection_dim']),
                nn.ReLU(),
                nn.Dropout(kwargs.get('dropout', 0.1)),
            )
            projection_dim = kwargs['projection_dim']
        else:
            self.projection = None
            projection_dim = kwargs['in_channels']

        self.classifier = nn.Linear(projection_dim, kwargs['num_classes'])

    def forward(self, hidden_states, lengths=None):
        # wav2vec embeddings are already averaged over time, so lengths is not needed
        pooled_states = self.layer_pooling(hidden_states).squeeze(-1)
        if self.projection is not None:
            projected = self.projection(pooled_states)
        else:
            projected = pooled_states
        logits = self.classifier(projected)
        return logits


class MaskedBatchNorm1d(nn.BatchNorm1d):
    def forward(self, x, mask=None):
        if mask is None or not self.training:
            return super().forward(x)

        valid = mask.squeeze(1).bool()
        x_time_last = x.transpose(1, 2)
        normalized = x_time_last.new_zeros(x_time_last.shape)
        normalized[valid] = super().forward(x_time_last[valid])
        return normalized.transpose(1, 2)


class AcousticCNNClassifier(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

        multiplier = kwargs.get('channel_multiplier', 2)
        cnn_channels = int(kwargs['in_channels'] * multiplier)
        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels=kwargs['in_channels'], 
                      out_channels=cnn_channels, 
                      kernel_size=3, stride=2, padding=1, bias=False),
            MaskedBatchNorm1d(cnn_channels),
            nn.ReLU(inplace=True)
        )

        self.projection = nn.Sequential(
            nn.Linear(cnn_channels, kwargs['projection_dim']),
            nn.ReLU(), 
            nn.Dropout(kwargs.get('dropout', 0.1)),
        )
        
        self.classifier = nn.Linear(kwargs['projection_dim'], kwargs['num_classes'])
        self.masked_mean_pooling = kwargs.get('masked_mean_pooling', False)
        self.masked_batch_norm = kwargs.get('masked_batch_norm', False)

    def forward(self, acoustic_features, lengths=None):
        conv, batch_norm, activation = self.conv_block
        x = conv(acoustic_features)
        mask = valid_steps_mask(x, lengths, conv)[0] if self.masked_batch_norm and lengths is not None else None
        x = activation(batch_norm(x, mask))
        pooled_features = pool_features(x, lengths, conv, self.masked_mean_pooling)
        projected = self.projection(pooled_features)
        logits = self.classifier(projected)
        return logits
