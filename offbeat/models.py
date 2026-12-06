"""ECG classifiers built on a shared convolutional stem.

The stem has three Conv1d-BatchNorm-ReLU blocks (kernels 7, 5, 5, stride 2 each)
and turns a (batch, 12, T) signal into ceil(T / 8) tokens of size ``width``. All
three models use it, so differences between them isolate the sequence model that
follows:

* ``transformer`` (Offbeat): CLS token, learned positions, pre-normalized encoder
  blocks, then LayerNorm and a linear layer on the final CLS vector.
* ``cnn``: average pooling over valid tokens, then a linear layer.
* ``bilstm``: two-layer bidirectional LSTM (hidden size ``width`` per direction),
  final forward and backward states, then a linear layer.

At width 128 these have 939,461, 129,861 and 789,957 parameters, matching the
proposal's counts for the CNN-Transformer and the CNN-BiLSTM.
"""
import torch
from torch import nn

from offbeat.data import LABELS, LEADS, SAMPLES

HEADS = 4
LSTM_LAYERS = 2


class ECGClassifier(nn.Module):
    def __init__(self, model="transformer", width=128, layers=4, dropout=0.1):
        super().__init__()
        self.model = model
        channels = (len(LEADS), width // 2, width, width)
        self.stem = nn.ModuleList(
            nn.Sequential(nn.Conv1d(channels[i], channels[i + 1], kernel, stride=2,
                                    padding=kernel // 2),
                          nn.BatchNorm1d(channels[i + 1]), nn.ReLU())
            for i, kernel in enumerate((7, 5, 5))
        )
        if model == "transformer":
            self.cls = nn.Parameter(torch.empty(1, 1, width))
            # One position per token of a full record (ceil(1000 / 8) = 125), plus CLS.
            self.positions = nn.Parameter(torch.empty(1, (SAMPLES + 7) // 8 + 1, width))
            nn.init.normal_(self.cls, std=0.02)
            nn.init.normal_(self.positions, std=0.02)
            # Separate layers rather than nn.TransformerEncoder, which deep-copies one
            # layer: each layer gets its own initialization, and forward() can read
            # the attention weights of every layer.
            self.encoder = nn.ModuleList(
                nn.TransformerEncoderLayer(width, HEADS, 4 * width, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
                for _ in range(layers)
            )
            self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(LABELS)))
        elif model == "bilstm":
            # Dropout acts between the two recurrent layers only.
            self.encoder = nn.LSTM(width, width, num_layers=LSTM_LAYERS, batch_first=True,
                                   bidirectional=True, dropout=dropout)
            self.head = nn.Linear(2 * width, len(LABELS))
        elif model == "cnn":
            self.head = nn.Linear(width, len(LABELS))
        else:
            raise ValueError(f"Unknown model {model}")

    def forward(self, signals, lengths=None, return_attention=False):
        """Return logits, or ``(logits, attention)`` when ``return_attention`` is set.

        ``attention`` has shape (layers, batch, heads, 1 + tokens, 1 + tokens). Row 0
        holds the CLS query. Padded keys receive zero weight. Attention is only
        available for the Transformer.
        """
        if return_attention and self.model != "transformer":
            raise ValueError("Attention weights exist only for the Transformer")
        # Each valid recording starts at sample zero. Mask padding before each
        # convolution so invalid activations cannot bleed into the next block.
        valid = None
        for block in self.stem:
            if lengths is not None:
                valid = torch.arange(signals.shape[-1], device=signals.device) < lengths[:, None]
                signals = signals.masked_fill(~valid[:, None], 0)
                lengths = (lengths + 1) // 2  # ceil(L / 2) after a stride-2 convolution
            signals = block(signals)
        tokens = signals.transpose(1, 2)
        if lengths is not None:
            valid = torch.arange(tokens.shape[1], device=tokens.device) < lengths[:, None]
        if self.model == "transformer":
            tokens = torch.cat((self.cls.expand(tokens.shape[0], -1, -1), tokens), dim=1)
            if tokens.shape[1] > self.positions.shape[1]:
                raise ValueError(f"At most {SAMPLES} input samples are supported")
            tokens = tokens + self.positions[:, :tokens.shape[1]]
            # Key padding mask with an extra leading column: CLS is never masked.
            padding = None if valid is None else nn.functional.pad(~valid, (1, 0), value=False)
            weights = []
            for layer in self.encoder:
                if return_attention:
                    # The encoder layer does not return attention weights, so recompute
                    # them from the same pre-normalized input its attention block sees.
                    normed = layer.norm1(tokens)
                    _, attention = layer.self_attn(normed, normed, normed,
                                                   key_padding_mask=padding, need_weights=True,
                                                   average_attn_weights=False)
                    weights.append(attention)
                tokens = layer(tokens, src_key_padding_mask=padding)
            logits = self.head(tokens[:, 0])
            return (logits, torch.stack(weights)) if return_attention else logits
        if self.model == "bilstm":
            if lengths is not None:
                tokens = nn.utils.rnn.pack_padded_sequence(
                    tokens, lengths.cpu(), batch_first=True, enforce_sorted=False
                )
            _, (hidden, _) = self.encoder(tokens)
            # Last layer: final forward state and final backward state.
            pooled = torch.cat((hidden[-2], hidden[-1]), dim=1)
        elif valid is not None:
            # CNN baseline: mean over valid tokens only.
            pooled = (tokens * valid.unsqueeze(-1)).sum(dim=1) / lengths[:, None]
        else:
            pooled = tokens.mean(dim=1)
        return self.head(pooled)
