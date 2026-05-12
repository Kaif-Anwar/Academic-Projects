import torch
import torch.nn as nn


class RowLSTMBlock(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int):
        super().__init__()
        self.input_proj = nn.Conv2d(in_channels, hidden_channels, kernel_size=1)
        self.lstm = nn.LSTM(
            input_size=hidden_channels, hidden_size=hidden_channels, num_layers=1, batch_first=False
        )

    def forward(self, x):
        b, c, h, w = x.shape
        x = self.input_proj(x)
        outputs = []
        for row in range(h):
            row_feats = x[:, :, row, :]            # (B, Hc, W)
            row_feats = row_feats.permute(2, 0, 1) # (W, B, Hc)
            y_seq, _ = self.lstm(row_feats)        # (W, B, Hc)
            y_seq = y_seq.permute(1, 2, 0)         # (B, Hc, W)
            outputs.append(y_seq.unsqueeze(2))     # (B, Hc, 1, W)
        y = torch.cat(outputs, dim=2)              # (B, Hc, H, W)
        return y


class PixelRNN(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 64, num_rows: int = 3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        blocks = []
        for _ in range(num_rows):
            blocks.append(RowLSTMBlock(base_channels, base_channels))
            blocks.append(nn.ReLU(inplace=True))
        self.rnn = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, 3, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        feats = self.stem(x)
        feats = self.rnn(feats)
        out = self.head(feats)
        return out


