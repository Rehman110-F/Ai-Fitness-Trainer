import torch
import torch.nn as nn

class RegressionLSTM(nn.Module):
    def __init__(self, input_size=119, hidden_size=128, num_layers=2, dropout=0.3):
        super(RegressionLSTM, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        
        self.fc_shared = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()

        #  Only regression head
        self.fc_pose = nn.Linear(64, input_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]      # Last timestep output
        out = self.fc_shared(out)
        out = self.relu(out)

        next_frame = self.fc_pose(out)  # Regression only
        return next_frame
