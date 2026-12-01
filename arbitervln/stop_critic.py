"""Stop Critic: a small MLP on the policy's frozen hidden state z at a STOP candidate's last action token, predicting
whether stopping there succeeds (within the success radius of the goal).

Checkpoint format (arbitervln/train_stop_critic.py): {"stop": {"state_dict", "hidden", "layer"}}, where "layer" is the
policy layer z is read from (StreamVLN and CorrectNav: 24, Uni-NaVid: 16).
"""
import torch
import torch.nn as nn


class StopCritic(nn.Module):
    """Standardizes z, then a linear layer (hidden=0) or a one-hidden-layer MLP -> the logit of a successful stop."""

    def __init__(self, mean, std, hidden=512):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        dim = mean.numel()
        self.net = nn.Linear(dim, 1) if hidden == 0 else nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, z):
        return self.net((z.float() - self.mean) / self.std).squeeze(-1)


def load_stop_critic(path, device="cpu"):
    """-> (StopCritic in eval mode, layer)."""
    entry = torch.load(path, map_location="cpu")["stop"]
    dim = entry["state_dict"]["mean"].numel()
    critic = StopCritic(torch.zeros(dim), torch.ones(dim), entry["hidden"])
    critic.load_state_dict(entry["state_dict"])
    return critic.to(device).eval(), entry["layer"]


@torch.no_grad()
def stop_probabilities(critic, z):
    """[K, D] states -> list of K success probabilities."""
    return torch.sigmoid(critic(z)).tolist()
