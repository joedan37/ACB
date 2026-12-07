"""PyTorch port of the conversational memory network for the six-label release."""

import torch
from torch import nn
from torch.nn import functional as F


class TFGRU(nn.Module):
    # TF contrib GRUCell: reset-before candidate; gate bias initialized to one.
    def __init__(self, inp, hidden):
        super().__init__()
        self.h = hidden
        self.gates = nn.Linear(inp + hidden, 2 * hidden)
        self.candidate = nn.Linear(inp + hidden, hidden)
        nn.init.xavier_uniform_(self.gates.weight)
        nn.init.ones_(self.gates.bias)
        nn.init.xavier_uniform_(self.candidate.weight)
        nn.init.zeros_(self.candidate.bias)

    def forward(self, x, h):
        r, u = torch.sigmoid(self.gates(torch.cat([x, h], -1))).chunk(2, -1)
        c = torch.tanh(self.candidate(torch.cat([x, r * h], -1)))
        return u * h + (1 - u) * c


class OfficialCMN(nn.Module):
    def __init__(self, dim, classes, hidden=100, hops=3, window=40):
        super().__init__()
        self.hidden = hidden
        self.hops = hops
        self.window = window
        self.query = nn.Linear(dim, hidden)
        self.local = nn.ModuleList([TFGRU(dim, hidden) for _ in range(2)])
        self.memory = nn.ModuleList([TFGRU(hidden, hidden) for _ in range(2)])
        self.output = nn.Linear(hidden, classes)
        nn.init.xavier_uniform_(self.query.weight)
        nn.init.zeros_(self.query.bias)
        nn.init.normal_(self.output.weight, std=0.01)
        nn.init.normal_(self.output.bias, std=0.01)

    def forward(self, query, history, own, other):
        batch, window, _ = history.shape
        valid = own | other
        masks = [own, other]
        memories = []
        for c, cell in enumerate(self.local):
            h = query.new_zeros(batch, self.hidden)
            states = []
            for t in range(window):
                update = cell(history[:, t] * masks[c][:, t, None], h)
                h = torch.where(masks[c][:, t, None], update, h)
                states.append(h * masks[c][:, t, None])
            memories.append(
                torch.tanh(F.dropout(torch.stack(states, 1), 0.7, self.training))
            )
        q = torch.tanh(self.query(query))
        prior = [None, None]
        for hop in range(self.hops):
            reads = []
            for c, cell in enumerate(self.memory):
                h = query.new_zeros(batch, self.hidden)
                states = []
                for t in range(window):
                    h = cell(memories[c][:, t], h)
                    states.append(h)
                unmasked = torch.stack(states, 1)
                key = unmasked if hop == 0 else prior[c]
                value = unmasked * masks[c][..., None]
                prior[c] = value
                scores = torch.tanh((key * q[:, None]).sum(-1)).masked_fill(
                    ~valid, -10000.0
                )
                attention = F.dropout(scores.softmax(-1), 0.7, self.training) * valid
                reads.append((attention[..., None] * value).sum(1))
            q = torch.tanh(q + reads[0] + reads[1])
        return self.output(q)
