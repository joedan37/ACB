import math
import torch
from torch import nn
from torch.nn import functional as F


class SmoothAdaptiveBudgetContext(nn.Module):
    """Cross-modal context memory with uncertainty/conflict adaptive top-k reads."""

    def __init__(
        self, dims, hidden, classes, min_ratio=0.25, max_ratio=0.85, temperature=0.5
    ):
        from .train_residual import ResidualReadWriteContext

        super().__init__()
        self.base = ResidualReadWriteContext(dims, hidden, classes)
        self.hidden = hidden
        self.hidden_size = hidden
        self.classes = classes
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self.temperature = temperature
        self.selector = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden * 5, hidden), nn.GELU(), nn.Linear(hidden, 1)
                )
                for _ in range(3)
            ]
        )
        self.raw_scale = nn.Parameter(torch.tensor(0.0))

    def selection_scale(self):
        return 0.2 * torch.tanh(self.raw_scale)

    def _core(self, xs, memories):
        zs = [p(x) for x, p in zip(xs, self.base.proj)]
        updated, read_memories, writes, reads, pairs = [], [], [], [], []
        for i, (z, cell, base_gate, memory) in enumerate(
            zip(zs, self.base.mem, self.base.gates, memories)
        ):
            other_z = torch.stack([zs[j] for j in range(3) if j != i]).mean(0)
            other_m = torch.stack([memories[j] for j in range(3) if j != i]).mean(0)
            cross = 0.5 * (other_z + other_m)
            pair = torch.cat(
                [z, memory, cross, z * cross, torch.abs(z - cross)], dim=-1
            )
            base_logit = base_gate(torch.cat([z, memory], -1))
            cross_logit = 0.5 * torch.tanh(self.base.cross_gates[i](pair))
            write = 0.02 + 0.96 * torch.sigmoid(base_logit + cross_logit)
            candidate = cell(z, memory)
            new_memory = write * candidate + (1.0 - write) * memory
            read = 0.8 + 0.4 * torch.sigmoid(self.base.read_gates[i](pair))
            read_memory = read * new_memory
            updated.append(new_memory)
            read_memories.append(read_memory)
            writes.append(write)
            reads.append(read)
            pairs.append(pair)
        fusion_weights = torch.softmax(self.base.fusion(torch.cat(zs, dim=-1)), dim=-1)
        full_shared = sum(
            fusion_weights[:, i : i + 1] * read_memories[i] for i in range(3)
        )
        probe = self.base.fuse(torch.cat(zs + [full_shared], dim=-1))
        prob = torch.softmax(probe, dim=-1)
        entropy = (
            -(prob * torch.log(prob.clamp_min(1e-8))).sum(-1) / math.log(self.classes)
        ).clamp(0.0, 1.0)
        pair_conflicts = []
        for i in range(3):
            for j in range(i + 1, 3):
                similarity = F.cosine_similarity(zs[i], zs[j], dim=-1)
                pair_conflicts.append((1.0 - similarity) / 2.0)
        conflict = torch.stack(pair_conflicts, dim=0).mean(0).clamp(0.0, 1.0)
        difficulty = (0.5 * entropy + 0.5 * conflict).detach()
        ratio = self.min_ratio + (self.max_ratio - self.min_ratio) * difficulty
        return (
            zs,
            updated,
            read_memories,
            writes,
            reads,
            pairs,
            fusion_weights,
            full_shared,
            entropy,
            conflict,
            ratio,
        )

    def _select(self, values, scores, ratio):
        n = values.size(0)
        if n == 0:
            return None, 0, 0
        k = max(1, min(n, int(math.ceil(n * float(ratio.item())))))
        top = torch.topk(scores, k=k, dim=0).indices
        hard = torch.zeros_like(scores)
        hard[top] = 1.0
        soft = torch.softmax(scores / self.temperature, dim=0)
        mask = hard + soft - soft.detach()
        weights = mask / mask.sum().clamp_min(1e-6)
        selected = (weights.unsqueeze(-1) * values).sum(0, keepdim=True)
        return selected, k, n

    def step(self, xs, memories, histories, history_scores):
        (
            zs,
            updated,
            read_memories,
            writes,
            reads,
            pairs,
            fusion_weights,
            full_shared,
            entropy,
            conflict,
            ratio,
        ) = self._core(xs, memories)
        selected = []
        chosen_total, history_total = 0, 0
        for i in range(3):
            if histories[i]:
                values = torch.cat(histories[i], dim=0)
                scores = torch.cat(history_scores[i], dim=0).view(-1)
                context, chosen, total = self._select(values, scores, ratio)
                chosen_total += chosen
                history_total += total
            else:
                context = read_memories[i]
            selected.append(context)
        selected_shared = sum(
            fusion_weights[:, i : i + 1] * selected[i] for i in range(3)
        )
        shared = full_shared + self.selection_scale() * (selected_shared - full_shared)
        output = self.base.fuse(torch.cat(zs + [shared], dim=-1))
        for i in range(3):
            histories[i].append(read_memories[i])
            history_scores[i].append(self.selector[i](pairs[i]))
        compression = 0.0 if history_total == 0 else 1.0 - chosen_total / history_total
        return (
            output,
            updated,
            histories,
            history_scores,
            torch.cat(writes, -1),
            torch.cat(reads, -1),
            entropy,
            conflict,
            ratio,
            compression,
            chosen_total,
            history_total,
        )

    def load_old_checkpoint(self, checkpoint):
        state = checkpoint["state_dict"]
        if any(key.startswith("base.") for key in state):
            return self.load_state_dict(state, strict=False)
        translated = {"base." + key: value for key, value in state.items()}
        return self.load_state_dict(translated, strict=False)
