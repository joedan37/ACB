"""Masked batched execution of the existing smooth adaptive-budget module.

Keeps full history, selects a query-dependent top-k read. This does not physically
evict stored history or prune the native backbone's context.
"""

import torch
from gram.smooth_budget_context import SmoothAdaptiveBudgetContext


class BatchedContext(SmoothAdaptiveBudgetContext):
    def forward(self, features, valid, last_only=False):
        # features: three [time,batch,dim] tensors; valid: [time,batch].
        steps, batch = valid.shape
        memories = [features[0].new_zeros(batch, self.hidden) for _ in range(3)]
        history = [[], [], []]
        scores = [[], [], []]
        outputs, stats = [], []
        for t in range(steps):
            (
                zs,
                updated,
                reads,
                _,
                _,
                pairs,
                fusion,
                full,
                entropy,
                conflict,
                ratio,
            ) = self._core([x[t] for x in features], memories)
            memories = [
                torch.where(valid[t, :, None], u, m) for u, m in zip(updated, memories)
            ]
            if not last_only or t == steps - 1:
                count = valid[:t].sum(0)
                k = torch.minimum(torch.ceil(count * ratio).long().clamp_min(1), count)
                selected = []
                for i in range(3):
                    if t == 0:
                        context = reads[i]
                    else:
                        values = torch.stack(history[i])
                        score = torch.stack(scores[i]).masked_fill(~valid[:t], -1e9)
                        rank = score.argsort(dim=0, descending=True).argsort(dim=0)
                        hard = ((rank < k[None]) & valid[:t]).to(score.dtype)
                        soft = (
                            torch.softmax(score / self.temperature, dim=0) * valid[:t]
                        )
                        mask = hard + soft - soft.detach()
                        weight = mask / mask.sum(0, keepdim=True).clamp_min(1e-6)
                        context = (weight[..., None] * values).sum(0)
                        context = torch.where((count > 0)[:, None], context, reads[i])
                    selected.append(context)
                selected = sum(fusion[:, i : i + 1] * selected[i] for i in range(3))
                shared = full + self.selection_scale() * (selected - full)
                outputs.append(self.base.fuse(torch.cat(zs + [shared], -1)))
                stats.append(
                    torch.stack(
                        [count.float(), k.float(), ratio, entropy, conflict], -1
                    ).detach()
                )
            for i in range(3):
                history[i].append(reads[i])
                scores[i].append(self.selector[i](pairs[i]).squeeze(-1))
        return torch.stack(outputs), torch.stack(stats)
