import torch
import torch.nn.functional as F


def interpolate_text_pos_embed(pos_embed: torch.Tensor, target_len: int):
    target_len = int(target_len)
    assert pos_embed.ndim == 2, f"expected [L, D], got {pos_embed.shape}"
    pos_embed = pos_embed.unsqueeze(0).permute(0, 2, 1)
    pos_embed = F.interpolate(
        pos_embed, size=(target_len,), mode="linear", align_corners=False
    )
    pos_embed = pos_embed.permute(0, 2, 1).squeeze(0)
    return pos_embed


def interpolate_temporal_pos_embed(pos_embed, T):
    pos_embed = pos_embed.transpose(-2, -1)
    pos_embed = F.interpolate(pos_embed, size=(T), mode="linear")
    return pos_embed.transpose(-2, -1)


class AllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, args):
        ctx.rank = getattr(args, "rank", 0)
        ctx.batch_size = tensor.shape[0]
        world_size = getattr(args, "world_size", 1)
        if world_size <= 1:
            return tensor
        output = [torch.empty_like(tensor) for _ in range(world_size)]
        torch.distributed.all_gather(output, tensor)
        return torch.cat(output, dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.batch_size == grad_output.shape[0]:
            return grad_output, None
        return (
            grad_output[ctx.batch_size * ctx.rank : ctx.batch_size * (ctx.rank + 1)],
            None,
        )


allgather = AllGather.apply
