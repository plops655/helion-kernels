import torch
import torch.nn.functional as F
from task import input_t, output_t
from utils import make_match_reference, DeterministicContext


def generate_input(B: int, D: int, S: int, W: int, seed: int) -> input_t:
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    x = torch.randn(B, D, S, dtype=torch.float32, device="cuda", generator=gen).contiguous()
    weight = torch.randn(D, W, dtype=torch.float32, device="cuda", generator=gen).contiguous()
    bias = torch.randn(D, dtype=torch.float32, device="cuda", generator=gen).contiguous()
    return x, weight, bias


def ref_kernel(data: input_t) -> output_t:
    with DeterministicContext():
        x, weight, bias = data
        B, D, S = x.shape
        W = weight.shape[1]

        # Causal (left) padding
        x_padded = F.pad(x, (W - 1, 0))

        # Depthwise conv1d (groups=D)
        output = F.conv1d(
            x_padded,
            weight.unsqueeze(1),  # [D, 1, W]
            bias=bias,
            groups=D,
        )
        return output


# What F.conv1d with groups=D (depthwise conv) actually does:
#
# def manual_depthwise_causal_conv1d(x, weight, bias):
#     """
#     x:      [B, D, S]      — input: B batches, D channels, S sequence length
#     weight: [D, W]         — one 1D filter of width W per channel
#     bias:   [D]            — one bias per channel
#
#     Returns: [B, D, S]
#     """
#     B, D, S = x.shape
#     W = weight.shape[1]
#
#     # Step 1: Causal (left) pad so output length == S
#     # Prepend W-1 zeros along the sequence dim so we only look at past/current.
#     # x_padded: [B, D, S + W - 1]
#     x_padded = torch.zeros(B, D, S + W - 1, device=x.device, dtype=x.dtype)
#     x_padded[:, :, W - 1:] = x  # original data sits at the right end
#
#     # Step 2: For each batch, each channel independently, slide the filter
#     output = torch.zeros(B, D, S, device=x.device, dtype=x.dtype)
#     for b in range(B):
#         for d in range(D):
#             for s in range(S):
#                 # The window of W elements ending at position s (inclusive)
#                 window = x_padded[b, d, s : s + W]   # [W]
#                 # Dot product with this channel's filter, then add bias
#                 output[b, d, s] = torch.dot(window, weight[d]) + bias[d]
#
#     return output


check_implementation = make_match_reference(ref_kernel, rtol=1e-2, atol=1e-2)

