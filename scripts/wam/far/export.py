"""Export FAR (A Simple World Action Model) for LIBERO with the I-JEPA-H encoder.

Run in an export directory holding ckpt/far/LIBERO/I-JEPA-H.pt and ckpt/encoders/I-JEPA-H/,
with FAR_SRC=path/to/ASimpleWAM/FAR. Writes FP32 graphs and references to full/:
  enc0..enc3.onnx  uint8 cameras -> I-JEPA-H in quarters; each adds its layers to FAR's
                   layer fusion, and enc3 ends with the fused, normalized features
  head.onnx        features + task id -> normalized 16 x 7 action chunk
  input.npz        fixture cameras (ring observation 0), task id, FP32 reference
  stats.npz        action mean and std
  ring-fp32-reference.npz, ring-bf16-reference.npz   stock policy in FP32 and stock BF16
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.environ["FAR_SRC"])
from transformers import IJepaModel  # noqa: E402

if not hasattr(IJepaModel, "encoder"):  # FAR reads encoder.layer; transformers 5 names it layers
    IJepaModel.encoder = property(lambda self: SimpleNamespace(layer=self.layers))

from bench.obs import SyntheticObs  # noqa: E402
from far.config import load_config  # noqa: E402
from far.encoders import FrozenEncoder, alignment  # noqa: E402
from far.model import FAR  # noqa: E402
from far.policy import load_head, read_statistics  # noqa: E402
from far.preprocessing import observation_images  # noqa: E402
from far.resources import read_tasks  # noqa: E402

TASK_ID = 0
RING = range(16)
OUT = Path("full")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def preprocess32(images):
    """far.preprocessing.preprocess for LIBERO without its final BF16 cast."""
    views = [torch.from_numpy(np.ascontiguousarray(v)).permute(2, 0, 1)[None].float().div(255) for v in images]
    views = [F.interpolate(v, size=(224, 224), mode="bilinear", align_corners=False, antialias=True) for v in views]
    image = (torch.cat(views, -1).clamp(0, 1) - 0.5) / 0.5
    return F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)


def resize_matrix(n_in, n_out):
    """The antialiased bilinear resize of one axis as an [n_out, n_in] matrix."""
    eye = torch.eye(n_in, dtype=torch.float64)[None, None]  # resize its height; the width stays the identity
    return F.interpolate(eye, size=(n_out, n_in), mode="bilinear", align_corners=False, antialias=True)[0, 0]


class Quarter(nn.Module):
    """Eight I-JEPA-H layers and their share of FAR's layer fusion."""

    def __init__(self, model, first):
        super().__init__()
        encoder, fusion = model.encoder.backbone, model.head.predictor.vision_fuser
        self.first, self.layers = first, nn.ModuleList(encoder.layers[first:first + 8])
        self.final_norm, self.post_norm = encoder.layernorm, fusion.post_fusion_norm
        self.eps = fusion.pre_fusion_norm.eps
        self.register_buffer("weights", fusion.layer_logits.float().softmax(0)[first:first + 8].clone())
        if first == 0:
            # Both resizes of the preprocessing fold into one matrix product per axis. The
            # stock clamp between them is a no-op: the resize weights are a convex combination.
            height = resize_matrix(224, 224) @ resize_matrix(256, 224)
            width = resize_matrix(448, 224) @ torch.block_diag(resize_matrix(256, 224), resize_matrix(256, 224))
            self.register_buffer("height", height.float())
            self.register_buffer("width_t", width.view(224, 2, 256).permute(1, 2, 0).unsqueeze(1).float().contiguous())
            conv = encoder.embeddings.patch_embeddings.projection
            self.register_buffer("patch_w", conv.weight.reshape(1280, 588).T.contiguous())
            self.register_buffer("patch_b", (conv.bias + encoder.embeddings.position_embeddings[0]).contiguous())

    def forward(self, *values):
        if self.first == 0:
            # Cast first: TensorRT takes UINT8 only into a Cast.
            frames = values[0].float().div(255).permute(0, 3, 1, 2)  # [2, 3, 256, 256]
            image = (self.height @ frames @ self.width_t).sum(0) * 2 - 1  # [3, 224, 224]
            rows = image.reshape(3, 16, 14, 16, 14).permute(1, 3, 0, 2, 4).reshape(256, 588)
            hidden, fused = (rows @ self.patch_w + self.patch_b)[None], 0
        else:
            hidden, fused = values
        for j, layer in enumerate(self.layers):
            hidden = layer(hidden)
            tap = self.final_norm(hidden) if self.first + j == 31 else hidden
            fused = fused + F.layer_norm(tap, (1280,), eps=self.eps) * self.weights[j]
        return self.post_norm(fused) if self.first == 24 else (hidden, fused)


class RMSNorm(nn.Module):
    """nn.RMSNorm written out: the opset-17 exporter has no aten::rms_norm."""

    def __init__(self, norm):
        super().__init__()
        self.weight, self.eps = norm.weight, norm.eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Head(nn.Module):
    """FAR's action head with its constant inputs folded."""

    def __init__(self, head):
        super().__init__()
        self.head, p = head, head.predictor
        for block in p.transformer.layers:
            block.attn.norm_q, block.attn.norm_k = RMSNorm(block.attn.norm_q), RMSNorm(block.attn.norm_k)
        with torch.no_grad():
            blanks = torch.zeros(1, head.horizon, head.action_dim, device=head.action_queries.device)
            self.register_buffer("actions", p.action_proj(blanks) + head.action_queries)
            self.register_buffer("time", p.time_embedder(torch.zeros(1, 1, device=blanks.device)))

    def forward(self, features, task):
        head, p = self.head, self.head.predictor
        x = torch.cat((p.vision_proj(features), self.actions), 1)
        # One condition row: every token has the same one, so adaLN runs once, not 272 times.
        condition = self.time + p.task_embed(task)[:, None]
        x = p.transformer(x, condition, head.mask, head.positions, p.rope)
        return p.action_head(x[:, -head.horizon:])


def cosine(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main():
    config = load_config("LIBERO", "I-JEPA-H", root=os.environ["FAR_SRC"])
    config["checkpoint"] = str(Path("ckpt/far/LIBERO/I-JEPA-H.pt").resolve())
    config["encoder_path"] = str(Path("ckpt/encoders/I-JEPA-H").resolve())
    task = next(name for name, index in read_tasks(config["cases"]).items() if index == TASK_ID)
    mean, std = read_statistics(config["statistics"])
    model = FAR(FrozenEncoder(config), config["model"])
    load_head(model.head, config["checkpoint"])
    model.cuda().eval().requires_grad_(False)
    source = SyntheticObs(task=task, chunk_size=50, state_dim=32, n_views=2, h=256, w=256)
    task_id = torch.tensor([TASK_ID], device="cuda", dtype=torch.int32)
    OUT.mkdir(exist_ok=True)
    with torch.inference_mode():
        # Stock BF16, exactly as far.policy.Policy.predict_chunk runs it.
        bf16 = {}
        for i in RING:
            pixels = observation_images(source[i].images, "LIBERO").cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                bf16[str(i)] = model(pixels, task_id.long())[0].float().cpu().numpy()
        # The stock policy in FP32: FP32 weights, preprocessing and encoder taps.
        model.float()
        alignment.Canonicalizer.align = lambda self, tensor, index: tensor.float()
        assert torch.equal(preprocess32(source[0].images).bfloat16(), observation_images(source[0].images, "LIBERO"))
        fp32 = {str(i): model(preprocess32(source[i].images).cuda(), task_id.long())[0].cpu().numpy() for i in RING}
        print("stock BF16 vs FP32 cosine, worst of the ring:", min(cosine(bf16[k], fp32[k]) for k in fp32))

        quarters = [Quarter(model, 8 * q).cuda().eval() for q in range(4)]
        head = Head(model.head).eval()
        frames = torch.from_numpy(np.stack(source[0].images)).cuda()
        hidden, fused = quarters[0](frames)
        for q in quarters[1:3]:
            hidden, fused = q(hidden, fused)
        features = quarters[3](hidden, fused)
        stock = model.head.predictor.vision_fuser(model.encoder(preprocess32(source[0].images).cuda()))
        print("native vs stock fused features, max abs diff:", float((features - stock).abs().max()))
        actions = head(features, task_id)[0].cpu().numpy()
        print("native graphs vs stock FP32 cosine:", cosine(actions, fp32["0"]), flush=True)
        assert cosine(actions, fp32["0"]) > 1 - 1e-9

        def export(name, module, args, inputs, outputs):
            torch.onnx.export(module, args, str(OUT / f"{name}.onnx"), input_names=inputs,
                              output_names=outputs, opset_version=17, dynamo=False)
            print(name, flush=True)

        export("enc0", quarters[0], (frames,), ["frames"], ["h0", "f0"])
        hidden, fused = quarters[0](frames)
        for q in (1, 2):
            export(f"enc{q}", quarters[q], (hidden, fused), [f"h{q - 1}", f"f{q - 1}"], [f"h{q}", f"f{q}"])
            hidden, fused = quarters[q](hidden, fused)
        export("enc3", quarters[3], (hidden, fused), ["h2", "f2"], ["features"])
        # On the CPU: the exporter's constant folding mixes devices on this graph.
        export("head", head.cpu(), (features.cpu(), task_id.cpu()), ["features", "task"], ["actions"])

    np.savez(OUT / "input.npz", frames=np.stack(source[0].images), task=np.array([TASK_ID], np.int32),
             reference=fp32["0"])
    np.savez(OUT / "stats.npz", mean=mean.numpy(), std=std.numpy())
    np.savez(OUT / "ring-fp32-reference.npz", **fp32)
    np.savez(OUT / "ring-bf16-reference.npz", **bf16)
    print("task", TASK_ID, task)


if __name__ == "__main__":
    main()
