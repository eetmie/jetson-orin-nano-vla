"""Export LeWAM (RoboTwin 2.0, I-JEPA-H encoder) for TensorRT.

Run in an export directory holding the XuejiFang/LeWAM snapshot in ckpt/lewam/, with
LEWAM_SRC=path/to/LeWAM. Writes FP32 graphs and references to full/:
  enc0..enc3.onnx  three uint8 RoboTwin cameras -> I-JEPA-H in quarters, each adding its layers
                   to LeWAM's layer fusion; enc3 ends with the projected state tokens
  kv.onnx          state + task id -> every predictor layer's visual K/V (k0..k11, v0..v11) and
                   the adaLN modulation of every denoising step (m0..m9)
  step.onnx        one Euler step of the flow: actions, m, dt, K/V -> next actions
  input.npz        fixture cameras (ring observation 0), task id, noise, FP32 reference
  flow.npz         the scheduler's per-step dt
  stats.npz        action mean and std
  ring-fp32-reference.npz, ring-bf16-reference.npz   stock policy in FP32 and stock BF16
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.environ["LEWAM_SRC"])
from transformers import IJepaModel  # noqa: E402

if not hasattr(IJepaModel, "encoder"):  # LeWAM hooks encoder.layer; transformers 5 names it layers
    IJepaModel.encoder = property(lambda self: SimpleNamespace(layer=self.layers))

from bench.obs import SyntheticObs  # noqa: E402
from experiments.robotwin.image_utils import compose_robotwin_triplet, load_action_stats  # noqa: E402
from lewam import LeWAMPipeline  # noqa: E402
from lewam.models.action_cache import CachedActionPredictor  # noqa: E402
from lewam.models.module import modulate  # noqa: E402
from lewam.models.vision_encoder import load_vision_encoder  # noqa: E402

CKPT = Path("ckpt/lewam")
TASK = "adjust_bottle"
STEPS, SHIFT = 10, 1.0  # the RoboTwin eval defaults (configs/eval/sim_robotwin.yaml)
RING = range(16)
OUT = Path("full")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def compose(images):
    """deploy_policy._encode_image: the three cameras in [0, 1], arranged as one 384 x 320 image."""
    views = [torch.from_numpy(np.ascontiguousarray(v)).permute(2, 0, 1)[None].float().div(255) for v in images]
    return compose_robotwin_triplet(*views)


def resize_matrix(n_in, n_out):
    """The antialiased bilinear resize of one axis as an [n_out, n_in] matrix."""
    eye = torch.eye(n_in, dtype=torch.float64)[None, None]  # resize its height; the width stays the identity
    return F.interpolate(eye, size=(n_out, n_in), mode="bilinear", align_corners=False, antialias=True)[0, 0]


class Quarter(nn.Module):
    """Eight I-JEPA-H layers and their share of LeWAM's layer fusion."""

    def __init__(self, encoder, predictor, first):
        super().__init__()
        fusion = predictor.vision_fuser
        self.first, self.layers = first, nn.ModuleList(encoder.layers[first:first + 8])
        self.final_norm, self.post_norm, self.proj = encoder.layernorm, fusion.post_fusion_norm, predictor.vision_proj
        self.eps = fusion.pre_fusion_norm.eps
        self.register_buffer("weights", fusion.layer_logits.float().softmax(0)[first:first + 8].clone())
        if first == 0:
            # The camera arrangement and the resize to 224 fold into one matrix product per axis
            # and camera. The stock clamp between them is a no-op: every resize weight is convex.
            r, final = resize_matrix, resize_matrix(384, 224)
            top, bottom = final[:, :256] @ r(240, 256), final[:, 256:] @ r(240, 128)
            width = resize_matrix(320, 224)
            widths = (width @ r(320, 320), width[:, :160] @ r(320, 160), width[:, 160:] @ r(320, 160))
            self.register_buffer("height", torch.stack((top, bottom, bottom))[:, None].float())
            self.register_buffer("width_t", torch.stack(widths).transpose(1, 2)[:, None].float().contiguous())
            conv = encoder.embeddings.patch_embeddings.projection
            self.register_buffer("patch_w", conv.weight.reshape(1280, 588).T.contiguous())
            self.register_buffer("patch_b", (conv.bias + encoder.embeddings.position_embeddings[0]).contiguous())

    def forward(self, *values):
        if self.first == 0:
            # Cast first: TensorRT takes UINT8 only into a Cast.
            frames = values[0].float().div(255).permute(0, 3, 1, 2)  # [3, 3, 240, 320]: head, left, right
            image = (self.height @ frames @ self.width_t).sum(0) * 2 - 1  # [3, 224, 224]
            rows = image.reshape(3, 16, 14, 16, 14).permute(1, 3, 0, 2, 4).reshape(256, 588)
            hidden, fused = (rows @ self.patch_w + self.patch_b)[None], 0
        else:
            hidden, fused = values
        for j, layer in enumerate(self.layers):
            hidden = layer(hidden)
            tap = self.final_norm(hidden) if self.first + j == 31 else hidden
            fused = fused + F.layer_norm(tap, (1280,), eps=self.eps) * self.weights[j]
        return self.proj(self.post_norm(fused)) if self.first == 24 else (hidden, fused)


class RMSNorm(nn.Module):
    """nn.RMSNorm written out: the opset-17 exporter has no aten::rms_norm."""

    def __init__(self, norm):
        super().__init__()
        self.weight, self.eps = norm.weight, norm.eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class KV(nn.Module):
    """CachedActionPredictor.prefill, plus the modulation of every denoising step.

    Every token of a step shares one condition row, so adaLN runs once per layer and step
    (stock expands it to every token). The last layer's visual attention and MLP feed
    nothing: only its K/V are computed.
    """

    def __init__(self, cached, times):
        super().__init__()
        self.cached, self.p = cached, cached.model
        self.register_buffer("times", torch.cat((times.new_zeros(1), times))[:, None])  # row 0 conditions the vision
        self.register_buffer("cos", cached.vision_rope[0])
        self.register_buffer("sin", cached.vision_rope[1])

    def forward(self, state, task):
        p = self.p
        conditions = p.time_embedder(self.times) + p.task_embed(task)[:, None]  # [1 + steps, 1, 1280]
        x, kv, mods = state, [], []
        for i, block in enumerate(p.transformer.layers):
            mod = block.adaLN_modulation(conditions)
            mods.append(mod[1:])
            shift, scale, gate, shift_ff, scale_ff, gate_ff = mod[:1].chunk(6, -1)
            q, k, v = self.cached._qkv(block, x, shift, scale, (self.cos, self.sin))
            kv += [k, v]
            if i == len(p.transformer.layers) - 1:
                break
            z = F.scaled_dot_product_attention(q, k, v)  # the visual mask lets every pair attend
            x = x + gate * block.attn.to_out(z.permute(0, 2, 1, 3).reshape(x.shape))
            x = x + gate_ff * block.mlp(modulate(block.norm2(x), shift_ff, scale_ff))
        steps = torch.cat(mods, 1)  # [steps, layers, 6 * 1280]
        return (*kv[0::2], *kv[1::2], *steps.unbind(0))


class Step(nn.Module):
    """CachedActionPredictor.predict and the scheduler's Euler step."""

    def __init__(self, cached):
        super().__init__()
        self.cached, self.p = cached, cached.model
        self.register_buffer("cos", cached.action_rope[0])
        self.register_buffer("sin", cached.action_rope[1])
        self.register_buffer("mask", cached.action_mask.clone())

    def forward(self, actions, m, dt, *kv):
        p, layers = self.p, self.p.transformer.layers
        x = p.action_proj(actions)
        for i, block in enumerate(layers):
            shift, scale, gate, shift_ff, scale_ff, gate_ff = m[i].chunk(6, -1)
            q, k, v = self.cached._qkv(block, x, shift, scale, (self.cos, self.sin))
            k, v = torch.cat((kv[i], k), 2), torch.cat((kv[len(layers) + i], v), 2)
            z = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)
            x = x + gate * block.attn.to_out(z.permute(0, 2, 1, 3).reshape(x.shape))
            x = x + gate_ff * block.mlp(modulate(block.norm2(x), shift_ff, scale_ff))
        return actions + dt * p.action_head(p.transformer.norm(x))


def cosine(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main():
    task_id = json.loads(Path(os.environ["LEWAM_SRC"], "configs/eval/task_name_to_id.json").read_text())[TASK]
    mean, std = load_action_stats(CKPT / "stats/dataset_stats.json")

    def load(dtype):
        """deploy_policy.get_model, in the given dtype."""
        encoder, _ = load_vision_encoder(CKPT / "vision_encoder")
        pipe = LeWAMPipeline.from_pretrained(str(CKPT), vision_encoder=encoder.to(dtype), torch_dtype=dtype)
        return pipe.to("cuda").eval().requires_grad_(False)

    pipe = load(torch.float32)
    source = SyntheticObs(task=TASK, chunk_size=pipe.action_horizon, state_dim=pipe.action_dim, n_views=3, h=240, w=320)
    noise = {i: torch.from_numpy(source[i].noise[:, :, :pipe.action_dim]).cuda() for i in RING}
    task = torch.tensor([task_id], device="cuda", dtype=torch.int32)

    def stock(pipe, i):
        dtype = pipe.predictor.dtype
        image = compose(source[i].images).to("cuda", dtype)
        out = pipe(image=image, task_id=task.long(), latents=noise[i].to(dtype), shift=SHIFT, infer_steps=STEPS)
        return out.action[0].float().cpu().numpy()

    OUT.mkdir(exist_ok=True)
    with torch.inference_mode():
        fp32 = {str(i): stock(pipe, i) for i in RING}
        scheduler = pipe.scheduler.__class__.from_config({**pipe.scheduler.config, "shift": SHIFT})
        scheduler.set_timesteps(num_inference_steps=STEPS)
        # The condition time exactly as the stock loop computes it.
        times = scheduler.timesteps.float() / pipe.num_train_timesteps * pipe.num_train_timesteps
        dts = (scheduler.sigmas[1:] - scheduler.sigmas[:-1]).float()

        p = pipe.predictor
        for block in p.transformer.layers:
            block.attn.norm_q, block.attn.norm_k = RMSNorm(block.attn.norm_q), RMSNorm(block.attn.norm_k)
        cached = CachedActionPredictor(p)
        quarters = [Quarter(pipe.vision_encoder, p, 8 * q).cuda().eval() for q in range(4)]
        kv_graph, step = KV(cached, times).cuda().eval(), Step(cached).eval()
        frames = torch.from_numpy(np.stack(source[0].images)).cuda()
        hidden, fused = quarters[0](frames)
        for q in quarters[1:3]:
            hidden, fused = q(hidden, fused)
        state = quarters[3](hidden, fused)
        reference_state = p.vision_proj(pipe.encode({"pixels": compose(source[0].images).cuda()})["emb"][:, -1])
        print("native vs stock state, max abs diff:", float((state - reference_state).abs().max()))
        cache = kv_graph(state, task)
        kv, mods = cache[:24], cache[24:]
        actions = noise[0]
        for s in range(STEPS):
            actions = step(actions, mods[s], dts[s:s + 1].cuda(), *kv)
        print("native graphs vs stock FP32 cosine:", cosine(actions.cpu(), fp32["0"]), flush=True)
        assert cosine(actions.cpu(), fp32["0"]) > 1 - 1e-9

        def export(name, module, args, inputs, outputs):
            torch.onnx.export(module, args, str(OUT / f"{name}.onnx"), input_names=inputs,
                              output_names=outputs, opset_version=17, dynamo=False)
            print(name, flush=True)

        export("enc0", quarters[0], (frames,), ["frames"], ["h0", "f0"])
        hidden, fused = quarters[0](frames)
        for q in (1, 2):
            export(f"enc{q}", quarters[q], (hidden, fused), [f"h{q - 1}", f"f{q - 1}"], [f"h{q}", f"f{q}"])
            hidden, fused = quarters[q](hidden, fused)
        export("enc3", quarters[3], (hidden, fused), ["h2", "f2"], ["state"])
        names = [f"k{i}" for i in range(12)] + [f"v{i}" for i in range(12)]
        # On the CPU: the exporter's constant folding mixes devices on these graphs.
        kv_graph, step, cpu = kv_graph.cpu(), step.cpu(), [t.cpu() for t in kv]
        export("kv", kv_graph, (state.cpu(), task.cpu()), ["state", "task"], names + [f"m{s}" for s in range(STEPS)])
        export("step", step, (noise[0].cpu(), mods[0].cpu(), dts[:1], *cpu), ["actions", "m", "dt", *names], ["next"])

        del pipe, quarters, kv_graph, step, cached, p
    # Stock BF16, as deploy_policy runs it; loaded outside inference mode, which its CUDA graph cache rejects.
    pipe = load(torch.bfloat16)
    bf16 = {str(i): stock(pipe, i) for i in RING}
    print("stock BF16 vs FP32 cosine, worst of the ring:", min(cosine(bf16[k], fp32[k]) for k in fp32))

    np.savez(OUT / "input.npz", frames=np.stack(source[0].images), task=task.cpu().numpy(),
             noise=noise[0].cpu().numpy(), reference=fp32["0"])
    np.savez(OUT / "flow.npz", dt=dts.numpy())
    np.savez(OUT / "stats.npz", mean=mean, std=np.clip(std, 1e-6, None))
    np.savez(OUT / "ring-fp32-reference.npz", **fp32)
    np.savez(OUT / "ring-bf16-reference.npz", **bf16)
    print("task", task_id, TASK)


if __name__ == "__main__":
    main()
