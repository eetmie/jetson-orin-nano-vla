"""Export Light-WAM (LIBERO-Goal, Wan2.1-T2V-1.3B backbone) for TensorRT.

Run in an export directory holding ckpt/lightwam/ (l1ziang/lightwam-checkpoints with
lightwam_libero_goal/), ckpt/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth and the LIBERO text cache
(l1ziang/lightwam-offline-cache text_embeds_cache/libero.tar) extracted to cache/text/, with
LIGHTWAM_SRC=path/to/Light-WAM. Writes FP32 graphs and references to full/:
  vae.onnx         two uint8 LIBERO cameras (as get_libero_image returns them) -> first-frame latent
  dit0..dit4.onnx  Wan DiT layers 0-24, five each (LoRA merged); dit0 also embeds the latent, the
                   cached T5 text context and the raw robot state. The action path reads only the
                   adapters at layers 8, 16 and 24, so layers 25-29 are left out
  head.onnx        the three adapted states -> normalized 32 x 7 action chunk
  input.npz        fixture cameras and state (ring observation 0), text context and mask, reference
  stats.npz        the action min/max normalizer's scale and offset
  ring-fp32-reference.npz, ring-bf16-reference.npz   stock policy in FP32 and stock BF16
"""

import hashlib
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torchvision.transforms import Resize

sys.path.insert(0, str(Path(os.environ["LIGHTWAM_SRC"], "src")))
sys.modules.setdefault("imageio", types.ModuleType("imageio"))  # lightwam.utils imports it to write videos
os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", "ckpt")
os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")

from bench.obs import SyntheticObs  # noqa: E402
from lightwam.datasets.dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving  # noqa: E402
from lightwam.models.wan22 import wan_video_dit, wan_video_vae  # noqa: E402
from lightwam.models.wan22.lightwam import LightWAM  # noqa: E402
from lightwam.models.wan22.wan_video_dit import sinusoidal_embedding_1d  # noqa: E402

RUN = Path("ckpt/lightwam/lightwam_libero_goal")
CKPT = RUN / "checkpoints/weights/step_060000.pt"
TASK = "open the middle drawer of the cabinet"
# lightwam.datasets.lerobot.robot_video_dataset.DEFAULT_PROMPT (that module needs pyarrow)
DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
HORIZON = 32  # num_frames - 1, the eval default
GROUPS = [range(5 * g, 5 * g + 5) for g in range(5)]
RING = range(16)
OUT = Path("full")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def source():
    # LIBERO cameras are 256 x 256; a small state keeps the min/max-normalized proprio unclipped.
    return SyntheticObs(task=TASK, chunk_size=HORIZON, state_dim=8, n_views=2, h=256, w=256, state_scale=0.1)


def load(dtype):
    """The eval model (runtime.create_lightwam with the run's config), in the given dtype."""
    cfg = yaml.safe_load((RUN / "config.yaml").read_text())["model"]
    model = LightWAM.from_wan22_pretrained(
        device="cuda", torch_dtype=dtype, model_id=cfg["model_id"],
        video_backbone_type=cfg["video_backbone_type"], video_backbone_name=cfg["video_backbone_name"],
        video_latent_spatial_downsample_factor=cfg["video_latent_spatial_downsample_factor"],
        apply_video_latent_downsample_to_action_branch=cfg["apply_video_latent_downsample_to_action_branch"],
        tokenizer_model_id=cfg["tokenizer_model_id"], tokenizer_max_len=cfg["tokenizer_max_len"],
        load_text_encoder=False, proprio_dim=cfg["proprio_dim"], redirect_common_files=cfg["redirect_common_files"],
        video_dit_config=cfg["video_dit_config"], action_dit_config=cfg["action_dit_config"],
        skip_dit_load_from_pretrain=True,  # the checkpoint holds the whole video DiT
        wam_adapter=cfg["wam_adapter"], state_fusion_action_expert_config=cfg["state_fusion_action_expert_config"])
    payload = model.load_checkpoint(str(CKPT))
    missing = set(model.mot.state_dict()) - set(payload["mot"])
    assert not missing, f"video DiT weights missing from the checkpoint: {sorted(missing)[:5]}"
    return model.to("cuda").eval()


def preprocess(images):
    """_build_eval_image_tensor_like_training for two LIBERO cameras: [1, 3, 224, 448] in [-1, 1]."""
    resize = Resize([224, 224])
    views = [resize(torch.from_numpy(np.ascontiguousarray(v)).permute(2, 0, 1)[None].float() / 255) for v in images]
    video = torch.cat(views, -1)
    args = {"img_w": 448, "img_h": 224}
    return Normalize({"mean": 0.5, "std": 0.5})(CenterCrop(args)(ResizeSmallestSideAspectPreserving(args)(video)))


def minmax(stats):
    """SingleFieldLinearNormalizer('min/max') over the global min and max."""
    lo, hi = (torch.tensor(stats[k], dtype=torch.float32) for k in ("global_min", "global_max"))
    span = hi - lo
    flat = span < 1e-4
    span[flat] = 2.0
    scale = 2.0 / span
    offset = -1.0 - scale * lo
    offset[flat] = -lo[flat]
    return scale, offset


def resize_matrix(n_in, n_out):
    """The antialiased bilinear resize of one axis as an [n_out, n_in] matrix."""
    eye = torch.eye(n_in, dtype=torch.float64)[None, None]  # resize its height; the width stays the identity
    return F.interpolate(eye, size=(n_out, n_in), mode="bilinear", align_corners=False, antialias=True)[0, 0]


def rope(x, freqs, num_heads):
    """wan_video_dit.rope_apply in real arithmetic (complex float64 does not export)."""
    cos, sin = freqs
    x = x.unflatten(-1, (num_heads, -1, 2))
    a, b = x[..., 0], x[..., 1]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(2)


def one_frame_conv(self, x, cache_x=None):
    """CausalConv3d on a single frame: after its two zero frames only the last temporal tap sees data."""
    assert cache_x is None and self.weight.shape[2] == self._padding[4] + 1 and self.stride[0] == 1
    y = F.conv2d(x[:, :, 0], self.weight[:, :, -1], self.bias, self.stride[1:], (self._padding[2], self._padding[0]))
    return y[:, :, None]


def rms_norm(self, x):
    """RMS_norm: F.normalize(x) * sqrt(C) is x * rsqrt(mean(x^2)), the RMSNorm form fp16_mixed keeps FP32."""
    x = x * torch.rsqrt(x.pow(2).mean(1 if self.channel_first else -1, keepdim=True) + 1e-24) * self.gamma
    return x + self.bias if torch.is_tensor(self.bias) else x


class VAE(nn.Module):
    """The eval preprocessing and the VAE encoder of the first frame."""

    def __init__(self, vae):
        super().__init__()
        self.model = vae.model
        self.scale = [s.float().cpu() for s in vae.scale]  # encode moves them to the latent's device
        self.register_buffer("height", resize_matrix(256, 224).float())
        self.register_buffer("width_t", resize_matrix(256, 224).T.float().contiguous())

    def forward(self, frames):
        views = self.height @ frames.float().div(255).permute(0, 3, 1, 2) @ self.width_t  # [2, 3, 224, 224]
        image = torch.cat((views[0], views[1]), -1) * 2 - 1  # the stock crop and the resize to 224 x 448 are no-ops
        return self.model.encode(image[None, :, None], self.scale)[:, :, 0]  # [1, 16, 28, 56]


def merge_lora(block):
    pairs = [(getattr(block.self_attn, n), getattr(block.self_attn, f"lora_{n}")) for n in "qkvo"]
    pairs += [(getattr(block.cross_attn, n), getattr(block.cross_attn, f"lora_{n}")) for n in "qkvo"]
    pairs += [(block.ffn[0], block.ffn_lora_in), (block.ffn[2], block.ffn_lora_out)]
    for linear, lora in pairs:
        if lora is not None:
            linear.weight += lora.scale * lora.up_proj.weight @ lora.down_proj.weight
    for attn in (block.self_attn, block.cross_attn):
        attn.lora_q = attn.lora_k = attn.lora_v = attn.lora_o = None
    block.ffn_lora_in = block.ffn_lora_out = None


class Blocks(nn.Module):
    """Five Wan DiT blocks; returns the hidden state and every adapted state they produce."""

    def __init__(self, model, layers, t_mod, freqs, scale, offset):
        super().__init__()
        dit = model.video_expert
        self.layers, self.blocks = layers, nn.ModuleList(dit.blocks[i] for i in layers)
        self.adapters = nn.ModuleDict({k: v for k, v in dit.wam_adapters.items() if int(k) in layers})
        self.register_buffer("t_mod", t_mod)  # the observation frame's timestep is 0
        self.register_buffer("cos", freqs.real.float().contiguous())
        self.register_buffer("sin", freqs.imag.float().contiguous())
        self.last = layers[-1] == max(int(k) for k in dit.wam_adapters)
        if layers[0] == 0:
            self.patch, self.text, self.proprio = dit.patch_embedding, dit.text_embedding, model.proprio_encoder
            self.register_buffer("state_scale", scale)
            self.register_buffer("state_offset", offset)

    def forward(self, *inputs):
        if self.layers[0] == 0:
            latent, context, mask, state = inputs
            x = F.conv2d(latent, self.patch.weight[:, :, 0], self.patch.bias, self.patch.stride[1:])
            x = x.flatten(2).transpose(1, 2)  # [1, 392, 1536]
            proprio = self.proprio(torch.clamp(state * self.state_scale + self.state_offset, -5, 5)[:, None])
            ctx = self.text(torch.cat((context, proprio), 1))
        else:
            x, ctx, mask = inputs
        visible = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)[:, None, None] > 0.5  # the proprio token
        adapted = []
        for i, block in zip(self.layers, self.blocks):
            # One observation frame: its first-frame-causal self-attention mask lets every pair attend.
            x = block(x, ctx, self.t_mod, (self.cos, self.sin), context_mask=visible, self_attn_mask=None)
            if str(i) in self.adapters:
                x = self.adapters[str(i)](x)[0]
                adapted.append(x)
        if self.last:
            return tuple(adapted)
        return (x, ctx, *adapted) if self.layers[0] == 0 else (x, *adapted)


class Head(nn.Module):
    """StateFusionActionExpert over the adapted states, its constant step embedding folded."""

    def __init__(self, expert):
        super().__init__()
        self.expert = expert
        positions = torch.arange(HORIZON, device=expert.fused_proj.weight.device, dtype=torch.float32)
        self.register_buffer("steps", expert.step_pos_proj(sinusoidal_embedding_1d(expert.step_pos_dim, positions)))

    @staticmethod
    def pool(pooler, tokens):
        """LearnedQueryPooler with its nn.MultiheadAttention written out."""
        attn, kv = pooler.attn, pooler.token_norm(tokens)
        wq, wk, wv = attn.in_proj_weight.chunk(3)
        bq, bk, bv = attn.in_proj_bias.chunk(3)
        heads = lambda t: t.unflatten(-1, (attn.num_heads, -1)).transpose(-3, -2)  # noqa: E731
        q = heads(F.linear(pooler.query_tokens, wq, bq))
        z = F.scaled_dot_product_attention(q[None], heads(F.linear(kv, wk, bk)), heads(F.linear(kv, wv, bv)))
        pooled = attn.out_proj(z.transpose(1, 2).flatten(2))
        weights = F.softmax(pooler.query_merge_logits, 0)
        return pooler.output_norm((pooled * weights[:, None]).sum(1))

    def forward(self, *adapted):
        e = self.expert
        compressed = [c(self.pool(p["adapted"], a)) for c, p, a in zip(e.layer_compressors, e.layer_poolers, adapted)]
        state = e.fused_proj(e.fused_norm(torch.cat(compressed, -1)))
        for block in e.trunk:
            state = block(state)
        return e.output(e.output_norm(state[:, None] + self.steps))


def cosine(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main():
    prompt = DEFAULT_PROMPT.format(task=TASK)
    cache = torch.load(Path("cache/text/libero", f"{hashlib.sha256(prompt.encode()).hexdigest()}.t5_len128.wan21t2v13b.pt"))
    context, mask = cache["context"][None].float(), cache["mask"][None]
    stats = yaml.safe_load((RUN / "dataset_stats.json").read_text())  # JSON is YAML
    state_scale, state_offset = minmax(stats["state"]["default"])
    action_scale, action_offset = minmax(stats["action"]["default"])
    obs = source()

    def stock(model, i):
        dtype = model.torch_dtype
        state = torch.clamp(torch.from_numpy(obs[i].state) * state_scale + state_offset, -5, 5)  # _normalize_proprio
        out = model.infer_action(prompt=None, input_image=preprocess(obs[i].images).to("cuda", dtype),
                                 action_horizon=HORIZON, proprio=state[None], context=context, context_mask=mask)
        return out["action"].numpy()

    OUT.mkdir(exist_ok=True)
    with torch.no_grad():
        model = load(torch.bfloat16)  # stock BF16, as the LIBERO eval runs it
        bf16 = {str(i): stock(model, i) for i in RING}
        del model
        model = load(torch.float32)
        fp32 = {str(i): stock(model, i) for i in RING}
        print("stock BF16 vs FP32 cosine, worst of the ring:", min(cosine(bf16[k], fp32[k]) for k in fp32))

        frames = torch.from_numpy(np.stack(obs[0].images)).cuda()
        stock_latent = model._encode_input_image_latents_tensor(preprocess(obs[0].images).cuda())[:, :, 0]
        dit = model.video_expert
        wan_video_dit.rope_apply = rope
        wan_video_vae.CausalConv3d.forward = one_frame_conv
        wan_video_vae.RMS_norm.forward = rms_norm
        for block in dit.blocks:
            merge_lora(block)
        timestep = torch.zeros(1, device="cuda")
        t_mod = dit.time_projection(dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))).view(1, 6, -1)
        f, h, w = 1, 14, 28
        freqs = torch.cat([dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                           dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                           dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)], -1).reshape(f * h * w, 1, -1)
        vae = VAE(model.vae).cuda().eval()
        groups = [Blocks(model, g, t_mod, freqs.cuda(), state_scale, state_offset).cuda().eval() for g in GROUPS]
        head = Head(model.state_fusion_action_expert).eval()

        state = torch.from_numpy(obs[0].state)[None].cuda()
        ctx_in, mask_in = context.cuda(), mask.float().cuda()
        latent = vae(frames)
        print("native vs stock latent, max abs diff:", float((latent - stock_latent).abs().max()))
        x, ctx, *adapted = groups[0](latent, ctx_in, mask_in, state)
        for g in groups[1:]:
            x, *more = g(x, ctx, mask_in)
            adapted += more
        adapted.append(x)  # dit4 returns only its adapted state
        actions = head(*adapted)[0].cpu().numpy()
        print("native graphs vs stock FP32 cosine:", cosine(actions, fp32["0"]), flush=True)
        assert cosine(actions, fp32["0"]) > 1 - 1e-9

        def export(name, module, args, inputs, outputs):
            torch.onnx.export(module.cpu(), tuple(a.cpu() for a in args), str(OUT / f"{name}.onnx"),
                              input_names=inputs, output_names=outputs, opset_version=17, dynamo=False)
            print(name, flush=True)

        # On the CPU: the exporter's constant folding mixes devices on these graphs.
        export("vae", vae, (frames,), ["frames"], ["latent"])
        x, ctx = groups[0](latent, ctx_in, mask_in, state)
        export("dit0", groups[0], (latent, ctx_in, mask_in, state), ["latent", "context", "mask", "state"], ["x0", "ctx"])
        names = {1: ["x1", "a8"], 2: ["x2"], 3: ["x3", "a16"], 4: ["a24"]}
        for g in range(1, 5):
            export(f"dit{g}", groups[g], (x, ctx, mask_in), [f"x{g - 1}", "ctx", "mask"], names[g])
            x = groups[g].cpu()(x.cpu(), ctx.cpu(), mask_in.cpu())[0]
        export("head", head, adapted, ["a8", "a16", "a24"], ["actions"])

    np.savez(OUT / "input.npz", frames=np.stack(obs[0].images), state=obs[0].state[None], context=context.numpy(),
             mask=mask.float().numpy(), reference=fp32["0"])
    np.savez(OUT / "stats.npz", scale=action_scale.numpy(), offset=action_offset.numpy())
    np.savez(OUT / "ring-fp32-reference.npz", **fp32)
    np.savez(OUT / "ring-bf16-reference.npz", **bf16)
    print("task", TASK)


if __name__ == "__main__":
    main()
