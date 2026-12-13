import sys
import numpy as np
import torch
from reference import fixture_obs, load_and_prepare
from torch import nn
from lerobot.policies.lawam.latent_world.batch_utils import IMAGENET_MEAN, IMAGENET_STD

# --fp32: an FP32 graph for vla_common.fp16_mixed instead of the stock BF16 autocast.
fp32 = "--fp32" in sys.argv
# The processor's ImageNet normalization of every uint8 value, value v and channel c at
# 3 * v + c: the engine normalizes camera 0 of the uint8 frames by a gather, exactly.
LUT = ((torch.arange(256.0)[:, None] / 255 - torch.tensor(IMAGENET_MEAN)) / torch.tensor(IMAGENET_STD)).flatten()


class Dino(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("lut", LUT.clone())

    def forward(self, frames):
        # Cast before anything else: TensorRT takes UINT8 only into a Cast.
        idx = frames.int()[0] * 3 + torch.arange(3, device=frames.device, dtype=torch.int32)
        primary = self.lut[idx].permute(2, 0, 1)[None]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not fp32):
            return self.encoder.encode(primary, n=-2)[:, 0].float()


with torch.inference_mode():
    model, b = load_and_prepare()
    frames = torch.from_numpy(np.stack(fixture_obs().images))
    idx = frames[0].long() * 3 + torch.arange(3)
    assert torch.equal(LUT[idx].permute(2, 0, 1)[None], b["primary_image"].float())
    net = Dino(model.model.policy_backend.lam.vision_encoder.cuda().eval()).cuda()
    torch.onnx.export(
        net,
        (frames.cuda(),),
        "dino-fp32.onnx" if fp32 else "dino-native.onnx",
        dynamo=True,
        input_names=["frames"],
        output_names=["ht"],
        opset_version=18,
        external_data=False,
    )
