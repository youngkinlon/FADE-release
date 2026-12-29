"""Single-image sampling and offline calibration for FADE."""

import argparse
import itertools
from pathlib import Path

import torch

from fade import Fade


def dit(args, cache):
    from dit.diffusion import create_diffusion
    from dit.model import DiT

    model = DiT(input_size=args.size // 8)
    weights = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(weights.get("ema", weights), assign=True)
    del weights
    model.eval().to(args.device)
    z = torch.randn(1, 4, args.size // 8, args.size // 8, device=args.device)
    y = torch.tensor([args.label, 1000], device=args.device)
    z = z.repeat(2, 1, 1, 1)
    result = create_diffusion("50").ddim_sample_loop(
        model.forward_with_cfg,
        z.shape,
        z,
        clip_denoised=False,
        model_kwargs={"y": y, "cfg_scale": args.guidance, "cache": cache},
        progress=True,
        device=args.device,
    )
    cache.finish(args.output)
    if args.mode == "profile":
        return
    del model
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(args.vae).to(args.device)
    return vae.decode(result[:1] / 0.18215).sample


def flux(args, cache):
    from safetensors.torch import load_file
    from tqdm import tqdm

    from flux.autoencoder import AutoEncoder
    from flux.conditioner import HFEmbedder
    from flux.config import AE, MODEL
    from flux.model import Flux
    from flux.sampling import get_noise, get_schedule, prepare, unpack

    device = args.device
    dtype = torch.bfloat16
    noise = get_noise(1, args.size, args.size, device, dtype, args.seed)
    t5 = HFEmbedder(args.t5, False, 512, torch_dtype=dtype).to(device)
    clip = HFEmbedder(args.clip, True, 77, torch_dtype=dtype).to(device)
    inputs = prepare(t5, clip, noise, args.prompt)
    del t5, clip
    with torch.device("meta"):
        model = Flux(MODEL)
    model.load_state_dict(load_file(args.ckpt), assign=True)
    model.eval().to(device=device, dtype=dtype)
    img = inputs.pop("img")
    vec = inputs.pop("vec")
    schedule = get_schedule(50, img.shape[1])
    guidance = img.new_full((1,), args.guidance)
    for start, end in tqdm(itertools.pairwise(schedule), total=50):
        pred = model(
            img=img,
            **inputs,
            y=vec,
            timesteps=img.new_full((1,), start),
            guidance=guidance,
            cache=cache,
        )
        img = img + (end - start) * pred
    cache.finish(args.output)
    if args.mode == "profile":
        return
    del model
    ae = AutoEncoder(AE)
    ae.load_state_dict(load_file(args.ae), assign=True)
    ae.eval().to(device=device, dtype=torch.float32)
    return ae.decode(unpack(img.float(), args.size, args.size))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["dit", "flux"])
    parser.add_argument(
        "--mode",
        choices=["fade", "full", "profile"],
        help="Defaults to fade for DiT and full for FLUX without --gamma or --lut",
    )
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--lut", help="Use a calibrated gamma profile")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", type=int)
    parser.add_argument("--guidance", type=float)
    d = parser.add_argument_group("DiT")
    d.add_argument("--label", type=int, default=207)
    d.add_argument("--vae", default="stabilityai/sd-vae-ft-mse")
    f = parser.add_argument_group("FLUX")
    f.add_argument(
        "--gamma", type=float, help="Fixed fractional order for the FLUX ablation"
    )
    f.add_argument("--prompt", default="A red fox in a snowy forest")
    f.add_argument("--ae", help="Path to ae.safetensors")
    f.add_argument("--t5", default="google/t5-v1_1-xxl")
    f.add_argument("--clip", default="openai/clip-vit-large-patch14")
    args = parser.parse_args()
    is_dit = args.model == "dit"
    if args.mode is None:
        args.mode = "fade" if is_dit or args.gamma is not None or args.lut else "full"
    if args.gamma is not None and (is_dit or args.mode != "fade" or args.lut):
        parser.error("--gamma is only for FLUX prediction without --lut")
    if not is_dit and args.mode == "fade" and args.gamma is None and not args.lut:
        parser.error(
            "Specify --gamma for fixed-order prediction or --lut for calibrated FADE"
        )
    profile = args.mode == "profile"
    if args.size is None:
        args.size = 256 if is_dit else 1024
    if args.guidance is None:
        args.guidance = 1.5 if is_dit else 3.5
    if args.size <= 0 or args.size % 16 or (is_dit and args.size not in (256, 512)):
        parser.error("DiT expects 256 or 512. FLUX expects a positive multiple of 16.")
    if not is_dit and not profile and not args.ae:
        parser.error("FLUX image generation requires --ae")
    if is_dit and not 0 <= args.label < 1000:
        parser.error("ImageNet label must be in [0,999]")
    if args.lut and args.mode != "fade":
        parser.error("--lut is only used for fade")
    suffix = ".json" if profile else ".png"
    args.output = args.output or Path("outputs") / f"{args.model}-{args.mode}{suffix}"
    if args.output.suffix.lower() != suffix:
        parser.error(f"Expected a {suffix} output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    cache = Fade(args.model, args.mode, args.lut, args.gamma)
    result = (dit if is_dit else flux)(args, cache)
    if not profile:
        from PIL import Image

        pixels = ((result[0].float().clamp(-1, 1) + 1) * 127.5).round().byte()
        Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy()).save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
