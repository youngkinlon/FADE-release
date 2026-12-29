# FADE

Training-free feature prediction for **DiT-XL/2** and **FLUX.1 [dev]**. FADE caches ungated block outputs on refresh steps, estimates their finite differences, and predicts intermediate outputs with a calibrated fractional order. Each prediction still uses the current timestep's modulation gates.

This snapshot includes the DiT lookup table. FLUX defaults to full computation and loads no table automatically. Fixed-order prediction and offline calibration are available for experiments. Tests exercise small CPU models. Full-checkpoint quality and latency have yet to be verified.

## Setup

Use Python 3.10 or 3.11. Install a PyTorch build suitable for your GPU, then run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python sample.py --help
```

Tests need only PyTorch, NumPy and einops. The sampling commands default to CUDA. FLUX uses bfloat16 for the transformer and text encoders. Allow memory for the transformer and its per-layer feature cache. The encoders are released before denoising. Decoder weights are loaded after denoising.

## DiT-XL/2

Obtain the [DiT-XL/2 256 checkpoint](https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt) and place it in `weights/`. The default VAE is `stabilityai/sd-vae-ft-mse`. Use `--vae` for a local Diffusers directory. For the 512 checkpoint, also pass `--size 512`.

```bash
python sample.py dit --ckpt weights/DiT-XL-2-256x256.pt --label 207 --seed 0
python sample.py dit --ckpt weights/DiT-XL-2-256x256.pt --label 207 --seed 0 --mode full
```

Compare `outputs/dit-fade.png` with `outputs/dit-full.png`. The two commands use the same initial noise, DDIM schedule and classifier-free guidance (1.5 by default). Use `--output` to keep multiple results.

## FLUX.1 [dev]

Obtain `flux1-dev.safetensors` and `ae.safetensors` from [Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.1-dev) using your authorized access. Use the original single-file transformer checkpoint. The default encoders are `google/t5-v1_1-xxl` and `openai/clip-vit-large-patch14`. Set `--t5` and `--clip` to local directories for offline runs.

```bash
python sample.py flux --ckpt weights/flux1-dev.safetensors --ae weights/ae.safetensors --prompt "A red fox in a snowy forest" --seed 0
python sample.py flux --ckpt weights/flux1-dev.safetensors --ae weights/ae.safetensors --prompt "A red fox in a snowy forest" --seed 0 --gamma 1.0 --output outputs/flux-fixed.png
```

The first command runs the full model. The second runs a **fixed-order ablation** without reading any lookup table. The value 1.0 is an example. It replaces the adaptive order before the 1.1 multiplier in the TaylorSeer-FLUX fractional prediction branch. Use a separately calibrated profile for adaptive FADE. The defaults use 1024 × 1024 pixels, shifted Euler steps and guidance 3.5.

## Schedule and coefficients

Both presets make 50 model calls. In FADE mode, 10 calls compute all blocks and 40 predict cached features. Full mode computes every block on every call. Use a fresh `Fade` object per trajectory.

| Model | Refresh steps in execution order | Maximum order | Distance | Fractional order |
|---|---|---:|---|---|
| DiT | 49, 48, 42, 36, 30, 24, 18, 12, 6, 0 | 4 | 1.05 Δ | γ |
| FLUX | 0, 1, 2, 8, 14, 20, 26, 32, 38, 44 | 1 | Δ | 1.1 γ |

The signed offset Δ is the current step minus the latest refresh step. For cached differences Dₖ, [fade.py](fade.py) evaluates

$$
\widehat F(d) = D_0 + \sum_{k=1}^{K} \frac{d^k D_k}{\Gamma(1+k\hat\gamma)}.
$$

DiT predicts attention and MLP outputs separately. FLUX predicts four outputs per double-stream block and the joint projection per single-stream block. The table keys follow the model's step numbering above.

### Table provenance

- [DiT](luts/dit.json) retains gamma values from `python_gamma_lut_dit_n6_cos_mode3_2.json` in TaylorSeer-DiT. All 2,240 predicted entries are covered.
- FLUX uses the first-order interval-6 profiling configuration from TaylorSeer-FLUX and the fractional coefficient from its `UseNewIdea_fast` branch. A custom profile must cover all requested keys. Missing entries raise an error.

## Offline calibration

Profile mode runs a full trajectory and updates differences only at the preset refresh steps. For each intermediate feature it selects the candidate minimizing mean token-wise cosine error. The grid starts at 0.1 with spacing 0.1 and ends at 3.0 for DiT or 5.0 for FLUX. Calibration uses unscaled offsets and candidates. Inference applies the scales above. Each JSON file holds one trajectory. Average profiles from distinct calibration inputs using equal weights.

```bash
python sample.py flux --mode profile --ckpt weights/flux1-dev.safetensors --prompt "A sailboat at dawn" --seed 1 --output outputs/a.json
python sample.py flux --mode profile --ckpt weights/flux1-dev.safetensors --prompt "A ceramic teapot" --seed 2 --output outputs/b.json
python merge_luts.py outputs/a.json outputs/b.json --output outputs/flux-calibrated.json
python sample.py flux --ckpt weights/flux1-dev.safetensors --ae weights/ae.safetensors --lut outputs/flux-calibrated.json --output outputs/calibrated.png
```

For DiT, use `python sample.py dit --mode profile --ckpt weights/DiT-XL-2-256x256.pt --label 360 --seed 1 --output outputs/dit-a.json`. Keep calibration and evaluation samples separate. The example inputs illustrate the workflow. The original calibration set is not included.

## Credits and terms

This implementation builds on [DiT](https://github.com/facebookresearch/DiT), [FLUX](https://github.com/black-forest-labs/flux) and [TaylorSeer](https://github.com/Shenyi-Z/TaylorSeer). The DiT adaptation uses native PyTorch layers and FADE block prediction. The FLUX adaptation retains the text-to-image path and replaces the experimental cache branches with the shared predictor.

Original FADE contributions are source-available under the [MIT + No Claude License (MITNC-1.0)](LICENSE), based on the [version 1.0 template](https://github.com/the-shop/mitnc/blob/main/versions/MITNC-1.0/LICENSE). The license excludes Anthropic and its affiliates as defined in Section 2.

Third-party code and model materials retain their own terms. See the [DiT license](dit/LICENSE.txt) (CC BY-NC 4.0), [FLUX code license](flux/LICENSE) (Apache-2.0) and [FLUX.1 dev model terms](flux/LICENSE-FLUX1-dev). No model weights are distributed here.
