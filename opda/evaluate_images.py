import json
from argparse import ArgumentParser
from pathlib import Path

import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from lpipsPyTorch import lpips
from scene import GaussianModel, Scene
from utils.loss_utils import ssim


@torch.no_grad()
def evaluate(dataset, pipe):
    gaussians = GaussianModel(dataset.sh_degree, dataset.feat_dim)
    scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
    background = torch.zeros(3, device="cuda")
    psnr, structure, perceptual = [], [], []
    for camera in scene.getTestCameras():
        image = render(camera, gaussians, pipe, background)["render"].clamp(0, 1)[None]
        reference = camera.original_image.cuda().clamp(0, 1)[None]
        if image.shape != reference.shape:
            continue
        mse = ((image - reference) ** 2).flatten(1).mean(1, keepdim=True)
        psnr.append((20 * torch.log10(1.0 / torch.sqrt(mse))).mean().item())
        structure.append(float(ssim(image, reference)))
        perceptual.append(float(lpips(image * 2 - 1, reference * 2 - 1, net_type="vgg")))
    result = dict(views=len(psnr), psnr=sum(psnr) / len(psnr), ssim=sum(structure) / len(structure),
                  lpips=sum(perceptual) / len(perceptual))
    (Path(dataset.model_path) / "images.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    args = get_combined_args(parser)
    evaluate(model.extract(args), pipeline.extract(args))
