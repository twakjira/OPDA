#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import os
import random
import sys
import warnings
from argparse import ArgumentParser, Namespace
from random import randint

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from arguments import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import render
from scene import GaussianModel, Scene
from utils.feat_utils import FeatExt, compute_reference_view_feature_penalty
from utils.foundationstereo_utils import Foundation, disp2depth, left_right_check
from utils.general_utils import safe_state
from utils.graphics_utils import normal_from_depth_image, patch_offsets, patch_warp
from utils.loss_utils import l1_loss, loss_depth_smoothness, ssim
from utils.point_utils import depths_to_points
from utils.vis_utils import apply_depth_colormap, apply_normal_colormap, pca_feature

from opda import DepthAnchoring

warnings.simplefilter("ignore", category=FutureWarning)

METHODS = {
    "opda": dict(fit_set="anchor", supervise_set="constrained"),
    "global": dict(fit_set="valid", supervise_set="valid"),
}


class CNN_decoder(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.conv = nn.Conv2d(input_dim, output_dim, kernel_size=1).cuda()

    def forward(self, x):
        return self.conv(x)


def ranking_loss(error):
    error, indices = torch.sort(error)
    return torch.mean(torch.index_select(error, 0, index=indices))


def render_normal(camera, depth):
    intrinsic, extrinsic = camera.get_calib_matrix_nerf(scale=1)
    normal = normal_from_depth_image(depth, intrinsic.to(depth.device), extrinsic.to(depth.device), None)
    return normal.permute(2, 0, 1)


def reference_feature_penalty(loss, scene, name2idx, camera, surf_depth, mask, dataset, opt, iteration):
    if iteration <= opt.featloss_from_iter:
        return loss
    paired_views = scene.getTrainCamerasSource(name2idx[camera.image_name]).copy()
    penalty = compute_reference_view_feature_penalty(
        depths_to_points(camera, surf_depth), camera, paired_views, mask,
        resolution=dataset.resolution)
    return loss + opt.lambda_feat * penalty


def update_stereo_depth(scene, name2idx, foundation, gaussians, pipe, background, opt, iteration):
    for t_cam in scene.getTrainCameras():
        closest_cam = scene.getTrainCamerasSource(name2idx[t_cam.image_name])[0]
        direction = closest_cam.c2w[:3, 3] - t_cam.c2w[:3, 3]
        baseline = scene.cameras_extent * opt.stereo_baseline_percent
        if torch.dot(t_cam.c2w[:3, 0], direction) > 0:
            l_image = t_cam.original_image.cuda()
            r_cam = t_cam.get_stereo_pair(baseline)
            r_image = render(r_cam, gaussians, pipe, background)["render"]
            r_cam.original_image = r_image.clone().detach().to(r_cam.data_device)
            l2r = foundation.predict_disparity(l_image.unsqueeze(0), r_image.unsqueeze(0)).squeeze(0)
            l_depth = disp2depth(l2r, baseline, t_cam)
            r2l = foundation.predict_disparity(l_image.unsqueeze(0), r_image.unsqueeze(0), flip=True).squeeze(0)
            r_depth = disp2depth(r2l, baseline, t_cam)
            t_cam.set_last_right_depth(r_depth)
            r_cam.set_last_stereo_depth(r_depth, iteration)
            t_cam.set_last_stereo_depth_mask(left_right_check(l2r, r2l))
            t_cam.set_last_stereo_depth(l_depth, iteration)
            t_cam.set_last_right_transforms(r_cam.world_view_transform[None])
            t_cam.set_last_right_image(r_image.clone().detach())
            t_cam.right_cam = r_cam
        else:
            r_image = t_cam.original_image.cuda()
            l_cam = t_cam.get_stereo_pair_(baseline)
            l_image = render(l_cam, gaussians, pipe, background)["render"]
            l_cam.original_image = l_image.clone().detach().to(l_cam.data_device)
            l2r = foundation.predict_disparity(l_image.unsqueeze(0), r_image.unsqueeze(0)).squeeze(0)
            l_depth = disp2depth(l2r, baseline, t_cam)
            r2l = foundation.predict_disparity(l_image.unsqueeze(0), r_image.unsqueeze(0), flip=True).squeeze(0)
            r_depth = disp2depth(r2l, baseline, t_cam)
            t_cam.set_last_right_depth(l_depth)
            l_cam.set_last_stereo_depth(l_depth, iteration)
            t_cam.set_last_stereo_depth_mask(left_right_check(r2l, l2r))
            t_cam.set_last_stereo_depth(r_depth, iteration)
            t_cam.set_last_right_transforms(l_cam.world_view_transform[None])
            t_cam.set_last_right_image(l_image.clone().detach())
            t_cam.right_cam = l_cam
    torch.cuda.empty_cache()


def pseudo_view_loss(loss, render_pkg, viewpoint_cam, viewpoint_vircam, gaussians, pipe, background,
                     gt_feature_map, cnn_decoder, dataset, opt):
    patch_size = opt.multi_view_patch_size
    sample_num = opt.multi_view_sample_num
    total_patch_size = (patch_size * 2 + 1) ** 2
    ncc_scale = 1.0
    H, W = render_pkg["plane_depth"].squeeze().shape
    ix, iy = torch.meshgrid(torch.arange(W, device="cuda"), torch.arange(H, device="cuda"), indexing="xy")
    pixels = torch.stack([ix, iy], dim=-1).float()

    nearest_render_pkg = render(viewpoint_vircam, gaussians, pipe, background)

    pts = gaussians.get_points_from_depth(viewpoint_cam, render_pkg["plane_depth"])
    pts_in_vircam = pts @ viewpoint_vircam.world_view_transform[:3, :3] + viewpoint_vircam.world_view_transform[3, :3]
    map_z, d_mask = gaussians.get_points_depth_in_depth_map(viewpoint_vircam, nearest_render_pkg["plane_depth"], pts_in_vircam)
    pts_in_vircam = pts_in_vircam / (pts_in_vircam[:, 2:3])
    pts_in_vircam = pts_in_vircam * map_z.squeeze()[..., None]
    R = torch.tensor(viewpoint_vircam.R).float().cuda()
    T = torch.tensor(viewpoint_vircam.T).float().cuda()
    pts_ = (pts_in_vircam - T) @ R.transpose(-1, -2)
    pts_in_view_cam = pts_ @ viewpoint_cam.world_view_transform[:3, :3] + viewpoint_cam.world_view_transform[3, :3]
    pts_projections = torch.stack(
        [pts_in_view_cam[:, 0] * viewpoint_cam.Fx / pts_in_view_cam[:, 2] + viewpoint_cam.Cx,
         pts_in_view_cam[:, 1] * viewpoint_cam.Fy / pts_in_view_cam[:, 2] + viewpoint_cam.Cy], -1).float()
    pixel_noise = torch.norm(pts_projections - pixels.reshape(*pts_projections.shape), dim=-1)
    C, _, _ = gt_feature_map.shape
    d_mask = d_mask & (pixel_noise < opt.pesudo_view_pixel_noise_th)
    weights = (1.0 / torch.exp(pixel_noise)).detach()
    weights[~d_mask] = 0
    if d_mask.sum() == 0:
        return loss
    loss += opt.multi_view_geo_weight * ((weights * pixel_noise)[d_mask]).mean()
    c_2 = sample_num
    with torch.no_grad():
        d_mask = d_mask.reshape(-1)
        valid_indices = torch.arange(d_mask.shape[0], device=d_mask.device)[d_mask]
        if d_mask.sum() > sample_num:
            index = np.random.choice(d_mask.sum().cpu().numpy(), sample_num, replace=False)
            valid_indices = valid_indices[index]
        if d_mask.sum() < sample_num:
            c_2 = d_mask.sum()
        weights = weights.reshape(-1)[valid_indices]
        pixels = pixels.reshape(-1, 2)[valid_indices]
        offsets = patch_offsets(patch_size, pixels.device)
        ori_pixels_patch = pixels.reshape(-1, 1, 2) / ncc_scale + offsets.float()
        pixels_patch = ori_pixels_patch.clone()
        pixels_patch[:, :, 0] = 2 * pixels_patch[:, :, 0] / (W - 1) - 1.0
        pixels_patch[:, :, 1] = 2 * pixels_patch[:, :, 1] / (H - 1) - 1.0
        ref_gray_val = F.grid_sample(gt_feature_map.unsqueeze(0), pixels_patch.view(1, -1, 1, 2), align_corners=True)
        ref_gray_val = ref_gray_val.reshape(C, c_2, total_patch_size)
        ref_to_nearest_r = viewpoint_vircam.world_view_transform[:3, :3].transpose(-1, -2) @ viewpoint_cam.world_view_transform[:3, :3]
        ref_to_nearest_t = -ref_to_nearest_r @ viewpoint_cam.world_view_transform[3, :3] + viewpoint_vircam.world_view_transform[3, :3]

    ref_local_n = render_pkg["rendered_normal"].permute(1, 2, 0).reshape(-1, 3)[valid_indices]
    ref_local_d = render_pkg["rendered_distance"].squeeze().reshape(-1)[valid_indices]
    H_ref_to_nearest = ref_to_nearest_r[None] - \
        torch.matmul(ref_to_nearest_t[None, :, None].expand(ref_local_d.shape[0], 3, 1),
                     ref_local_n[:, :, None].expand(ref_local_d.shape[0], 3, 1).permute(0, 2, 1)) / ref_local_d[..., None, None]
    H_ref_to_nearest = torch.matmul(viewpoint_vircam.get_k(ncc_scale)[None].expand(ref_local_d.shape[0], 3, 3), H_ref_to_nearest)
    H_ref_to_nearest = H_ref_to_nearest @ viewpoint_cam.get_inv_k(ncc_scale)

    grid = patch_warp(H_ref_to_nearest.reshape(-1, 3, 3), ori_pixels_patch)
    grid[:, :, 0] = 2 * grid[:, :, 0] / (W - 1) - 1.0
    grid[:, :, 1] = 2 * grid[:, :, 1] / (H - 1) - 1.0
    nearest_feature_map = nearest_render_pkg["feature_map"]
    if dataset.feat_dim != 32:
        nearest_feature_map = cnn_decoder(nearest_feature_map)
    sampled_gray_val = F.grid_sample(nearest_feature_map.unsqueeze(0), grid.reshape(1, -1, 1, 2), align_corners=True)
    sampled_gray_val = sampled_gray_val.reshape(C, c_2, total_patch_size)
    nea_pool = torch.mean(sampled_gray_val, dim=2)
    ref_pool = torch.mean(ref_gray_val, dim=2)
    ncc = (1 - F.cosine_similarity(nea_pool, ref_pool, dim=0))
    ncc_mask = (ncc < opt.ncc_mask_ratio).reshape(-1)
    ncc = ncc.reshape(-1) * weights
    ncc = ncc[ncc_mask].squeeze()
    if ncc_mask.sum() > 0:
        loss += opt.multi_view_ncc_weight * ncc.mean()
    return loss


def training(dataset, opt, pipe, saving_iterations, method):
    foundation = Foundation(dataset.foundation_stereo_ckpt)
    feat_ext = FeatExt().cuda()
    feat_ext.eval()
    for p in feat_ext.parameters():
        p.requires_grad = False
    prepare_output(dataset)
    gaussians = GaussianModel(dataset.sh_degree, dataset.feat_dim)
    scene = Scene(dataset, gaussians)
    name2idx = {view.image_name: idx for idx, view in enumerate(scene.getTrainCameras().copy())}
    gaussians.training_setup(opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    trainCameras = scene.getTrainCameras().copy()
    virtualCameras = scene.getVirtualCameras().copy()
    anchoring = DepthAnchoring(dataset.source_path, **METHODS[method]) if method in METHODS else None
    allCameras = trainCameras

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
    feature_out_dim = viewpoint_cam.feat[0].cuda().shape[0]
    cnn_decoder = CNN_decoder(dataset.feat_dim, feature_out_dim)

    viewpoint_stack = None
    unseen_viewpoint_stack = None
    for iteration in range(1, opt.iterations + 1):
        gaussians.update_learning_rate(iteration)

        with torch.no_grad():
            if iteration == opt.stereofrom_iterations or (iteration > opt.stereofrom_iterations and iteration % opt.stereosetup_interval == 0 and iteration < 7000) or (iteration > 7000 and iteration % 1000 == 0):
                update_stereo_depth(scene, name2idx, foundation, gaussians, pipe, background, opt, iteration)

        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if anchoring is not None and anchoring.should_refresh(iteration):
            with torch.no_grad():
                depths = [render(c, gaussians, pipe, background)["plane_depth"].squeeze() for c in trainCameras]
            anchoring.rebuild(trainCameras, depths)
            del depths

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        if not unseen_viewpoint_stack:
            unseen_viewpoint_stack = scene.getVirtualCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
        viewpoint_vircam = unseen_viewpoint_stack.pop(randint(0, len(unseen_viewpoint_stack) - 1))

        render_pkg = render(viewpoint_cam, gaussians, pipe, background)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], \
            render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))

        lambda_normal = opt.lambda_normal if iteration > opt.lambda_normal_from_iter else 0.0
        if visibility_filter.sum() > 0:
            scale = gaussians.get_scaling[visibility_filter]
            sorted_scale, _ = torch.sort(scale, dim=-1)
            loss += opt.scale_loss_weight * sorted_scale[..., 0].mean()

        rend_normal = render_pkg["rendered_normal"]
        surf_normal = render_pkg["depth_normal"]
        normal_error = (1 - (rend_normal * surf_normal).sum(dim=0))[None]
        normal_loss = lambda_normal * (normal_error).mean()
        rend_alpha = render_pkg["rendered_alpha"]

        surf_depth = render_pkg["plane_depth"]
        feature_map = render_pkg["feature_map"]
        mask = (surf_depth.view(-1) > 0)

        gt_feature_map = viewpoint_cam.feat[0].cuda()
        if iteration > opt.splat_feature_loss_iter:
            feature_map = F.interpolate(feature_map.unsqueeze(0), size=(gt_feature_map.shape[1], gt_feature_map.shape[2]), mode="bilinear", align_corners=True).squeeze(0)
            feature_map_d = feature_map if dataset.feat_dim == 32 else cnn_decoder(feature_map)
            feature_error = (1 - F.cosine_similarity(gt_feature_map, feature_map_d, dim=0)).mean()
            loss += feature_error * opt.lambda_splat_feat

        if iteration > opt.stereofrom_iterations:
            stereo_depth = viewpoint_cam.get_last_stereo_depth()
            prior_valid_mask = viewpoint_cam.get_last_stereo_depth_mask()
            stereo_depth_loss = torch.abs((surf_depth - stereo_depth))[prior_valid_mask.bool()].mean()
            loss += opt.lambda_stereo_depth_sup * stereo_depth_loss
            stereo_depth_normal = render_normal(viewpoint_cam, stereo_depth.squeeze())
            stereo_depth_normal = stereo_depth_normal.cuda().detach()
            stereo_depth_normal = rend_alpha.clone().detach() * stereo_depth_normal
            normal_prior_error = (1 - F.cosine_similarity(stereo_depth_normal, rend_normal, dim=0)) + \
                (1 - F.cosine_similarity(stereo_depth_normal, surf_normal, dim=0))
            normal_prior_error = ranking_loss(normal_prior_error[prior_valid_mask.squeeze(0).bool()])
            loss += opt.lambda_normal_prior * normal_prior_error
            normal_smooth_loss = loss_depth_smoothness(rend_normal, stereo_depth_normal) + loss_depth_smoothness(surf_normal, stereo_depth_normal)
            loss += normal_smooth_loss * opt.lambda_normal_smooth

        if iteration > opt.pesudo_featpgsr_iter and viewpoint_vircam is not None:
            loss = pseudo_view_loss(loss, render_pkg, viewpoint_cam, viewpoint_vircam, gaussians, pipe, background,
                                    gt_feature_map, cnn_decoder, dataset, opt)

        loss = reference_feature_penalty(loss, scene, name2idx, viewpoint_cam, surf_depth, mask, dataset, opt, iteration)

        if anchoring is not None and anchoring.active(iteration):
            loss = loss + anchoring.loss(viewpoint_cam, surf_depth.squeeze())

        total_loss = loss + normal_loss
        total_loss.backward()

        if iteration % 500 == 0:
            with torch.no_grad():
                visualize(opt, iteration, gaussians, pipe, background, allCameras, virtualCameras, dataset.model_path)

        with torch.no_grad():
            if iteration in saving_iterations:
                scene.save(iteration)

            if iteration < opt.densify_until_iter:
                mask = (render_pkg["out_observe"] > 0) & visibility_filter
                gaussians.max_radii2D[mask] = torch.max(gaussians.max_radii2D[mask], radii[mask])
                gaussians.add_densification_stats(viewspace_point_tensor, render_pkg["viewspace_points_abs"], visibility_filter)
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, opt.densify_abs_grad_threshold,
                                                opt.opacity_cull_threshold, scene.cameras_extent, size_threshold)

            if iteration < opt.densify_until_iter:
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)


def prepare_output(args):
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))


def visualize(opt, iteration, gaussians, pipe, background, allCameras, virtualCameras, save_path):
    eval_cam = allCameras[random.randint(0, len(allCameras) - 1)]
    gt_image = eval_cam.original_image.cuda()
    test_render_pkg = render(eval_cam, gaussians, pipe, background)
    image = test_render_pkg["render"]
    depth = test_render_pkg["plane_depth"]
    depth_normal = test_render_pkg["depth_normal"]
    render_normal_map = test_render_pkg["rendered_normal"]
    colored_accum_alpha = test_render_pkg["rendered_alpha"].repeat(3, 1, 1)

    min_depth, max_depth = float(torch.quantile(depth, 0.10)), float(torch.quantile(depth, 0.99))
    colored_depth = apply_depth_colormap(depth.squeeze(0), None, near_plane=min_depth, far_plane=max_depth).permute(2, 0, 1).contiguous()
    images = [gt_image, image, colored_accum_alpha, colored_depth,
              apply_normal_colormap(depth_normal), apply_normal_colormap(render_normal_map)]
    images.append(pca_feature(eval_cam.feat[0].cuda()))
    images.append(pca_feature(test_render_pkg["feature_map"]))

    if eval_cam.last_stereo_depth is not None:
        stereo_depth = eval_cam.get_last_stereo_depth().cuda()
        stereo_depth_mask = eval_cam.get_last_stereo_depth_mask().cuda().float()
        colored_stereo_depth = apply_depth_colormap(stereo_depth.squeeze(0), None, near_plane=min_depth, far_plane=max_depth)
        images.append(colored_stereo_depth.permute(2, 0, 1).contiguous())
        images.append((render_normal(eval_cam, stereo_depth.squeeze()) + 1.) / 2.)
        images.append(stereo_depth_mask.repeat(3, 1, 1))
        images.append(eval_cam.get_last_right_image())

    vir_cam = virtualCameras[random.randint(0, len(virtualCameras) - 1)]
    images.append(render(vir_cam, gaussians, pipe, background)["render"])

    h, w = images[0].shape[-2:]
    images = [x if x.shape[-2:] == (h, w) else F.interpolate(x[None], size=(h, w), mode="nearest")[0] for x in images]
    n_col = 5
    if len(images) % n_col > 0:
        images = images + (n_col - len(images) % n_col) * [torch.ones_like(images[0])]
    rows = [torch.cat(images[i * n_col:(i + 1) * n_col], dim=2) for i in range(len(images) // n_col)]
    grid = torch.clamp(torch.cat(rows, dim=1), 0, 1)
    os.makedirs(f"{save_path}/log_images", exist_ok=True)
    torchvision.utils.save_image(grid, f"{save_path}/log_images/{iteration}.jpg")
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--method", choices=["sparsesurf", "opda", "global"], default="opda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    safe_state(args.quiet, args.seed)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.save_iterations, args.method)
