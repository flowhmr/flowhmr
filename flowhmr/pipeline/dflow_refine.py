"""Truncated D-Flow physical manifold refinement for FlowHMR.

Optimizes the intermediate ODE latent x_{t*} by differentiating physical
objectives through the final Euler steps of a frozen V2MPipeline denoiser:
  - Plantar zero-skating (with low-swing suppression), full-sole anti-penetration,
    3-zone (heel / ball / toe) global flat-floor grounding, and inner/outer anti-roll.
  - Jump-safe airborne gating with peak-height preservation and mild ballistic prior.
  - Facing-preserving Neck/Head geodesic redistribution.
  - Hard output preservation of Spine1/2/3, Collars, Arms, and Hands from the base pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ..core.math.geometry import (
    angle_axis_to_rotation_matrix,
    rot6d_to_rotation_matrix,
    rotation_matrix_to_angle_axis,
)
from ..core.motion.motion_rep import _run_fk
from .utils import randn_tensor


# Upper-body joints strictly locked to base ODE output (Spine1/2/3, Collars, Arms)
FROZEN_UPPER_JOINTS = (3, 6, 9, 13, 14, 16, 17, 18, 19, 20, 21)
LOWER_JOINTS = (0, 1, 2, 4, 5, 7, 8, 10, 11)
FOOT_JOINTS = (7, 8, 10, 11)  # Left/right ankles and toes


@dataclass
class DFlowConfig:
    start_step: int = 16
    opt_iters: int = 16
    lr: float = 0.055
    max_window: int = 540
    window_size: int = 480
    window_overlap: int = 60
    cuda_graph: bool = True


SMPLH_PRIMARY_FOOT_VERTICES = ((3216, 3387), (6617, 6787))


SMPLH_NUM_VERTICES = 6890


def foot_sole_spec(mesh, lower_height_band: float = 0.045, foot_weight_thresh: float = 0.6):
    """Precompute plantar vertex subsets and skinning buffers from an SMPLMesh."""
    v_template = mesh.v_template.detach().float()
    lbs_weights = mesh.lbs_weights.detach().float()
    shapedirs = mesh.shapedirs.detach().float()
    num_verts = v_template.shape[0]

    sole_lists = []
    primary_lists = []
    for side, (ankle, toe) in enumerate(((7, 10), (8, 11))):
        foot_mask = (lbs_weights[:, ankle] + lbs_weights[:, toe]) > foot_weight_thresh
        foot_ids = torch.where(foot_mask)[0]
        if foot_ids.numel() == 0:
            raise ValueError(f"No foot vertices found for ankle={ankle}, toe={toe}")
        y_vals = v_template[foot_ids, 1]
        y_min = y_vals.min()
        lower = foot_ids[y_vals <= y_min + lower_height_band]
        if lower.numel() < 8:
            order = torch.argsort(y_vals)
            lower = foot_ids[order[: min(32, foot_ids.numel())]]

        if num_verts == SMPLH_NUM_VERTICES:
            fore_id, heel_id = SMPLH_PRIMARY_FOOT_VERTICES[side]
        else:
            z_vals = v_template[lower, 2]
            fore_id = int(lower[z_vals.argmax()].item())
            heel_id = int(lower[z_vals.argmin()].item())
        primary_lists.append((fore_id, heel_id))
        # Sort by template height ascending so equal-size truncation keeps lowest sole vertices.
        lower_sorted = lower[torch.argsort(v_template[lower, 1])]
        sole_lists.append(lower_sorted)

    k_sole = min(s.numel() for s in sole_lists)
    sole_ids = torch.stack([s[:k_sole] for s in sole_lists], dim=0)  # (2, K_sole)
    primary_ids = sole_ids.new_tensor(primary_lists)                 # (2, 2)
    packed_ids = torch.cat([primary_ids.reshape(-1), sole_ids.reshape(-1)], dim=0)  # (4 + 2*K_sole,)

    num_body_joints = min(22, lbs_weights.shape[1])
    w_sub = lbs_weights[packed_ids, :num_body_joints]
    w_sum = w_sub.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    w_sub = w_sub / w_sum

    return {
        "packed_ids": packed_ids,
        "k_sole": int(k_sole),
        "num_body_joints": int(num_body_joints),
        "v_template": v_template[packed_ids],            # (K_all, 3)
        "shapedirs": shapedirs[packed_ids],              # (K_all, 3, B_max)
        "lbs_weights": w_sub,                            # (K_all, J_body)
    }


def skin_foot_vertices(transforms, trans, betas, spec, effective_quantile: float = 0.02):
    """Skin the reference markers and sole vertices using the skeleton's FK transforms."""
    lead_shape = transforms.shape[:-3]
    j_body = spec["num_body_joints"]
    k_sole = spec["k_sole"]
    tf = transforms[..., :j_body, :, :].float()
    tr = trans.to(tf)
    lbs_w = spec["lbs_weights"].to(tf)
    shapedirs = spec["shapedirs"].to(tf)
    betas = betas.to(tf)
    if betas.ndim == 2 and len(lead_shape) == 2 and betas.shape[0] == lead_shape[0]:
        betas = betas.unsqueeze(1)
    nb = min(betas.shape[-1], shapedirs.shape[-1])
    shape_disp = torch.einsum("...b,vdb->...vd", betas[..., :nb], shapedirs[..., :nb])
    v_shaped = spec["v_template"].to(tf) + shape_disp

    # Blend per-vertex 4x4 transforms from body-joint relative transforms.
    tf_flat = tf.reshape(*lead_shape, j_body, 16)
    t_vert = torch.matmul(lbs_w, tf_flat).reshape(*lead_shape, -1, 4, 4)
    v_world = (
        torch.einsum("...vij,...vj->...vi", t_vert[..., :3, :3], v_shaped)
        + t_vert[..., :3, 3]
        + tr[..., None, :]
    )

    primary = v_world[..., :4, :].reshape(*lead_shape, 2, 2, 3)
    sole = v_world[..., 4:, :].reshape(*lead_shape, 2, k_sole, 3)
    effective_sole_y = torch.quantile(sole[..., 1], effective_quantile, dim=-1)
    return primary, sole, effective_sole_y


def build_sole_zones(sole_spec: dict, device: torch.device) -> dict:
    """Precompute flat plantar heel/ball/toe zones and symmetric inner/outer wings."""
    k = sole_spec["k_sole"]
    vt = sole_spec["v_template"].detach().cpu().float()
    prim = vt[:4].reshape(2, 2, 3)
    sole = vt[4:].reshape(2, k, 3)

    sides = []
    for s in range(2):
        fore, heel = prim[s, 0], prim[s, 1]
        u = fore[[0, 2]] - heel[[0, 2]]
        u_len = u.norm().clamp_min(1e-6)
        u_hat = u / u_len
        n_hat = torch.tensor([-u_hat[1], u_hat[0]], dtype=torch.float32)
        rel = sole[s, :, [0, 2]] - heel[[0, 2]]
        prog = (rel * u_hat).sum(-1) / u_len
        lat = (rel * n_hat).sum(-1)
        y = sole[s, :, 1]
        y_min = y.min()
        flat = y <= (y_min + 0.015)

        masks = {
            "heel": flat & (prog <= 0.35),
            "ball": flat & (prog >= 0.48) & (prog <= 0.78),
            "toe": flat & (prog >= 0.80),
        }
        info = {}
        for zname, zmask in masks.items():
            idx = torch.where(zmask)[0]
            l_vals = lat[idx]
            q35, q65 = torch.quantile(l_vals, 0.35), torch.quantile(l_vals, 0.65)
            wing_a = idx[l_vals <= q35]
            wing_b = idx[l_vals >= q65]
            info[zname] = {
                "idx": idx.to(device),
                "wing_a": wing_a.to(device),
                "wing_b": wing_b.to(device),
                "width": float((lat[wing_b].mean() - lat[wing_a].mean()).abs().clamp_min(0.02)),
                "rest_dy": float(y[wing_b].mean() - y[wing_a].mean()),
                "rest_h": float(y[idx].mean() - y_min),
            }
        sides.append(info)
    return {"sides": sides}


def _build_latent_masks(latent_dim: int, device: torch.device) -> Tuple[Tensor, Tensor]:
    lower = torch.zeros(latent_dim, dtype=torch.bool, device=device)
    lower[0:2] = True   # smooth_root_vel_xz
    lower[3:6] = True   # pelvis_local
    for j in LOWER_JOINTS:
        s = 159 + 6 * j
        lower[s:s + 6] = True

    frozen_out = torch.zeros(latent_dim, dtype=torch.bool, device=device)
    for j in FROZEN_UPPER_JOINTS:
        s = 159 + 6 * j
        frozen_out[s:s + 6] = True
    # Lock finger rotations (joints 22..51), body shapes [471:487], and foot_contacts [487:491]
    frozen_out[159 + 6 * 22:latent_dim] = True
    return lower, frozen_out


def _predict_velocity(
    pipeline,
    x: Tensor,
    t_tensor: Tensor,
    time_remaining: float,
    feat_in: Dict[str, Tensor],
    vtxt_in: Tensor,
    mask_in: Tensor,
    y0: Optional[Tensor],
    cfg_scale: float,
    do_cfg: bool,
    condition_cache: Optional[dict] = None,
) -> Tensor:
    x_in = torch.cat([x, x], dim=0) if do_cfg else x
    with torch.amp.autocast(
        "cuda", dtype=torch.float16, enabled=x.is_cuda, cache_enabled=False,
    ):
        pred = pipeline.motion_transformer(
            x=x_in,
            ctxt_input=feat_in,
            vtxt_input=vtxt_in,
            timesteps=t_tensor.expand(x_in.shape[0]),
            x_mask_temporal=mask_in,
            ctxt_mask_temporal=mask_in,
            condition_cache=condition_cache,
        ).float()

    pred_type = getattr(pipeline, "pred_type", "x1")
    if pred_type == "velocity":
        vel = pred
    elif pred_type == "x1":
        vel = (pred - x_in) / time_remaining
    elif pred_type == "x1raw":
        if y0 is None:
            raise ValueError("pred_type='x1raw' requires initial noise y0")
        y0_in = torch.cat([y0, y0], dim=0) if do_cfg else y0
        vel = pred - y0_in
    else:
        raise NotImplementedError(f"Unsupported pred_type for D-Flow: {pred_type}")

    if do_cfg:
        v_uncond, v_cond = vel.chunk(2, dim=0)
        vel = v_uncond + cfg_scale * (v_cond - v_uncond)
    return vel


def _euler_schedule(steps: int, device: torch.device):
    # Read the device grid once, outside all optimization and denoising loops.
    grid = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32)
    times = grid.tolist()
    return [
        (grid[i], dt, max(1.0 - times[i], 1.0 / steps))
        for i, dt in enumerate(grid.diff().tolist())
    ]


@torch.no_grad()
def run_vanilla_ode(
    pipeline,
    feature: Dict[str, Tensor],
    length: int,
    *,
    seed: int = 42,
    steps: Optional[int] = None,
    cfg_scale: float = 1.0,
    capture_step: Optional[int] = None,
    step_callback: Optional[Callable[[], None]] = None,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """Run deterministic Euler ODE and return (latent, init_noise y0, captured_latent)."""
    steps = int(steps if steps is not None else pipeline.validation_steps)
    feat_val = next(iter(feature.values()))
    device = feat_val.device
    T = feat_val.shape[1]

    feat_in, vtxt_in, mask_in, do_cfg = pipeline._prepare_grpo_conditioning(
        feature, T, length, num_generations=1, cfg_scale=cfg_scale,
    )

    gen = torch.Generator().manual_seed(seed)
    y0 = randn_tensor((1, T, pipeline.latent_dim), generator=gen, dtype=torch.float32).to(device)
    x = y0.clone()

    captured = x.clone() if capture_step == 0 else None
    for i, (t, dt, remaining) in enumerate(_euler_schedule(steps, device)):
        if step_callback is not None:
            step_callback()
        v = _predict_velocity(pipeline, x, t, remaining, feat_in, vtxt_in, mask_in, y0, cfg_scale, do_cfg)
        x = x + dt * v
        if capture_step is not None and (i + 1) == capture_step:
            captured = x.clone()
    return x, y0, captured


def _motion_geometry(pipeline, dec, sole_spec, length):
    r6 = dec["rot6d"][:, :length]
    tr = dec["trans"][:, :length]
    sh = dec["shapes"].expand(-1, length, -1)
    k3d, tf = _run_fk(pipeline.body_model, r6[:, :, 0], r6[:, :, 1:], sh, tr)
    primary, sole, eff_sole_y = skin_foot_vertices(tf, tr, sh, sole_spec)
    return k3d, tf, primary, sole, eff_sole_y


@torch.no_grad()
def compute_reference_targets(pipeline, x1_ref: Tensor, sole_spec: dict, zones: dict, length: int) -> dict:
    """Derive clip-level floor, airborne mask, swing-suppressed contact gates, and Neck/Head geodesic."""
    fps = float(pipeline.fps)
    dec = pipeline.decode_motion(x1_ref, fps=pipeline.fps)
    k3d, tf, primary, sole, eff_sole_y = _motion_geometry(pipeline, dec, sole_spec, length)
    device = eff_sole_y.device

    min_y = eff_sole_y[0].amin(dim=-1)  # (T,)
    fc = dec["foot_contacts"][0, :length].clamp(0.0, 1.0)
    fc_foot = torch.stack([fc[:, :2].amax(dim=-1), fc[:, 2:].amax(dim=-1)], dim=-1)
    fc_any = fc_foot.amax(dim=-1)
    min_y_vel = F.pad(min_y.diff().abs() * fps, (1, 0)) if length > 1 else torch.zeros_like(min_y)

    # Long-window (4s) floor baseline so consecutive jumps never elevate drift estimate
    w_long = min(121, length)
    pad_l = w_long // 2
    pad_r = w_long - 1 - pad_l
    padded = F.pad(min_y[None, None, :], (pad_l, pad_r), mode="replicate")[0, 0]
    floor_long = torch.quantile(padded.unfold(0, w_long, 1), 0.10, dim=-1)

    is_grounded = (fc_any >= 0.35) & (min_y_vel < 0.35) & ((min_y - floor_long) < 0.055)
    if is_grounded.sum() >= 6:
        idx_g = torch.where(is_grounded)[0].cpu().numpy().astype(np.float64)
        val_g = min_y[is_grounded].cpu().numpy().astype(np.float64)
        interp = np.interp(np.arange(length, dtype=np.float64), idx_g, val_g)
        t_t = torch.from_numpy(interp).to(device=device, dtype=torch.float32)[None, None, :]
        rad = min(30, max(1, length // 6))
        offs = torch.arange(-rad, rad + 1, device=device, dtype=torch.float32)
        kern = torch.exp(-0.5 * (offs / 15.0).square())
        kern = kern / kern.sum()
        drift_floor = F.conv1d(F.pad(t_t, (rad, rad), mode="replicate"), kern[None, None, :])[0, 0]
        floor_global = torch.quantile(min_y[is_grounded], 0.15)
    else:
        drift_floor = floor_long
        floor_global = torch.quantile(min_y, 0.10)

    # Airborne (jump) detection
    rel_min_h = min_y - drift_floor
    h_air = ((rel_min_h - 0.045) / 0.035).clamp(0.0, 1.0)
    fc_air = ((0.45 - fc_any) / 0.25).clamp(0.0, 1.0)
    high_air = ((rel_min_h - 0.080) / 0.030).clamp(0.0, 1.0)
    air_raw = torch.maximum(h_air * fc_air, high_air)

    # Keep only frames belonging to a run of at least three airborne frames.
    active = F.pad(air_raw > 0.5, (1, 1))
    runs = (active[1:] != active[:-1]).nonzero().reshape(-1, 2).tolist()
    air_clean = torch.zeros_like(air_raw)
    jump_runs = []
    for start, end in runs:
        if end - start >= 3:
            air_clean[start:end] = air_raw[start:end]
            jump_runs.append((start, end, rel_min_h[start:end].max().item()))
    if jump_runs and length >= 5:
        air_dil = F.max_pool1d(air_clean[None, None, :], kernel_size=5, stride=1, padding=2)[0, 0]
        k3 = torch.tensor([0.25, 0.5, 0.25], device=device)[None, None, :]
        airborne = F.conv1d(F.pad(air_dil[None, None, :], (1, 1), mode="replicate"), k3)[0, 0].clamp(0.0, 1.0)
    else:
        airborne = air_clean
    non_air = (1.0 - airborne)[None, :]

    # Per-foot horizontal speed (min of forefoot/heel preserves rolling pivots, detects swinging feet)
    if length > 1:
        marker_spd_t = F.pad(primary[..., [0, 2]].diff(dim=1).norm(dim=-1) * fps, (0, 0, 0, 0, 1, 0))
    else:
        marker_spd_t = torch.zeros((1, length, 2, 2), device=device, dtype=torch.float32)
    foot_spd = marker_spd_t.amin(dim=-1)  # (1, T, 2)

    # 3-zone (heel / ball / toe) contact gates with low-swing suppression
    z_gates = []
    for s in range(2):
        fc_heel = fc[:, 0 + 2 * s][None, :]
        fc_toe = fc[:, 1 + 2 * s][None, :]
        f_spd = foot_spd[:, :, s]
        slow_gate = ((0.30 - f_spd) / 0.15).clamp(0.0, 1.0)
        heel_allow = torch.maximum(fc_heel, slow_gate)
        toe_allow = torch.maximum(fc_toe, slow_gate)

        z_h, z_b, z_t = zones["sides"][s]["heel"], zones["sides"][s]["ball"], zones["sides"][s]["toe"]
        hy = sole[:, :, s, z_h["idx"], 1].mean(dim=-1) - (drift_floor[None, :] + z_h["rest_h"])
        by = sole[:, :, s, z_b["idx"], 1].mean(dim=-1) - (drift_floor[None, :] + z_b["rest_h"])
        ty = sole[:, :, s, z_t["idx"], 1].mean(dim=-1) - (drift_floor[None, :] + z_t["rest_h"])

        near_heel = ((0.030 - hy) / 0.018).clamp(0.0, 1.0)
        g_heel = torch.maximum(near_heel * (0.45 + 0.55 * fc_heel), ((0.045 - hy) / 0.022).clamp(0.0, 1.0) * fc_heel) * heel_allow * non_air
        near_toe = ((0.035 - ty) / 0.020).clamp(0.0, 1.0)
        near_ball = ((0.038 - by) / 0.022).clamp(0.0, 1.0)
        tiptoe = fc_toe * ((0.065 - ty) / 0.030).clamp(0.0, 1.0) * ((0.12 - by) / 0.04).clamp(0.0, 1.0)
        g_toe = torch.maximum(near_toe * (0.45 + 0.55 * fc_toe), tiptoe) * toe_allow * non_air
        g_ball = near_ball * (0.45 + 0.55 * fc_toe) * toe_allow * non_air
        z_gates.append({"heel": g_heel, "ball": g_ball, "toe": g_toe})

    # Plantar 4-marker skate gate coupled to the same swing-suppressed stance definition
    ref_my = primary[..., 1]
    near_sole = ((drift_floor[None, :, None] + 0.042 - eff_sole_y) / 0.024).clamp(0.0, 1.0)
    near_marker = ((0.035 - (ref_my - ref_my.amin(dim=-1, keepdim=True))) / 0.015).clamp(0.0, 1.0)
    fc_m = torch.stack([
        torch.stack([fc[:, 1], fc[:, 0]], dim=-1),
        torch.stack([fc[:, 3], fc[:, 2]], dim=-1),
    ], dim=-2)[None]
    foot_slow = ((0.30 - foot_spd) / 0.15).clamp(0.0, 1.0)
    foot_allow = torch.maximum(fc_foot[None], foot_slow)
    contact_m = near_sole[..., None] * near_marker * (0.5 + 0.5 * fc_m) * foot_allow[..., None] * non_air[..., None, None]
    if length > 1:
        ref_spd = primary[..., [0, 2]].diff(dim=1).norm(dim=-1) * fps
        fc_m_pair = (fc_m[:, 1:] * fc_m[:, :-1]).sqrt()
        spd_gate = torch.maximum(fc_m_pair, ((0.65 - ref_spd) / 0.20).clamp(0.0, 1.0))
        pair_gate = (contact_m[:, 1:] * contact_m[:, :-1]).sqrt() * spd_gate
    else:
        pair_gate = torch.zeros((1, 0, 2, 2), device=device, dtype=torch.float32)
    stance_foot = (near_sole * (0.5 + 0.5 * fc_foot[None]) * foot_allow).clamp(0.0, 1.0) * non_air[..., None]

    # Neck-Head ONLY facing-preserving geodesic split of R_chest^T @ R_head
    R_chest = tf[:, :, 9, :3, :3]
    R_head = tf[:, :, 15, :3, :3]
    R_rel = R_chest.transpose(-1, -2) @ R_head
    aa_rel = rotation_matrix_to_angle_axis(R_rel.reshape(-1, 3, 3)).reshape(1, length, 3)
    R_neck_geo = angle_axis_to_rotation_matrix((aa_rel * 0.45).reshape(-1, 3)).reshape(1, length, 3, 3)
    R_head_geo = angle_axis_to_rotation_matrix((aa_rel * 0.55).reshape(-1, 3)).reshape(1, length, 3, 3)

    r6 = dec["rot6d"][:, :length]
    R_nh = rot6d_to_rotation_matrix(r6[:, :, [12, 15], :].reshape(-1, 6)).reshape(1, length, 2, 3, 3)
    tr_nh = R_nh[..., 0, 0] + R_nh[..., 1, 1] + R_nh[..., 2, 2]
    mag_deg = torch.acos(((tr_nh - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)) * (180.0 / np.pi)
    excess = (mag_deg - 24.0).clamp_min(0.0).amax(dim=-1)
    sx = 0.5 * (R_nh[..., 2, 1] - R_nh[..., 1, 2])
    opp = (-sx[..., 0] * sx[..., 1] - 0.02).clamp_min(0.0)
    nh_gate = torch.maximum((excess / 10.0).clamp(0.0, 1.0), (opp / 0.06).clamp(0.0, 1.0))

    return {
        "floor_global": floor_global,
        "airborne": airborne,
        "jump_runs": jump_runs,
        "z_gates": z_gates,
        "pair_gate": pair_gate,
        "stance_foot": stance_foot,
        "ref_rel_pose": (k3d[:, :, :22] - k3d[:, :, :1]).detach(),
        "ref_foot_rot": rot6d_to_rotation_matrix(r6[:, :, FOOT_JOINTS]),
        "ref_pelvis_rel_y": (k3d[0, :, 0, 1] - drift_floor).detach(),
        "R_head_ref": R_head.detach(),
        "R_neck_geo": R_neck_geo.detach(),
        "R_head_geo": R_head_geo.detach(),
        "nh_gate": nh_gate.detach(),
    }


def _slice_targets(tgt: dict, s: int, e: int) -> dict:
    return {
        "floor_global": tgt["floor_global"],
        "airborne": tgt["airborne"][s:e],
        "z_gates": [{k: v[:, s:e] for k, v in side.items()} for side in tgt["z_gates"]],
        "pair_gate": tgt["pair_gate"][:, s:e - 1],
        "stance_foot": tgt["stance_foot"][:, s:e],
        "ref_rel_pose": tgt["ref_rel_pose"][:, s:e],
        "ref_foot_rot": tgt["ref_foot_rot"][:, s:e],
        "ref_pelvis_rel_y": tgt["ref_pelvis_rel_y"][s:e],
        "R_head_ref": tgt["R_head_ref"][:, s:e],
        "R_neck_geo": tgt["R_neck_geo"][:, s:e],
        "R_head_geo": tgt["R_head_geo"][:, s:e],
        "nh_gate": tgt["nh_gate"][:, s:e],
    }


def _optimize_window(
    pipeline,
    feature_w: Dict[str, Tensor],
    x_start_w: Tensor,
    x1_ref_w: Tensor,
    y0_w: Tensor,
    tgt_w: dict,
    sole_spec: dict,
    zones: dict,
    lower_mask: Tensor,
    frozen_out_mask: Tensor,
    *,
    steps: int,
    start_step: int,
    config: DFlowConfig,
    cuda_graph: bool,
    cfg_scale: float,
    step_callback: Optional[Callable[[], None]] = None,
) -> Tensor:
    device = x_start_w.device
    W = x_start_w.shape[1]
    feat_in, vtxt_in, mask_in, do_cfg = pipeline._prepare_grpo_conditioning(
        feature_w, W, W, num_generations=1, cfg_scale=cfg_scale,
    )
    fps = float(pipeline.fps)

    pose_w = torch.ones((1, 1, 22, 1), device=device)
    pose_w[:, :, [12, 15], :] = 0.15
    pose_w[:, :, [7, 8], :] = 0.25
    pose_w[:, :, [10, 11], :] = 0.0

    x_opt = x_start_w.detach().clone().requires_grad_(True)
    opt_iters = config.opt_iters
    opt = torch.optim.Adam([x_opt], lr=config.lr)

    # The transformer already checkpoints each block. Wrapping the whole
    # Euler step as well would replay those blocks an extra time in backward.
    schedule = _euler_schedule(steps, device)[start_step:]
    floor_g = tgt_w["floor_global"]
    airborne = tgt_w["airborne"]
    has_jump = W >= 3 and bool(airborne.max() > 0.1)
    air_mid = (airborne[1:-1] > 0.6).float()[None, :]
    has_air_mid = has_jump and bool(air_mid.sum() > 0)
    best_loss = float("inf")
    best_x1 = x1_ref_w.detach().clone()

    # The cache belongs to this window only. Each timestep has different
    # video features because the token refiner is time-conditioned.
    conditions = [{} if cuda_graph else None for _ in schedule]

    def solve(initial):
        x = initial
        for (t, dt, remaining), condition in zip(schedule, conditions):
            velocity = _predict_velocity(
                pipeline, x, t, remaining, feat_in, vtxt_in, mask_in, y0_w, cfg_scale, do_cfg, condition,
            )
            x = x + dt * velocity

        # Keep both paths to the latent in one backward pass so the residual
        # and regularizer gradients accumulate in the same order as eager mode.
        return x, (initial - x_start_w).square().mean()

    if cuda_graph:
        # Warmup populates the per-time conditioning before capture.
        with torch.cuda.device(device):
            solve = torch.cuda.make_graphed_callables(solve, (x_opt,), num_warmup_iters=1)

    for it in range(opt_iters):
        if step_callback is not None:
            step_callback()
        opt.zero_grad()
        x, l_lat = solve(x_opt)
        x_eff = torch.where(frozen_out_mask[None, None, :], x1_ref_w.detach(), x)

        dec = pipeline.decode_motion(x_eff, fps=pipeline.fps)
        rot6d = dec["rot6d"][:, :W]
        k3d, tf, primary, sole, eff_sole_y = _motion_geometry(pipeline, dec, sole_spec, W)

        if W > 1:
            v_xz = (primary[:, 1:, :, :, [0, 2]] - primary[:, :-1, :, :, [0, 2]]) * fps
            spd = torch.sqrt(v_xz.square().sum(dim=-1) + 1e-8)
            l_skate = (tgt_w["pair_gate"] * (spd - 0.006).clamp_min(0.0).square()).mean()
        else:
            l_skate = x_opt.new_zeros(())

        all_pen = (floor_g - 0.001 - sole[..., 1]).clamp_min(0.0)
        l_pen = all_pen.square().mean() + 0.5 * (floor_g - 0.002 - eff_sole_y).clamp_min(0.0).square().mean()

        l_zone_flt = x_opt.new_zeros(())
        l_roll = x_opt.new_zeros(())
        l_yaw = x_opt.new_zeros(())
        for s in range(2):
            for zname, zw in (("heel", 1.0), ("ball", 1.6), ("toe", 1.4)):
                z = zones["sides"][s][zname]
                g = tgt_w["z_gates"][s][zname]
                zy = sole[:, :, s, z["idx"], 1].mean(dim=-1)
                z_err = (zy - (floor_g + z["rest_h"])).abs()
                l_zone_flt = l_zone_flt + zw * (g * (z_err - 0.003).clamp_min(0.0).square()).mean()

                ya = sole[:, :, s, z["wing_a"], 1].mean(dim=-1)
                yb = sole[:, :, s, z["wing_b"], 1].mean(dim=-1)
                sin_roll = ((yb - ya) - z["rest_dy"]) / z["width"]
                # A toe pivot alone does not constrain the foot's lateral tilt.
                roll_gate = torch.minimum(g, tgt_w["z_gates"][s]["ball"]) if zname == "toe" else g
                l_roll = l_roll + (roll_gate * (sin_roll.abs() - 0.025).clamp_min(0.0).square()).mean()

            if W > 1:
                flat_g = torch.minimum(tgt_w["z_gates"][s]["heel"], tgt_w["z_gates"][s]["ball"])
                flat_pair = (flat_g[:, 1:] * flat_g[:, :-1]).sqrt()
                axis_xz = primary[:, :, s, 0, [0, 2]] - primary[:, :, s, 1, [0, 2]]
                axis_hat = axis_xz / axis_xz.norm(dim=-1, keepdim=True).clamp_min(1e-5)
                d_axis = (axis_hat[:, 1:] - axis_hat[:, :-1]).square().sum(dim=-1)
                l_yaw = l_yaw + (flat_pair * (d_axis - 0.0004).clamp_min(0.0)).mean()

        l_flt = 0.22 * l_zone_flt + 0.4 * (tgt_w["stance_foot"] * (eff_sole_y - floor_g - 0.003).clamp_min(0.0).square()).mean()
        l_roll = l_roll / 6.0
        l_yaw = 0.5 * l_yaw

        if has_jump:
            air_mask = airborne[None, :]
            pred_pelvis_rel_y = k3d[:, :, 0, 1] - floor_g
            l_jump_h = (air_mask * (pred_pelvis_rel_y - tgt_w["ref_pelvis_rel_y"][None, :]).square()).mean()
            if has_air_mid:
                p_acc = (k3d[:, 2:, 0, :] - 2.0 * k3d[:, 1:-1, 0, :] + k3d[:, :-2, 0, :]) * (fps * fps)
                l_bal_xz = (air_mid * p_acc[..., [0, 2]].square().mean(dim=-1)).sum() / air_mid.sum().clamp_min(1.0)
                l_bal_y = (air_mid * (p_acc[..., 1] + 9.8).clamp_min(0.0).square()).sum() / air_mid.sum().clamp_min(1.0)
                l_jump = 45.0 * l_jump_h + 0.015 * l_bal_xz + 0.008 * l_bal_y
            else:
                l_jump = 45.0 * l_jump_h
        else:
            l_jump = x_opt.new_zeros(())

        R_nh = rot6d_to_rotation_matrix(rot6d[:, :, [12, 15], :].reshape(-1, 6)).reshape(1, W, 2, 3, 3)
        rel_n = R_nh[:, :, 0].transpose(-1, -2) @ tgt_w["R_neck_geo"]
        rel_h = R_nh[:, :, 1].transpose(-1, -2) @ tgt_w["R_head_geo"]
        d_n = (0.5 * (3.0 - (rel_n[..., 0, 0] + rel_n[..., 1, 1] + rel_n[..., 2, 2]))).clamp_min(0.0)
        d_h = (0.5 * (3.0 - (rel_h[..., 0, 0] + rel_h[..., 1, 1] + rel_h[..., 2, 2]))).clamp_min(0.0)
        l_nh_geo = ((0.15 + 0.85 * tgt_w["nh_gate"]) * (d_n + d_h)).mean()

        head_R = tf[:, :, 15, :3, :3]
        rel_hf = head_R.transpose(-1, -2) @ tgt_w["R_head_ref"]
        l_hface = (0.5 * (3.0 - (rel_hf[..., 0, 0] + rel_hf[..., 1, 1] + rel_hf[..., 2, 2]))).clamp_min(0.0).mean()

        R_kn = rot6d_to_rotation_matrix(rot6d[:, :, [4, 5], :].reshape(-1, 6)).reshape(1, W, 2, 3, 3)
        knee_x = torch.atan2(R_kn[..., 2, 1], R_kn[..., 2, 2].clamp_min(-1.0 + 1e-6))
        l_knee = (float(np.deg2rad(-5.0)) - knee_x).clamp_min(0.0).square().mean()

        cur_rel = k3d[:, :, :22] - k3d[:, :, :1]
        l_pose = (pose_w * (cur_rel - tgt_w["ref_rel_pose"]).square()).mean()
        foot_rot = rot6d_to_rotation_matrix(rot6d[:, :, FOOT_JOINTS])
        l_foot_rot = F.mse_loss(foot_rot, tgt_w["ref_foot_rot"])

        loss = (
            32.0 * l_skate
            + 260.0 * l_pen
            + 220.0 * l_flt
            + 9.5 * l_roll
            + 6.0 * l_yaw
            + l_jump
            + 6.0 * l_hface
            + 5.0 * l_nh_geo
            + 2.0 * l_knee
            + 11.0 * l_pose
            + 8.0 * l_foot_rot
            + 0.03 * l_lat
        )
        if it >= min(3, opt_iters - 1):
            val = float(loss.item())
            if val < best_loss:
                best_loss = val
                best_x1 = x_eff.detach().clone()
        # The final candidate has already been scored. Its update would be unused.
        if it == opt_iters - 1:
            break
        loss.backward()

        # Decoupled gradient clipping: lower/root vs remaining channels
        with torch.no_grad():
            g = x_opt.grad
            if g is not None:
                g_lo = g[:, :, lower_mask]
                n_lo = g_lo.norm()
                if n_lo > 1.5:
                    g[:, :, lower_mask] = g_lo * (1.5 / n_lo)
                g_ot = g[:, :, ~lower_mask]
                n_ot = g_ot.norm()
                if n_ot > 1.5:
                    g[:, :, ~lower_mask] = g_ot * (1.5 / n_ot)

        opt.step()

    return best_x1


@torch.enable_grad()
def refine_dflow_latents(
    pipeline,
    feature: Dict[str, Tensor],
    length: int,
    *,
    seed: int = 42,
    steps: Optional[int] = None,
    cfg_scale: float = 1.0,
    config: Optional[DFlowConfig] = None,
    sole_spec: Optional[dict] = None,
    zones: Optional[dict] = None,
    step_callback: Optional[Callable[[], None]] = None,
) -> Tuple[Tensor, Tensor, dict]:
    """Run base ODE + truncated D-Flow refinement; returns (x1_refined, x1_base, ref_targets)."""
    cfg = config or DFlowConfig()
    steps = int(steps if steps is not None else pipeline.validation_steps)
    if cfg.opt_iters < 1:
        raise ValueError("DFlowConfig.opt_iters must be >= 1")
    if cfg.window_overlap < 0 or cfg.window_size <= cfg.window_overlap:
        raise ValueError("D-Flow requires 0 <= window_overlap < window_size")
    if steps < 2:
        raise ValueError(f"D-Flow requires at least 2 ODE steps, got {steps}")

    # Scale start_step proportionally if steps differs from 20, clamped to [0, steps - 1]
    start_step = round(steps * cfg.start_step / 20)
    start_step = max(0, min(start_step, steps - 1))

    device = next(iter(feature.values())).device
    sole_spec = sole_spec if sole_spec is not None else foot_sole_spec(pipeline.mesh_model)
    zones = zones if zones is not None else build_sole_zones(sole_spec, device)

    x1_ref, y0, x_start = run_vanilla_ode(
        pipeline, feature, length, seed=seed, steps=steps,
        cfg_scale=cfg_scale, capture_step=start_step, step_callback=step_callback,
    )
    tgt = compute_reference_targets(pipeline, x1_ref, sole_spec, zones, length)
    if length < 5:
        return x1_ref, x1_ref, tgt

    lower_mask, frozen_out_mask = _build_latent_masks(x_start.shape[-1], device)

    dit = pipeline.motion_transformer
    # Capture pays off over repeated solves. Stochastic blocks need fresh
    # conditioning and checkpoint RNG state, which cannot be captured here.
    cuda_graph = (
        cfg.cuda_graph and device.type == "cuda" and torch.version.cuda is not None
        and cfg.opt_iters >= 8 and hasattr(dit, "_prepare_condition")
        and not any(isinstance(m, torch.nn.Dropout) and m.p for m in dit.modules())
        and not any(block.dropout for block in (*dit.double_blocks, *dit.single_blocks))
    )
    prev_training = dit.training
    prev_gc = dit.gradient_checkpointing
    prev_req_grad = [p.requires_grad for p in dit.parameters()]
    for p in dit.parameters():
        p.requires_grad_(False)
    dit.gradient_checkpointing = True
    dit.train()

    try:
        if length <= cfg.max_window:
            best_x1 = _optimize_window(
                pipeline, feature, x_start, x1_ref, y0, tgt, sole_spec, zones,
                lower_mask, frozen_out_mask,
                steps=steps, start_step=start_step, config=cfg, cuda_graph=cuda_graph,
                cfg_scale=cfg_scale, step_callback=step_callback,
            )
        else:
            stride = cfg.window_size - cfg.window_overlap
            starts = list(range(0, max(1, length - cfg.window_size + 1), stride))
            if starts[-1] + cfg.window_size < length:
                starts.append(length - cfg.window_size)

            accum = torch.zeros_like(x1_ref)
            w_sum = torch.zeros((1, length, 1), device=device, dtype=x1_ref.dtype)
            overlap = min(cfg.window_overlap, cfg.window_size)
            fade = 0.5 * torch.cos(torch.linspace(0.0, np.pi, overlap, device=device))
            for idx_w, s in enumerate(starts):
                e = min(length, s + cfg.window_size)
                feat_w = {k: v[:, s:e] for k, v in feature.items()}
                tgt_w = _slice_targets(tgt, s, e)
                x1_w = _optimize_window(
                    pipeline, feat_w, x_start[:, s:e], x1_ref[:, s:e], y0[:, s:e],
                    tgt_w, sole_spec, zones, lower_mask, frozen_out_mask,
                    steps=steps, start_step=start_step, config=cfg, cuda_graph=cuda_graph,
                    cfg_scale=cfg_scale, step_callback=step_callback,
                )
                W = e - s
                weight = torch.ones((1, W, 1), device=device, dtype=x1_ref.dtype)
                if overlap and idx_w > 0:
                    weight[:, :overlap, 0] = (0.5 - fade).clamp_min(1e-3)
                if overlap and idx_w < len(starts) - 1:
                    weight[:, -overlap:, 0] = (0.5 + fade).clamp_min(1e-3)
                accum[:, s:e] += x1_w * weight
                w_sum[:, s:e] += weight
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            best_x1 = accum / w_sum.clamp_min(1e-6)
            best_x1 = torch.where(frozen_out_mask[None, None, :], x1_ref.detach(), best_x1)
    finally:
        for p, rg in zip(dit.parameters(), prev_req_grad):
            p.requires_grad_(rg)
        dit.gradient_checkpointing = prev_gc
        dit.train(prev_training)

    return best_x1, x1_ref, tgt


def refine_motion(
    pipeline,
    feature: Dict[str, Tensor],
    length: int,
    *,
    seed: int = 42,
    steps: Optional[int] = None,
    cfg_scale: float = 1.0,
    config: Optional[DFlowConfig] = None,
    align_floor: bool = True,
    step_callback: Optional[Callable[[], None]] = None,
) -> Tuple[Dict[str, Tensor], Dict[str, Tensor]]:
    """High-level entry returning (refined_output, origin_output) matching V2MPipeline.generate()."""
    device = next(iter(feature.values())).device
    sole_spec = foot_sole_spec(pipeline.mesh_model)
    zones = build_sole_zones(sole_spec, device)

    x1_ref_opt, x1_base, _ = refine_dflow_latents(
        pipeline, feature, length,
        seed=seed, steps=steps, cfg_scale=cfg_scale,
        config=config, sole_spec=sole_spec, zones=zones,
        step_callback=step_callback,
    )

    with torch.no_grad():
        origin_out = pipeline.decode_motion(x1_base, fps=pipeline.fps)
        refined_out = pipeline.decode_motion(x1_ref_opt, fps=pipeline.fps)
        for out in (origin_out, refined_out):
            for key in list(out.keys()):
                if isinstance(out[key], Tensor) and out[key].dim() >= 2:
                    out[key] = out[key][:, :length]

        if align_floor and length > 0:
            _, _, _, _, eff_sole_y = _motion_geometry(pipeline, refined_out, sole_spec, length)
            floor_y = torch.quantile(eff_sole_y.amin(dim=-1), 0.10, dim=-1)
            refined_out["trans"] = refined_out["trans"].clone()
            refined_out["trans"][:, :, 1] -= floor_y[:, None]

    return refined_out, origin_out
