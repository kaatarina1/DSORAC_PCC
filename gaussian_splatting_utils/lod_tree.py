"""Hierarchical level of detail (LOD) for 3D Gaussians. Runs in the gaussian_splatting env (python 3.7, torch).

A LOD state is one set of Gaussians (all levels together) plus three integer arrays per Gaussian:
  level        0 = coarsest. Level k was trained on the cameras of level k.
  parent       index of the Gaussian it replaces when the camera comes closer, -1 at level 0
  child_level  level of its children, -1 for a leaf. All children of a node are on the same level, which can
               skip levels (a node that was good enough at level k+1 can still be refined at level k+2).
and per level the camera distance it was trained at, radii[k] (decreasing with k), and the focal length (px)
of the training cameras, focal_ref.

Two ways to choose what is drawn:
  cut(k)        the representation of level k: every Gaussian with level <= k that was not refined at a
                level <= k. Used when a level is trained and measured.
  blend         per parent p with children on level c, the camera distance d_p = |cam - xyz_p| (scaled by
                focal_ref / focal, so a zoomed or higher resolution camera counts as closer) gives
                t_p = smoothstep in log distance from radii[c - 1] (t = 0, only the parent) to radii[c]
                (t = 1, only the children). A Gaussian is drawn with opacity * w, where
                w = (1 - t_self if refined else 1) * product of t over its ancestors.
                Along every root-to-leaf path the weights sum to 1, and nodes with w < eps are not drawn.

The view model is an ordinary GaussianModel that holds only the drawn Gaussians, with opacity * w, so every
existing renderer (render, render_rgba, render_panorama) draws a LOD state unchanged. Its tensors are indexed
from the full parameters, so gradients reach them when training.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaussian-splatting"))

import numpy as np
import torch
from scene.gaussian_model import GaussianModel
from utils.general_utils import inverse_sigmoid

PARAMS = ("xyz", "f_dc", "f_rest", "scaling", "rotation", "opacity")
TREE = ("level", "parent", "child_level")
C0 = 0.28209479177387814   # SH band-0 constant, same as utils/sh_utils.RGB2SH
EPS_W = 1.0 / 255          # Gaussians with a smaller weight are not drawn


# ---------------------------------------------------------------- state I/O

def new_state(xyz, f_dc, f_rest, scaling, rotation, opacity, sh_degree, spatial_lr_scale, radii, focal_ref):
    n = xyz.shape[0]
    dev = xyz.device
    return {
        "xyz": xyz, "f_dc": f_dc, "f_rest": f_rest, "scaling": scaling, "rotation": rotation, "opacity": opacity,
        "level": torch.zeros(n, dtype=torch.long, device=dev),
        "parent": torch.full((n,), -1, dtype=torch.long, device=dev),
        "child_level": torch.full((n,), -1, dtype=torch.long, device=dev),
        "sh_degree": int(sh_degree), "spatial_lr_scale": float(spatial_lr_scale),
        "radii": [float(r) for r in radii], "focal_ref": float(focal_ref), "iteration": 0,
    }


def state_from_checkpoint(path, radii, focal_ref):
    """3DGS checkpoint (train.py, GaussianModel.capture) -> LOD state with every Gaussian on level 0."""
    (p, iteration) = torch.load(path)
    sh_degree = int(round(np.sqrt(p[2].shape[1] + p[3].shape[1]))) - 1
    s = new_state(*(t.detach().cuda() for t in (p[1], p[2], p[3], p[4], p[5], p[6])),
                  sh_degree=sh_degree, spatial_lr_scale=p[11], radii=radii, focal_ref=focal_ref)
    s["iteration"] = int(iteration)
    return s


def load_state(path):
    s = torch.load(path, map_location="cuda")
    for k in PARAMS + TREE:
        s[k] = s[k].cuda()
    return s


def save_state(s, path):
    out = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in s.items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, str(path))


def export_ply(s, ply_path):
    """All Gaussians of every level in the standard 3DGS layout + lod.npz with the tree next to it.
    Ordinary viewers can open the PLY but draw all levels on top of each other."""
    from checkpoint_io import save_ply
    Path(ply_path).parent.mkdir(parents=True, exist_ok=True)
    save_ply(str(ply_path), s["xyz"], s["f_dc"], s["f_rest"], s["opacity"], s["scaling"], s["rotation"])
    np.savez(Path(ply_path).with_name("lod.npz"), radii=np.array(s["radii"]), focal_ref=s["focal_ref"],
             **{k: s[k].cpu().numpy().astype(np.int32) for k in TREE})


def level_counts(s, mask=None):
    lv = s["level"] if mask is None else s["level"][mask]
    return [int((lv == k).sum()) for k in range(len(s["radii"]))]


def summary(s):
    n_ref = int((s["child_level"] >= 0).sum())
    return {"total": int(s["xyz"].shape[0]), "per_level": level_counts(s), "refined": n_ref,
            "radii": s["radii"], "cut_sizes": [int(cut_mask(s, k).sum()) for k in range(len(s["radii"]))]}


# ---------------------------------------------------------------- tree edits

def append_children(s, parent_idx, xyz, rgb, scales, level, init_opacity=0.1):
    """New leaves on `level` with the given parents (point colour as SH DC, identity rotation, isotropic scale)."""
    n = xyz.shape[0]
    if n == 0:
        return s
    dev = s["xyz"].device
    f = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)
    p = float(init_opacity)
    new = {
        "xyz": f(xyz),
        "f_dc": f((rgb - 0.5) / C0)[:, None, :],
        "f_rest": torch.zeros((n,) + tuple(s["f_rest"].shape[1:]), device=dev),
        "scaling": f(np.log(scales))[:, None].repeat(1, 3),
        "rotation": torch.tensor([1.0, 0, 0, 0], device=dev).repeat(n, 1),
        "opacity": torch.full((n, 1), float(np.log(p / (1 - p))), device=dev),
    }
    for k in PARAMS:
        s[k] = torch.cat([s[k].detach(), new[k]], 0)
    parent_t = torch.as_tensor(parent_idx, dtype=torch.long, device=dev)
    s["level"] = torch.cat([s["level"], torch.full((n,), int(level), dtype=torch.long, device=dev)])
    s["parent"] = torch.cat([s["parent"], parent_t])
    s["child_level"] = torch.cat([s["child_level"], torch.full((n,), -1, dtype=torch.long, device=dev)])
    s["child_level"][parent_t] = int(level)
    return s


def remove_leaves(s, remove):
    """Drop Gaussians that have no children (remove must not contain refined nodes); parents that lose all their
    children become leaves again."""
    remove = remove & (s["child_level"] < 0)
    if not remove.any():
        return s
    keep = ~remove
    new_index = torch.cumsum(keep.long(), 0) - 1
    for k in PARAMS + TREE:
        s[k] = s[k][keep]
    has_parent = s["parent"] >= 0
    s["parent"][has_parent] = new_index[s["parent"][has_parent]]
    n_children = torch.zeros(s["xyz"].shape[0], dtype=torch.long, device=s["xyz"].device)
    n_children.index_add_(0, s["parent"][has_parent], torch.ones_like(s["parent"][has_parent]))
    s["child_level"][n_children == 0] = -1
    return s


# ---------------------------------------------------------------- what is drawn

def cut_mask(s, k):
    """Representation of level k: level <= k and not refined at a level <= k."""
    cl = s["child_level"]
    return (s["level"] <= k) & ((cl < 0) | (cl > k))


def finest_mask(s):
    return s["child_level"] < 0


def cut_weights(s, k):
    return cut_mask(s, k).float()


@torch.no_grad()
def blend_weights(s, cam_center, focal, distance_scale=1.0):
    """Per-Gaussian weight in [0, 1] for a camera at cam_center (see the module docstring).
    distance_scale > 1 acts as if the camera were farther away (more parents), < 1 closer."""
    radii = torch.tensor(s["radii"], device=s["xyz"].device)
    cl = s["child_level"]
    refined = cl > 0
    d = (s["xyz"].detach() - cam_center[None]).norm(dim=1).clamp_min(1e-6)
    d_eff = d * (s["focal_ref"] / focal) * distance_scale
    t = torch.zeros_like(d)
    c = cl[refined]
    far, near = radii[c - 1], radii[c]
    x = (torch.log(far) - torch.log(d_eff[refined])) / (torch.log(far) - torch.log(near)).clamp_min(1e-6)
    x = x.clamp(0, 1)
    t[refined] = x * x * (3 - 2 * x)

    ancestors = torch.ones_like(d)   # product of t over the ancestors, filled top-down level by level
    for lv in range(1, int(s["level"].max()) + 1):
        idx = (s["level"] == lv).nonzero(as_tuple=True)[0]
        if len(idx):
            p = s["parent"][idx]
            ancestors[idx] = ancestors[p] * t[p]
    return ancestors * torch.where(refined, 1 - t, torch.ones_like(t))


def camera_focal(view):
    return float(view.image_height) / (2 * np.tan(view.FoVy / 2))


def view_model(s, weights, eps=EPS_W, active_sh_degree=None):
    """GaussianModel with only the Gaussians whose weight >= eps, opacity multiplied by the weight.
    Returns (model, idx). Differentiable w.r.t. the state's tensors when they require grad."""
    idx = (weights >= eps).nonzero(as_tuple=True)[0]
    gm = GaussianModel(s["sh_degree"])
    gm.active_sh_degree = s["sh_degree"] if active_sh_degree is None else active_sh_degree
    gm._xyz = s["xyz"][idx]
    gm._features_dc = s["f_dc"][idx]
    gm._features_rest = s["f_rest"][idx]
    gm._scaling = s["scaling"][idx]
    gm._rotation = s["rotation"][idx]
    w = weights[idx][:, None]
    if bool((w >= 1).all()):
        gm._opacity = s["opacity"][idx]
    else:
        gm._opacity = inverse_sigmoid((torch.sigmoid(s["opacity"][idx]) * w).clamp(1e-6, 1 - 1e-6))
    return gm, idx


def lod_model_for_view(s, view, mode="blend", distance_scale=1.0, active_sh_degree=None):
    """mode: "blend", "finest" or an int k for cut(k)."""
    if mode == "blend":
        w = blend_weights(s, view.camera_center, camera_focal(view), distance_scale)
    elif mode == "finest":
        w = finest_mask(s).float()
    else:
        w = cut_weights(s, int(mode))
    return view_model(s, w, active_sh_degree=active_sh_degree)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2))


def load_views(source, model_dir, sh_degree=3, data_device="cuda"):
    """Training cameras of a COLMAP-style dataset (capture.js output) in the order of cameras.json, which Scene
    writes to model_dir. That order is the one gs_pipeline.optimization.load_cameras and the error maps use."""
    from argparse import ArgumentParser
    from scene import Scene
    from arguments import ModelParams
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    parser = ArgumentParser()
    mp = ModelParams(parser)
    args = mp.extract(parser.parse_args(["-s", str(source), "-m", str(model_dir), "--data_device", data_device,
                                          "--sh_degree", str(sh_degree)]))
    dummy = GaussianModel(sh_degree)   # Scene initialises it from points3D.txt, it is not used
    scene = Scene(args, dummy, shuffle=False)
    views = scene.getTrainCameras()
    del dummy
    return views


def pipeline_params(antialiasing=False):
    from argparse import Namespace
    return Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=antialiasing)
