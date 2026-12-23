# Hierarchical level of detail (LOD) for Gaussians from point clouds

This document describes, with the mathematics, how `lod_pipeline.py` builds a hierarchy of 3D Gaussians
from a point cloud, how the hierarchy is rendered, and how `tile_lod_pipeline.py` extends it to a whole aerial
LiDAR tile built from small subtiles. Code references are given as `file:function`.

Contents

0. [The idea in words](#0-the-idea-in-words)
1. [Notation and the 3DGS model](#1-notation-and-the-3dgs-model)
2. [Data preparation for an aerial tile](#2-data-preparation-for-an-aerial-tile)
3. [Synthetic training views](#3-synthetic-training-views)
4. [The level schedule](#4-the-level-schedule)
5. [The LOD tree](#5-the-lod-tree)
6. [Rendering: cuts and the distance blend](#6-rendering-cuts-and-the-distance-blend)
7. [Construction of one scene](#7-construction-of-one-scene)
8. [Whole tile from subtiles](#8-whole-tile-from-subtiles)
9. [Evaluation](#9-evaluation)
10. [Parameters](#10-parameters)
11. [Limitations and simplifications](#11-limitations-and-simplifications)

---

## 0. The idea in words

This section explains what the method does and why, without formulas. The later sections give the details.

### 0.1 Why level of detail

A Gaussian model optimised by the compression pipeline (`pipeline.py`) is a single, flat set of Gaussians.
It is trained so that it looks right from the main hemisphere of cameras, and every Gaussian is drawn from
every viewpoint. When the camera moves far away, a building that covers a few pixels is still drawn with
thousands of small Gaussians. That costs time but adds nothing visible. When the camera moves closer than
the training cameras, the model shows its limits: it never saw the scene from that distance, so there is no
detail to show.

Level of detail (LOD) handles both cases. A far camera should get a small number of large Gaussians, a
close camera many small ones, and the change between them should be gradual so the viewer does not see it.
The usual LOD for point clouds simply drops points (draws every $n$-th point). That does not work well for
Gaussians: each Gaussian was optimised together with its neighbours, so removing some of them leaves holes
and wrong colours. The remaining ones would have to be larger and differently coloured to stand in for the
missing ones. So each coarse level has to be *trained* for the distance it is used at. That is what this
pipeline does.

### 0.2 Recap: the optimisation loop of the compression pipeline

The LOD construction reuses the building blocks of the compression pipeline. Each round of that loop does
the following:

1. **Train** the Gaussians on synthetic views rendered from the point cloud (DSORAC renderer), starting from
   a sample of the points.
2. **Measure** the result: render the model at the training cameras, compare it with the ground-truth images
   and get a per-pixel error map for every view.
3. **Project the error onto the points.** Every point of the cloud gets the average error of the pixels it
   falls on in the views that see it. This tells us *where in 3D* the model is wrong, not just in which image.
4. **Prune** Gaussians that are too large, too small or too transparent, to reach the target compression
   ratio.
5. **Add** new Gaussians at high-error points that no Gaussian covers yet, and **place new cameras** looking
   at clusters of high error, so the next training round has views of the problem areas.
6. **Train** again for a few thousand iterations, and repeat until quality stops improving.

The core idea is *measure the error, find where it is in 3D, add Gaussians and views there, retrain*.

### 0.3 How the LOD pipeline reuses the loop

The LOD pipeline runs the same kind of loop, with one change: **each round moves the cameras closer.** It
starts with cameras far away (level 0) and in each round halves their distance (`--radius_factor`), until it
reaches the main hemisphere of the compression pipeline, and then goes one step closer to the quadrants.
Every round produces one level of detail.

A *round* here means one pass of the outer loop (one iteration of `for loop in range(max_loops)` in
`pipeline.py`), not one optimiser step. Each round contains a full training run of thousands of gradient
iterations (5 000 per level, 7 000 on the final level). The compression pipeline repeats rounds *with the same
cameras* until the quality converges. The LOD pipeline does exactly one round per level and then moves the
cameras closer. The only exception is the final level, which gets one extra improvement round (Sec. 7.6).

| Compression loop | LOD round (one level $k$) |
|---|---|
| Train on the main and quadrant views | Level 0: train a normal 3DGS model on far views from a very sparse point sample (Sec. 7.1) |
| Measure the error at the training cameras | Render the *previous* level from the *new, closer* cameras: where does the coarse model fall apart when we come closer? (Sec. 7.2) |
| Project the error onto the points | Same projection, onto a denser point sample of this level (Sec. 4, 7.2) |
| Add Gaussians at uncovered high-error points | Find the Gaussians responsible for the high-error points and **replace** them with children, one at each point they own (Sec. 7.3, 7.4) |
| Retrain all Gaussians | Train **only the new children**. The parents stay frozen (Sec. 7.5) |
| Prune to reach the compression ratio | Remove children that became transparent. The level size is set by `--refine_frac` |
| New views at error clusters | Only on the final level, in one improvement round that is exactly the compression loop step (Sec. 7.6) |

Two differences matter most.

**Replace instead of add.** In the compression loop a new Gaussian is simply added to the model. Here the old
Gaussian is still needed, because it is the correct representation for the farther cameras it was trained
with. So it is kept, and the new, smaller Gaussians are linked to it as its *children*. The result is a tree:
every Gaussian of a finer level has exactly one parent on a coarser level. A parent gets a child at *every*
point it was responsible for, not only at the bad ones. When the parent disappears, its children cover the
whole area it covered, so no holes appear.

**Freeze the coarse levels.** If the parents were trained further on the close views, they would adapt to
those views and stop being correct from far away. So each level only learns from its own distance and
keeps that knowledge. (The blend fine-tune at the end, Sec. 7.7, relaxes this slightly to smooth the
transitions.)

The point samples get denser in the same way the cameras get closer. Level 0 starts from every 256th point,
and each next level may use 4× more points as positions for children. A far level therefore cannot have more
Gaussians than it needs, and a close level has enough candidate positions for fine detail.

### 0.4 Using the tree when rendering

At render time each parent looks at its own distance to the camera. If the camera is beyond the distance its
level was trained at, the parent is drawn and its children are not. If the camera is at or closer than the
children's training distance, only the children are drawn. In between, the parent fades out while the
children fade in, and the two weights always sum to one (Sec. 6.2). This happens per parent, so in one image
the nearby buildings are drawn with fine Gaussians and the distant hills with coarse ones. Gaussians with
(almost) zero weight are not sent to the rasteriser at all, which is where the speed-up comes from.

Fading by opacity is not the same as blending two images, so the half-faded states can look slightly wrong.
The last step of the pipeline therefore trains the whole tree once more on views rendered *with* the blend,
including views placed inside the transition bands (Sec. 7.7).

### 0.5 Large tiles

A 1 km² aerial tile with 20M points is too large for one run. It is cut into 64 overlapping subtiles, and each
one is built as above with a common set of camera distances so that the levels match. The trees are then
merged. Each subtile is trained on its core plus a buffer, so neighbouring subtiles both have their own
Gaussians in the overlap. During the merge every subtile keeps only those of its subtrees (a level 0
Gaussian with all its descendants) whose root lies inside its own core, and drops the subtrees rooted in its
buffer. The neighbour that owns that area keeps its own subtrees there. A kept subtree stays whole, even if
some of its children lie a little past the core border, so no parent loses its children. The merged tree is finally trained on views of the whole tile so the seams
between subtiles are trained with both sides present (Sec. 8).

---

## 1. Notation and the 3DGS model

A scene is a set of Gaussians $\mathcal G=\{g_i\}_{i=1}^N$. Gaussian $g_i$ has

* centre $\mu_i\in\mathbb R^3$,
* covariance $\Sigma_i = R_i S_i S_i^\top R_i^\top$ with rotation $R_i$ (unit quaternion $q_i$) and
  $S_i=\operatorname{diag}(e^{\sigma_{i,1}},e^{\sigma_{i,2}},e^{\sigma_{i,3}})$ (log-scales $\sigma_i$),
* opacity $\alpha_i=\operatorname{sigmoid}(o_i)$,
* view-dependent colour $c_i(\mathbf d)$ given by spherical harmonics (SH) of degree $\le 3$; the DC
  coefficient is $f_i^{dc}$, so the base colour is $C_0 f_i^{dc}+0.5$ with $C_0 = 1/(2\sqrt\pi)$.

For a camera $v$ the rasteriser projects each Gaussian to a 2D Gaussian with covariance
$\Sigma_i' = J W \Sigma_i W^\top J^\top$, sorts by depth and composites front to back:

$$
\hat I_v(u)=\sum_{i} c_i\,\alpha_i\,G_i'(u)\prod_{j<i}\bigl(1-\alpha_j G_j'(u)\bigr) + T(u)\,b ,
$$

where $G_i'(u)=\exp(-\tfrac12 (u-\mu_i')^\top\Sigma_i'^{-1}(u-\mu_i'))$, $T(u)$ is the remaining transmittance
and $b$ the background colour.

The parameters $\theta_i=(\mu_i,f_i,\sigma_i,q_i,o_i)$ are optimised with Adam on

$$
\mathcal L(\hat I, I) = (1-\lambda)\,\lVert \hat I - I\rVert_1 + \lambda\,\bigl(1-\operatorname{SSIM}(\hat I, I)\bigr),\qquad \lambda = 0.2 .
$$

Training images come with an alpha mask $A$ (pixels without points are transparent). Each iteration draws a
random background $b\sim\mathcal U[0,1]^3$ and composites the premultiplied ground truth over it,
$I \leftarrow I + (1-A)\,b$, so Gaussians cannot "paint" the background.

Coordinate frame used everywhere (`dataset.py:read_point_cloud`, `js/LasLoader.js`): for LAS coordinates
$(E,N,Z)$ (easting, northing, height)

$$
x = E - \tfrac12(E_{\min}+E_{\max}),\qquad y = Z - Z_{\min},\qquad z = -\bigl(N - \tfrac12(N_{\min}+N_{\max})\bigr),
$$

i.e. $y$ is up and every LAS file is centred on itself.

---

## 2. Data preparation for an aerial tile

`scripts/prepare_tile.py` turns an ARSO GKOT tile (`.laz`, LAS 1.4, point format 8 with RGB) into the input
of the pipeline.

1. **LAZ to LAS** (laspy with the `lazrs` backend). All attributes are copied.
2. **Noise removal.** Points of ASPRS classes 7 (low noise) and 18 (high noise) are dropped; they would become
   floating Gaussians. Everything else (ground, vegetation, buildings, bridges, unclassified) is kept.
3. **Local origin.** $E \leftarrow E - E_0$, $N\leftarrow N-N_0$ with $(E_0, N_0)$ the lower-left corner of the
   tile rounded to a metre (for GKOT_394_88: $(394000, 88000)$). The capture renderer stores positions as
   `float32` *before* centring them; at $E\approx 4\cdot10^5$ m the `float32` spacing is $2^{-5}$ m $\approx 3$ cm,
   after the shift it is below $10^{-4}$ m. Heights are unchanged; the origin is written to `tiles.json`, so
   results can be georeferenced again.
4. **No normals.** They are not computed. The DSORAC renderer (`POINTS` mode of `capture.js`) does not use
   them, and the only other consumer, the error projection (Sec. 7.2), falls back to weight $1$ without them.
5. **Subtiles.** The tile is cut into a grid of square *cores* of side $a=125$ m. Subtile $s=(i,j)$ contains
   the points of its core grown by a buffer $\beta=12.5$ m on every side,

   $$
   \mathcal P_s=\{p : E\in[ia-\beta,(i+1)a+\beta),\ N\in[ja-\beta,(j+1)a+\beta)\},
   $$

   so a subtile is $150\times150$ m. The cores $\mathcal C_s$ partition the plane (the outer cores are open to
   $\pm\infty$), so every point has exactly one core. GKOT_394_88 gives $8\times 8=64$ subtiles of
   290k–550k points (20.4M points in the tile after noise removal).

---

## 3. Synthetic training views

### 3.1 Camera model

All views are pinhole cameras of $W\times H = 1024\times512$ pixels with vertical field of view
$\varphi = 45^\circ$, so the focal length is

$$
f_{\text{ref}} = \frac{H}{2\tan(\varphi/2)} \approx 618\ \text{px},
$$

and the half horizontal field of view is $\alpha=\arctan\bigl(\tfrac{W}{H}\tan\tfrac\varphi2\bigr)\approx 39.6^\circ$.
The images are rendered from the point cloud with the DSORAC renderer (depth-, distance- and density-aware
filling of the gaps between projected points), exactly as in the compression pipeline.

### 3.2 Scene layout (`dataset.py:scene_layout`)

The points are reduced to voxel centroids $V$ (voxel $=1\%$ of the largest bounding-box side). From the
eigenvalues $\lambda_1\ge\lambda_2\ge\lambda_3$ of their covariance, with $s_k=\sqrt{\lambda_k}$,

$$
\text{planarity}=\frac{s_2-s_3}{s_1},\qquad \text{sphericity}=\frac{s_3}{s_1}.
$$

If sphericity > planarity the scene is an *object* (full sphere of cameras), otherwise *terrain*
(hemisphere + four quadrant hemispheres); subtiles of a tile are always treated as terrain (`--terrain`).

* Target $t$: centroid of $V$; for terrain its height is set to the 2nd percentile of $y$ within $a/4$ of the
  centroid plus $2\%$ of the height range (the "floor").
* Main radius: with $R=\max_{v\in V}\lVert v-t\rVert$,

  $$
  h = \frac{R}{\sin\alpha},
  $$

  the distance at which a sphere of radius $R$ just fits into the horizontal field of view.
* Quadrants $q=(\pm,\pm)$ around the centroid: target $t_q$ = centroid of the quadrant's voxels (floor
  height as above), radius $h_q=\max(R_q/\sin\alpha,\ h/4)$.

### 3.3 Camera positions

$n$ cameras on a Fibonacci (hemi)sphere of radius $r$ around a target $t$ all look at $t$:

$$
y_k = y_0 + (1-y_0)\frac{k+\frac12}{n},\quad \rho_k=\sqrt{1-y_k^2},\quad \phi_k=(k+\tfrac12)\,\pi(3-\sqrt5)+\phi_0,\quad
e_k = t + r\,(\rho_k\cos\phi_k,\ y_k,\ \rho_k\sin\phi_k),
$$

with $y_0=-1$ for a full sphere and $y_0=\sin(\text{minimum elevation})$ for a hemisphere; $\phi_0$ is a random
azimuth phase where used (Sec. 8.4). This gives approximately uniform directions.

---

## 4. The level schedule

The schedule fixes two things for every level: **how far away its cameras are** and **how many points it may
use** as positions for Gaussians. Both change by a constant factor per level. The cameras get $\rho$ times
closer, so a Gaussian of a given size covers $\rho$ times more pixels. The point sample gets $\gamma$ times
denser, so the level has enough positions to put that extra detail. The main hemisphere of the compression
pipeline is one of the levels ($k=m$), so the finest levels connect directly to the existing pipeline.

Let $m$ (`--far_levels`, default 2) be the number of levels *farther* than the main hemisphere. There are
$L=m+2$ levels $k=0,\dots,m+1$; level $0$ is the coarsest.

**Camera radii.** With ratio $\rho$ (`--radius_factor`, default 2),

$$
r_k = h\,\rho^{\,m-k}\quad (k=0,\dots,m),\qquad r_{m+1} = r_F .
$$

So $r_m=h$ is the main hemisphere of the compression pipeline and the far levels are $\rho, \rho^2,\dots$ times
farther. For a single scene $r_F$ is the mean radius of the quadrants captured at the final level (capped at
$r_m/1.25$); for subtiles of a tile it is fixed to $r_F = h/\rho$ (Sec. 8.1).

| | level 0 | level 1 | level 2 | level 3 (final) |
|---|---|---|---|---|
| bezigrad ($h=277$ m) | 1109 m | 555 m | 277 m | 139 m |
| GKOT subtiles ($h^*=190$ m) | 760 m | 380 m | 190 m | 95 m |

**Cameras per level.** Levels $k<m$: one sphere of `--far_cams` (120) cameras at $r_k$ around $t$; level $m$:
200 cameras at $h$ (250 for a full sphere); level $m+1$: 200 cameras on each *selected* quadrant hemisphere
(Sec. 7.5), or error-driven close-ups for objects.

**Point samples (pools).** Level $k$ uses every $s_k$-th point of the cloud,

$$
s_k = s_F\,\gamma^{\,m+1-k},\qquad \mathcal P_k=\{p_j : j\equiv 0 \pmod{s_k}\},
$$

with $s_F$ = `--final_sampling` (4) and $\gamma$ = `--sampling_factor` (4), giving $s=(256, 64, 16, 4)$. Since
$s_k$ divides $s_{k-1}$, the pools are nested, $\mathcal P_0\subset\mathcal P_1\subset\dots\subset\mathcal P_{m+1}$.
$\mathcal P_0$ initialises the level 0 optimisation; $\mathcal P_k$ is the candidate set for the children of
level $k$. The images of every level are always rendered from the *full* cloud.

---

## 5. The LOD tree

All levels are stored together in one model. Every Gaussian records which level it belongs to, which
coarser Gaussian it replaces (its parent) and on which level its own children live, if it has any. With
these three numbers the renderer can decide for any camera which Gaussians to draw. The training scripts use
them to decide which Gaussians may change.

A LOD state (`lod_tree.py`) is one flat set of Gaussians of all levels, with three integers per Gaussian:

* $\ell_i\in\{0,\dots,L-1\}$: its level, i.e. the cameras it was trained with;
* $\pi_i$: index of its parent (the Gaussian it replaces when the camera comes closer), $\pi_i=-1$ on level 0;
* $\kappa_i$: the level of its children, $\kappa_i=-1$ for a leaf.

Invariants (checked in `lod_merge.py`): $\pi_i\ge0 \Rightarrow \kappa_{\pi_i}=\ell_i > \ell_{\pi_i}$; all
children of a node are on the same level $\kappa_i$, which may be more than one level below $\ell_i$ (a node that
was good enough at level $k$ can still be refined at level $k+1$). The state also stores the radii $r_k$ and
$f_{\text{ref}}$.

The ancestors of $i$ are $\mathcal A(i)=\{\pi_i,\pi_{\pi_i},\dots\}$; the root $\operatorname{root}(i)$ is the ancestor
on level 0.

**Files.** `lod_state.pth` (PyTorch, everything); `point_cloud/iteration_N/point_cloud.ply` (all Gaussians in
the standard 3DGS PLY layout, so other viewers can open it, but they draw all levels on top of each other) and
`lod.npz` next to it ($\ell,\pi,\kappa,r,f_{\text{ref}}$).

---

## 6. Rendering: cuts and the distance blend

There are two ways to choose what to draw from the tree. A **cut** takes one level as a whole, as if the
camera were exactly at that level's distance everywhere. It is used during construction, to train and to
measure one level at a time. The **distance blend** is what a viewer uses. Each parent decides from its own
distance to the camera whether it, its children, or a mix of both is drawn. So one image can contain several
levels at once.

Both selections produce per-Gaussian weights $w_i\in[0,1]$. The renderer draws the Gaussians with
$w_i\ge\varepsilon=1/255$ with opacity $\alpha_i w_i$, i.e. $o_i'=\operatorname{logit}(\operatorname{sigmoid}(o_i)\,w_i)$
(`lod_tree.py:view_model`). The result is an ordinary `GaussianModel`, so the unmodified CUDA rasteriser draws
it, and because its tensors are indexed from the full parameters, gradients flow back to the tree.

### 6.1 Cut of level $k$

$$
\operatorname{cut}(k)=\{\,i : \ell_i\le k \ \wedge\ (\kappa_i<0 \ \vee\ \kappa_i>k)\,\},\qquad w_i = [\,i\in\operatorname{cut}(k)\,].
$$

It is the representation of level $k$: every Gaussian created up to level $k$ that was not replaced by children
at a level $\le k$. Every root-to-leaf path contains exactly one member of each cut. Cuts are used to train
and measure a level; `finest` is the set of all leaves ($\kappa_i<0$).

### 6.2 Distance blend

For a camera with centre $e$ and focal length $f$ (in pixels), the *effective distance* of Gaussian $p$ is

$$
d_p = \lVert e-\mu_p\rVert\ \frac{f_{\text{ref}}}{f}\ \cdot \beta_{\text{bias}},
$$

so a camera with a longer focal length or higher resolution counts as closer (the footprint of a Gaussian in
pixels scales with $f/\lVert e-\mu\rVert$). $\beta_{\text{bias}}$ is 1 except in the viewer's LOD bias and the
blend training (Sec. 7.7). For orthographic and panoramic cameras (`render_views.py --lod`) $f$ is the
equivalent pixels per radian.

Every refined parent $p$ (children on level $c=\kappa_p$) fades out between the two radii its own level and
its children's level were trained at, linearly in $\log d$ and smoothed:

$$
x_p=\operatorname{clamp}\!\left(\frac{\log r_{c-1}-\log d_p}{\log r_{c-1}-\log r_c},\,0,\,1\right),\qquad
t_p = x_p^2(3-2x_p).
$$

$t_p=0$ for $d_p\ge r_{c-1}$ (only the parent), $t_p=1$ for $d_p\le r_c$ (only the children). The weight of a
Gaussian is

$$
w_i = \Bigl(\prod_{a\in\mathcal A(i)} t_a\Bigr)\cdot\begin{cases}1-t_i & \kappa_i\ge0\\ 1 & \kappa_i<0\end{cases}
$$

(computed top-down level by level, `lod_tree.py:blend_weights`).

**Partition of unity along every path.** For a path $a_0\to a_1\to\dots\to a_n$ (root to leaf), write
$T_j=\prod_{l<j}t_{a_l}$. Then $w_{a_j}=T_j(1-t_{a_j})$ for $j<n$ and $w_{a_n}=T_n$, and the sum telescopes:

$$
\sum_{j=0}^{n} w_{a_j} = \sum_{j<n}(T_j-T_{j+1}) + T_n = T_0 = 1 .
$$

So at every distance, along every branch, the parent and its descendants together have total weight 1: a
parent fades out exactly as fast as its children fade in. (With alpha compositing this is not an exact
image-space cross-fade, $\alpha w$ of overlapping Gaussians does not add linearly; the blend fine-tune, Sec. 7.7,
trains the in-between states for this reason.)

Consequences: the transition of a parent depends on *its own* distance, so all children of one parent switch
together (no cracks inside a parent), and in one image near parts of a scene are drawn finer than far parts.
Gaussians with $w<\varepsilon$ are not sent to the rasteriser at all, which is where the saving in drawn
Gaussians comes from.

---

## 7. Construction of one scene

`lod_pipeline.py`. Each step below names the script that does it.

The construction is the optimisation loop of Sec. 0.2, run once per level with the cameras moving closer
each time. After level 0 is trained, every further level repeats the same four steps:

1. **measure** how wrong the current (coarser) model looks from the new, closer cameras (7.2);
2. **assign** every point of the denser sample to the Gaussian that draws it (7.3);
3. **refine** the Gaussians with the highest error by giving them children at all their points (7.4);
4. **train** the children while everything coarser stays frozen (7.5).

The final level adds one round of the compression pipeline's improvement step (new points and new views at
error clusters, 7.6). A fine-tune of the whole tree with the distance blend (7.7) closes the construction.

### 7.1 Level 0 (`gs_runner.train_gaussians`)

Standard 3DGS on the level 0 views, initialised from $\mathcal P_0$, for 10 000 iterations with the
compression pipeline's settings (densification gradient threshold $10^{-3}$, so little densification).
The result becomes the tree with $\ell_i=0,\ \pi_i=\kappa_i=-1$ (`lod_refine.py --init_checkpoint`).

### 7.2 Error at the cameras of the next level (`lod_measure.py`, `lod.point_error`)

To decide where level $k$ needs detail, $\operatorname{cut}(k-1)$ is rendered at the cameras $\mathcal V_k$ of
level $k$ (which are $\rho$ times closer). Per pixel, after the same 8-bit quantisation as a saved PNG,

$$
e_v(u)=\frac13\sum_{c\in\{R,G,B\}}\bigl(\hat I_v(u)_c-I_v(u)_c\bigr)^2 .
$$

The maps are projected to the points of $\mathcal P_k$ (`optimization.compute_point_error`). For camera
$v=(K,R,\mathbf t)$ and point $p$: $p^c=Rp+\mathbf t$, $u=\pi(Kp^c)$; $p$ is visible if $u$ is inside the image,
$p^c_z>0$ and

$$
p^c_z \le (1+\epsilon)\, \min_{u'\in N_{3\times3}(u)} D_v(u'),\qquad \epsilon=0.01,
$$

where $D_v$ is the nearest-point depth buffer of all points (a $3\times3$ min-splat closes the holes between
points). The error of a point is the weighted mean over the views that see it,

$$
E(p)=\frac{\sum_{v} \omega_v(p)\,\tilde e_v(u_v(p))}{\sum_v \omega_v(p)},\qquad
\omega_v(p)=\begin{cases}\dfrac{|n_p\cdot(e_v-p)|}{\lVert e_v-p\rVert} & \text{with normals}\\ 1 & \text{without}\end{cases}
$$

($\tilde e_v$ bilinearly interpolated). Points no view sees get $E=-1$. The aerial tile has no normals, so
$\omega=1$.

### 7.3 Ownership: which Gaussian is responsible for a point (`lod_refine.py:assign_owner`)

Candidates are the Gaussians of $\operatorname{cut}(k-1)$. Every pool point $p\in\mathcal P_k$ is assigned to the
candidate that contributes most at $p$, among its $K=16$ nearest centres $\mathcal N_K(p)$:

$$
o(p)=\arg\max_{i\in\mathcal N_K(p)}\ \Bigl[\log\alpha_i-\tfrac12\,(p-\mu_i)^\top\Sigma_i^{-1}(p-\mu_i)\Bigr],
$$

i.e. the maximum of $\log(\alpha_i G_i(p))$, the log of the Gaussian's (unnormalised) density at $p$
($\Sigma_i^{-1}=R_iS_i^{-2}R_i^\top$). Unlike the nearest centre, this respects the shape: a long thin Gaussian
owns the points along it.

### 7.4 Which Gaussians are refined, and their children (`lod_refine.py:refine`)

For candidate $i$ let $\mathcal O_i=\{p\in\mathcal P_k: o(p)=i\}$ and $\mathcal O_i^+$ the owned points with
$E\ge0$. Its error is

$$
\bar E_i = \frac{1}{|\mathcal O_i^+|}\sum_{p\in\mathcal O_i^+}E(p).
$$

A candidate is *eligible* if it is a leaf, $|\mathcal O_i^+|>0$ and $|\mathcal O_i|\ge2$. The
$\lfloor\phi\,n_{\text{el}}\rceil$ eligible candidates with the highest $\bar E_i$ are refined
($\phi$ = `--refine_frac`, default 0.5).

A refined Gaussian $i$ gets **one child at every point it owns**, $p\in\mathcal O_i$. This is the essential
design decision: the children cover the whole support of the parent, so when the parent fades out nothing is
left uncovered. Child $j$ at point $p$ with colour $\mathbf c_p$:

$$
\mu_j=p,\quad f_j^{dc}=\frac{\mathbf c_p-0.5}{C_0},\ f_j^{rest}=0,\quad q_j=(1,0,0,0),\quad \alpha_j=0.1,
$$

$$
e^{\sigma_j}=\min\!\Bigl(\sqrt{\tfrac13\textstyle\sum_{l=1}^{3}\delta_l(p)^2},\ \max_a e^{\sigma_{i,a}}\Bigr)\cdot(1,1,1),
$$

with $\delta_l(p)$ the distance to the $l$-th nearest other pool point: an isotropic Gaussian as large as the
local point spacing, never larger than its parent. Then $\pi_j=i$, $\ell_j=k$, $\kappa_i=k$.

### 7.5 Training a level (`lod_train.py --mode cut`)

$\operatorname{cut}(k)$ is rendered at the cameras of level $k$ with the loss of Sec. 1, but only the new level is
optimised:

$$
\min_{\{\theta_j:\ \ell_j=k\}}\ \mathbb E_{v\in\mathcal V_k}\,\mathcal L\bigl(\hat I_v(\operatorname{cut}(k)),\, I_v\bigr).
$$

Implementation: Adam over all parameters, and after every step the rows with $\ell\ne k$ are restored, which is a
projection onto the constraint set. The coarse levels keep exactly what they learnt from farther away, which
is what makes them valid at their own distances. Learning rates are the 3DGS defaults (position
$1.6\cdot10^{-4}\cdot$ scene extent, exponentially decayed to $1.6\cdot10^{-6}$; SH DC $2.5\cdot10^{-3}$, higher SH
$/20$; opacity $0.025$; scale $0.005$; rotation $0.001$). No densification, because new Gaussians must have a parent;
new detail comes only from refinement. After training, children with $\alpha<0.005$ are removed (a parent
that loses all its children becomes a leaf again).

Levels $1..m$ use 5 000 iterations; the final level 7 000 (+3 000 for the improvement round).

### 7.6 Final level

**Which quadrants.** $\operatorname{cut}(m)$ is measured at its *own* cameras (radius $h$), and the error is
projected to $\mathcal P_{m+1}$. Quadrant $q$ gets the error share

$$
S_q=\frac{\sum_{p\in q,\ E(p)>0}E(p)}{\sum_{q'}\sum_{p\in q',\ E(p)>0}E(p)} .
$$

Quadrants are taken in decreasing $S_q$ until their sum reaches $\mu$ = `--quadrant_mass` (0.75), and only those
are captured (200 cameras each at radius $h_q$). Objects have no quadrants: `optimization.optimize` places
error-driven close-up views instead (below).

Then the level is built as in 7.2–7.5: measure $\operatorname{cut}(m)$ at the new cameras, refine, train.

**One improvement round** (as in the compression pipeline, `optimization.optimize`), measured with
$\operatorname{cut}(m+1)$ at the final cameras:

* *Points.* Candidates are the seen points of the full cloud (every 2nd point) farther than $2\delta$ from every Gaussian centre
  ($\delta$ = median point spacing). From them a budget $B=\eta N_{\text{Gauss}}$ ($\eta$ = `--add_frac`, 0.1) is
  sampled without replacement with probabilities
  $$P(p)=\frac{a}{M}+(1-a)\frac{E(p)^2}{\sum_{p'}E(p')^2},\qquad a=0.01,$$
  (exponential keys $\log U/P(p)$, the top $B$). Every sampled point becomes a child of its owner (7.3); an
  owner that was not refined yet is refined now and also gets children at all its pool points, so the
  coverage argument of 7.4 still holds.
* *Views.* The top 10% error points are clustered (DBSCAN, $\varepsilon=10\delta$, at least 20 points); for the
  $4\times30$ clusters with the largest error mass a camera is placed at $c+d\,n$, with $c$ the error-weighted centroid, $n$ the smallest-variance
  axis (oriented toward the existing cameras) and $d=\operatorname{clip}(2r/\tan(\text{fov}/2), 5, 10)$ m; up to 30
  views are chosen greedily by coverage of the residual error,
  $j^*=\arg\max_j\sum_{p}\omega_j(p)\,E_{\text{res}}(p)$, $E_{\text{res}}\leftarrow E_{\text{res}}(1-\omega_{j^*})$.

The new views are captured, added to the final dataset, and the final level trains for 3 000 more iterations.

### 7.7 Blend-aware fine-tune of the whole tree (`lod_train.py --mode blend`)

All Gaussians are trained for 4 000 iterations on the cameras of **all** levels, each view rendered with the
distance blend (Sec. 6.2) instead of a cut, with half the learning rates. With probability 0.5 the view is
rendered as if the camera were in the transition band of its level: for a view of level $k>0$

$$
\beta_{\text{bias}} = \exp(U),\quad U\sim\mathcal U\bigl[0,\ \log(r_{k-1}/r_k)\bigr],
$$

(for $k=0$, $U\sim\mathcal U[\log(r_1/r_0),0]$), so the half-faded states are trained as well. This removes
visible seams in the transitions, at the price that coarse levels are no longer purely what they learnt at
their own distance (`--blend_iters 0` disables it).

### 7.8 Per-level resume and outputs

After every level the state is saved (`levels/state_k.pth`); a rerun continues from the last finished one.
`lod.json` stores the layout, radii, sampling, the tree summary (Gaussians per level, refined count, size of
every cut) and the PSNR of $\operatorname{cut}(k)$ at the cameras of level $k$.

---

## 8. Whole tile from subtiles

`tile_lod_pipeline.py`. The per-scene construction (Sec. 7) works on scenes of the size of bezigrad
(250 m, ~1M points; its final level works on 125 m quadrants). An aerial tile of 1 km² with 20M points is
built from $8\times 8$ subtiles of that order instead, with three additions: a shared schedule, a merge, and a
fine-tune on the whole tile.

### 8.1 Shared schedule

The blend (Sec. 6.2) needs one set of radii for all Gaussians. Each subtile $s$ gets its own layout (target $t_s$,
quadrants) but all share

$$
h^* = \max_s h_s,\qquad r_k = h^*\rho^{m-k}\ (k\le m),\qquad r_{m+1}=h^*/\rho .
$$

Taking the maximum keeps every subtile fully in view at radius $h^*$. For GKOT_394_88, $h_s\in[158,190]$ m, so
$h^*=190$ m. Apart from `--h`, `--final_radius` and `--terrain`, `lod_pipeline.py` runs unchanged on each
subtile (points and colours of its 150 m window, including the buffer), and the subtiles are independent, so
they can run in parallel processes (`--part i/n`).

### 8.2 From the subtile frame to the tile frame

Every LAS file is centred on itself (Sec. 1), so subtile $s$ lives in its own frame. With the frame centres
$(c^E_s,c^N_s,Z^{\min}_s)$ of subtile and tile, a point moves to the tile frame by the translation

$$
\tau_s=\bigl(c^E_s-c^E,\ Z^{\min}_s-Z^{\min},\ -(c^N_s-c^N)\bigr),\qquad \mu\mapsto\mu+\tau_s .
$$

A translation leaves rotations, scales, opacities and SH coefficients unchanged, so it is applied to $\mu$
only. The core in the tile frame is $x\in[E_0^s-c^E,E_1^s-c^E)$, $z\in(-(N_1^s-c^N),-(N_0^s-c^N)]$.

### 8.3 Merge by subtrees (`lod_merge.py`)

A subtile tree contains Gaussians of its buffer, which overlap the neighbours' cores. Cropping each Gaussian by
its own centre would break the tree (a child inside the core whose parent is outside has no valid weight, a
parent kept without its children leaves a hole when it fades). Instead **whole subtrees** are kept or dropped by
their root:

$$
\text{keep}_s(i) \iff \operatorname{root}(i)+\tau_s\in\mathcal C_s .
$$

Since the roots of a subtree decide for all its members, the kept set is closed under parents and children,
every invariant of Sec. 5 holds, and the partition-of-unity argument of 6.2 applies unchanged to the merged
tree. The seam between subtiles is the boundary between the roots of neighbouring subtiles, the same at every
level. Because the roots of level 0 are large (sample of every 256th point), the subtrees reach a little across
the core boundary; as both neighbours trained their Gaussians against the same content in the buffer, the
two sides agree there up to the training error. The merged tree is the concatenation of the kept parts,
parent indices shifted by the number of Gaussians before them; $f_{\text{ref}}$ and the radii are shared, the
spatial learning-rate scale is the mean.

### 8.4 Fine-tune on the whole tile

The seams are then trained with both sides present. Views are captured from the **tile** LAS (all points,
no buffer edges). For level $k$ the camera targets lie on a regular grid over the tile with cell size

$$
\ell_k = a\,\frac{r_k}{r_m},
$$

(one target per subtile at radius $h^*$, one per $2\times2$ subtiles at $2h^*$, one per quadrant of a subtile at the
final radius), each at floor height (2nd percentile of $y$ within $\ell_k/2$, plus 2% of the height range).
Around each target $n_k = n_F\,2^{\,m+1-k}$ cameras ($n_F$ = `--ft_cams`, 6) are placed on a Fibonacci hemisphere of
radius $r_k$ with a random azimuth phase. As the number of targets grows 4× per level and $n_k$ halves, the
finer levels get more views in total; for the tile: $4\cdot48 + 16\cdot24 + 64\cdot12 + 256\cdot6 = 2880$ views.
Every 8th view is held out for evaluation; the rest train the merged tree with the blend-aware fine-tune of
Sec. 7.7 (8 000 iterations, half learning rates).

Held-out PSNR of the blend and of the finest level, per level, is reported before (merged, only subtile
training) and after this fine-tune; the difference measures what the whole-tile training adds at the seams.

---

## 9. Evaluation

* `lod.json` of a scene: PSNR of $\operatorname{cut}(k)$ at its own cameras (after the fine-tune).
* `lod_eval.py` renders any dataset in modes `blend`, `finest`, `cut k` (and optionally a flat model of the
  compression pipeline at chosen SH degrees) and reports per view PSNR, SSIM, Gaussians drawn (sent to the
  rasteriser), visible (non-zero screen radius) and render time.
* `experiments/lod_distance.py`: cameras on 8 Fibonacci directions at distances
  $d\in\{4,2.8,2,1.4,1,0.7,0.5,0.35,0.25\}\,h$ (closer views look at the quadrant targets in turn), GT
  captured from the cloud; plots PSNR and Gaussians drawn against distance.
* `render_views.py --lod blend|finest|k` and `evaluation.evaluate(..., lod=...)` evaluate on the usual evaluation
  views (`<scene>_eval/eval.json`).
* `lod_viewer.py`: interactive, shows Gaussians drawn per level and in transition.

---

## 10. Parameters

| Symbol | Argument | Default | Meaning |
|---|---|---|---|
| $m$ | `--far_levels` | 2 | levels farther than the main hemisphere ($L=m+2$ levels) |
| $\rho$ | `--radius_factor` | 2 | camera radius ratio between levels |
| $s_F$ | `--final_sampling` | 4 | every $s_F$-th point in the final pool |
| $\gamma$ | `--sampling_factor` | 4 | pool gets $\gamma\times$ sparser per level up |
| | `--far_cams`, `--cams` | 120, 200 | cameras per far sphere / per hemisphere at $h$ and per quadrant |
| $\mu$ | `--quadrant_mass` | 0.75 | error share the captured quadrants must hold |
| $\phi$ | `--refine_frac` | 0.5 | share of eligible Gaussians refined per level |
| $\eta$ | `--add_frac` | 0.1 | improvement round: added points per Gaussian |
| | `--iters0 / level_iters / final_iters / improve_iters / blend_iters` | 10k / 5k / 7k / 3k / 4k | iterations |
| $\varepsilon$ | `EPS_W` | 1/255 | weight below which a Gaussian is not drawn |
| $K$ | | 16 | nearest centres considered for ownership |
| $a, \beta$ | `prepare_tile.py --size --buffer` | 125 m, 12.5 m | subtile core and buffer |
| $n_F$ | `tile_lod_pipeline.py --ft_cams` | 6 | tile fine-tune views per final-level target |
| | `--ft_iters` | 8000 | tile fine-tune iterations |

---

## 11. Limitations and simplifications

* **Pools are every $s$-th point in file order**, like `points3D.txt` of the compression pipeline. LiDAR files
  are ordered by flight line and time, so a pool is approximately, not exactly, uniform in space.
* **Only leaves are refined**: once a Gaussian has children, later levels refine its descendants, never add
  more children to it.
* **Children start isotropic** with SH degree 0; shape and view dependence are learnt.
* **The transition depends on distance only**, not on the projected size of the parent or on the error it
  would cause; `--refine_frac` is a fixed share, not an error or Gaussian budget.
* **Blend opacity** $\alpha w$ is a cross-fade of opacities, not of images (Sec. 6.2); the blend fine-tune
  compensates for it empirically.
* **Tile seams** follow the roots of level 0 and are only as consistent as the two neighbouring subtiles agree in
  their buffers; the tile fine-tune trains them jointly, but with a limited number of views.
* **Far levels of a subtile** see the subtile alone, with empty surroundings beyond the buffer; in the merged
  tile the neighbours are present. The tile fine-tune (whose far views see the whole tile) is what reconciles
  this for the coarse levels.
