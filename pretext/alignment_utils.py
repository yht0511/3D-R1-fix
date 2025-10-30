"""
Frustum utils
1. project 2d->3d
2. frustum mask
3. caculate aabb
4. random sample
"""
import torch
from typing import Tuple, Optional
import numpy as np
from PIL import Image
import os


def project_points(points_world: torch.Tensor,
                   K: torch.Tensor,
                   T_cam_world: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Project 3D points from world coordinates to 2D pixel coordinates.

    Args:
        points_world: (B,N,3) points in world frame.
        K: (B,3,3) camera intrinsics (fx, fy, cx, cy).
        T_cam_world: (B,4,4) world to camera transformation (extrinsics).

    Returns:
        uv: (B,N,2) pixel coordinates (u,v).
        z: (B,N) depth in camera frame (z > 0 is in front).
    """
    B, N, _ = points_world.shape
    device = points_world.device
    dtype = points_world.dtype

    # Add a dummy 1 for homogeneous coordinates
    homo = torch.cat([points_world, torch.ones(B, N, 1, device=device, dtype=dtype)], dim=-1)

    # Transform points from world to camera frame
    T_cam_world = T_cam_world.to(device=device, dtype=dtype)
    cam = homo @ T_cam_world.transpose(1, 2)
    xyz = cam[..., :3]

    # Project to image plane
    # Keep the true depth sign for masking while avoiding division by zero for uv.
    z_true = xyz[..., 2]
    z_div = torch.sign(z_true) * torch.clamp(z_true.abs(), min=1e-6)
    x = xyz[..., 0] / z_div
    y = xyz[..., 1] / z_div

    # Apply intrinsics to get pixel coordinates
    K = K.to(device=device, dtype=dtype)
    fx = K[:, 0, 0].unsqueeze(1)
    fy = K[:, 1, 1].unsqueeze(1)
    cx = K[:, 0, 2].unsqueeze(1)
    cy = K[:, 1, 2].unsqueeze(1)
    u = fx * x + cx
    v = fy * y + cy

    uv = torch.stack([u, v], dim=-1)
    return uv, z_true


def frustum_mask(points_world: torch.Tensor,
                 K: torch.Tensor,
                 T_cam_world: torch.Tensor,
                 image_hw: Tuple[int, int],
                 depth_min: float,
                 depth_max: float,
                 crop_box: Optional[Tuple[int, int, int, int]] = None) -> torch.Tensor:
    """
    Create a mask for points inside the camera frustum (view), with optional cropping.

    Args:
        points_world: (B,N,3) points in world frame.
        K: (B,3,3) camera intrinsics.
        T_cam_world: (B,4,4) world to camera extrinsics.
        image_hw: (H,W) original image height and width.
        depth_min, depth_max: min/max depth for clipping.
        crop_box: (x_min, y_min, x_max, y_max) optional crop region in pixel coordinates.

    Returns:
        mask: (B,N) boolean mask, True if a point is inside the frustum.
    """
    uv, depth = project_points(points_world, K, T_cam_world)
    if crop_box is not None:
        x_min, y_min, x_max, y_max = crop_box
    else:
        H, W = image_hw
        x_min, y_min, x_max, y_max = 0, 0, W, H
        
    u, v = uv[..., 0], uv[..., 1]

    # Inside
    cond = (depth > depth_min) & (depth < depth_max) & \
           (u >= x_min) & (u < x_max) & (v >= y_min) & (v < y_max)
    return cond


def visibility_mask_from_depth(points_world: torch.Tensor,
                               K: torch.Tensor,
                               T_cam_world: torch.Tensor,
                               image_hw: Tuple[int, int],
                               depth_map: torch.Tensor,
                               depth_tolerance: float = 0.03) -> torch.Tensor:
    """
    Compute visibility mask using a z-buffer style test from a depth map.

    Args:
        points_world: (B,N,3) points in world frame.
        K: (B,3,3) camera intrinsics.
        T_cam_world: (B,4,4) world->camera extrinsics.
        image_hw: (H,W) image size.
        depth_map: (H,W) or (B,H,W) depth in meters; zero for invalid.
        depth_tolerance: tolerance (meters) when comparing point depth to depth map.

    Returns:
        mask: (B,N) boolean, True if point is visible (not occluded).
    """
    B, N, _ = points_world.shape
    H, W = image_hw
    device = points_world.device

    uv, depth = project_points(points_world, K, T_cam_world)
    u = torch.round(uv[..., 0]).long()
    v = torch.round(uv[..., 1]).long()

    # in-bounds mask
    in_bounds = (u >= 0) & (u < W) & (v >= 0) & (v < H)

    # prepare depth map tensor
    if depth_map.dim() == 2:
        depth_map = depth_map.unsqueeze(0).expand(B, -1, -1)
    depth_map = depth_map.to(device)

    # gather per-point depth from the map
    # Clamp indices to avoid indexing errors (masked later by in_bounds)
    u_cl = u.clamp(0, W - 1)
    v_cl = v.clamp(0, H - 1)
    batch_ids = torch.arange(B, device=device).unsqueeze(1).expand(B, N)
    depth_img = depth_map[batch_ids, v_cl, u_cl]

    valid_depth = (depth > 0) & (depth_img > 0)
    visible = valid_depth & in_bounds & (depth <= depth_img + depth_tolerance)
    return visible


def compute_aabb(points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the Axis-Aligned Bounding Box (AABB) for a set of points.

    Args:
        points: (M,3) input points.
    Returns:
        min_xyz, max_xyz: two tensors of shape (3,) for the min and max corners.
    """
    return points.min(dim=0)[0], points.max(dim=0)[0]


def random_non_overlapping_region(global_points: torch.Tensor,
                                  pos_min: torch.Tensor,
                                  pos_max: torch.Tensor,
                                  max_retry: int = 5,
                                  scale_range=(0.8, 1.2)) -> torch.Tensor:
    """
    Sample a random "hard negative" region with low IoU with a given "positive" region.

    Strategy:
    1. Create a random candidate box.
    2. Check its IoU with the positive box.
    3. If IoU is low and it contains enough points, we're done.
    4. If it fails after several retries, just return a random subset of points.

    Args:
        global_points: (N,3) all points in the scene.
        pos_min, pos_max: AABB of the positive region.
        max_retry: max attempts to find a good negative region.
        scale_range: random scale factor for the negative box size.

    Returns:
        ids: indices of points inside the sampled negative region.
    """
    device = global_points.device
    gmin, gmax = global_points.min(0)[0], global_points.max(0)[0]
    size = pos_max - pos_min

    for _ in range(max_retry):
        # 1. Get a random size for the candidate box
        scale = torch.empty(3, device=device).uniform_(*scale_range)
        box_size = size * scale

        # 2. Pick a random starting point (min corner) within the global scene
        margin = 0.05 * (gmax - gmin)
        low = gmin + margin
        high = gmax - box_size - margin
        if (high - low).min() <= 0: # check if the sampling space is valid
            continue

        start_point = torch.empty(3, device=device).uniform_(0, 1) * (high - low) + low
        cand_min = start_point
        cand_max = start_point + box_size

        # 3. Calculate IoU.
        inter_min = torch.maximum(cand_min, pos_min)
        inter_max = torch.minimum(cand_max, pos_max)
        has_overlap = torch.all(inter_max > inter_min)

        if has_overlap:
            inter_vol = (inter_max - inter_min).clamp(min=0).prod()
            pos_vol = (pos_max - pos_min).prod()
            cand_vol = (cand_max - cand_min).prod()
            union_vol = pos_vol + cand_vol - inter_vol
            iou = inter_vol / (union_vol + 1e-6)
            if iou >= 0.05:
                continue  # IoU is too high

        # check if the box has enough points
        mask = ((global_points >= cand_min) & (global_points <= cand_max)).all(dim=-1)
        ids = torch.where(mask)[0]
        if ids.numel() >= 32:
            return ids

    # Return a random subset
    rand_ids = torch.randperm(global_points.shape[0], device=device)[:1024]
    return rand_ids

def load_intrinsic(file_path: str) -> torch.Tensor:
    """
    Load camera intrinsics from a text file.

    The file is expected to contain a 4x4 matrix in row-major order.

    Args:
        file_path: path to the intrinsics file.

    Returns:
        K: (3,3) camera intrinsics matrix.
    """
    mat = torch.from_numpy(
        np.loadtxt(file_path, dtype=np.float32)
    )
    assert mat.shape == (4, 4), "Intrinsics file should contain a 4x4 matrix."
    return mat[:3, :3]

def load_pose(file_path: str) -> torch.Tensor:
    """
    Load camera pose (extrinsics) from a text file.

    The file is expected to contain a 4x4 matrix in row-major order.

    Note:
    - ScanNet 提供的 `pose/*.txt` 通常为相机到世界坐标的变换 (T_world<-cam)。
      下游投影需要世界到相机 (T_cam<-world)，因此这里取逆。

    Args:
        file_path: path to the pose file.

    Returns:
        T_cam_world: (4,4) transformation matrix from world to camera frame.
    """
    mat = torch.from_numpy(
        np.loadtxt(file_path, dtype=np.float32)
    )
    assert mat.shape == (4, 4), "Pose file should contain a 4x4 matrix."
    # 返回世界->相机的外参
    return torch.linalg.inv(mat)


def matrix_to_quaternion_and_translation(matrix: torch.Tensor) -> torch.Tensor:
    """
    将4x4变换矩阵转换为7维向量 [tx, ty, tz, qx, qy, qz, qw]。
    """
    if matrix.dim() == 2:
        matrix = matrix.unsqueeze(0)
    
    B = matrix.shape[0]
    T = matrix[:, :3, 3]
    R = matrix[:, :3, :3]
    
    quaternions = torch.empty((B, 4), device=matrix.device, dtype=matrix.dtype)
    
    for i in range(B):
        r = R[i]
        tr = torch.trace(r)
        if tr > 0:
            S = torch.sqrt(tr + 1.0) * 2
            qw = 0.25 * S
            qx = (r[2, 1] - r[1, 2]) / S
            qy = (r[0, 2] - r[2, 0]) / S
            qz = (r[1, 0] - r[0, 1]) / S
        elif (r[0, 0] > r[1, 1]) and (r[0, 0] > r[2, 2]):
            S = torch.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            qw = (r[2, 1] - r[1, 2]) / S
            qx = 0.25 * S
            qy = (r[0, 1] + r[1, 0]) / S
            qz = (r[0, 2] + r[2, 0]) / S
        elif r[1, 1] > r[2, 2]:
            S = torch.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            qw = (r[0, 2] - r[2, 0]) / S
            qx = (r[0, 1] + r[1, 0]) / S
            qy = 0.25 * S
            qz = (r[1, 2] + r[2, 1]) / S
        else:
            S = torch.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            qw = (r[1, 0] - r[0, 1]) / S
            qx = (r[0, 2] + r[2, 0]) / S
            qy = (r[1, 2] + r[2, 1]) / S
            qz = 0.25 * S
        
        q = torch.stack([qx, qy, qz, qw])
        quaternions[i] = q / torch.linalg.norm(q)

    return torch.cat([T, quaternions], dim=1)


def rand_crop_box(H: int, W: int, ratio_range: Tuple[float, float]) -> Tuple[int, int, int, int]:
    """
    Generates a random crop box within the given height and width.
    
    Args:
        H: Image height.
        W: Image width.
        ratio_range: (min_ratio, max_ratio) for crop size relative to original image.
        
    Returns:
        (x0, y0, x1, y1) crop box coordinates.
    """
    r_min, r_max = ratio_range
    r_w = np.random.uniform(r_min, r_max)
    r_h = np.random.uniform(r_min, r_max)
    cw = max(8, int(W * r_w))
    ch = max(8, int(H * r_h))
    if cw >= W:
        cw = W - 1
    if ch >= H:
        ch = H - 1
    x0 = np.random.randint(0, W - cw)
    y0 = np.random.randint(0, H - ch)
    return x0, y0, x0 + cw, y0 + ch


def sample_fixed(points: np.ndarray, target: int) -> np.ndarray:
    """
    Sample a fixed number of points from the given point cloud.
    If there are fewer points than the target, sample with replacement.
    
    Args:
        points: (N, 3) or (N, D) point cloud.
        target: Target number of points to sample.
        
    Returns:
        sampled_points: (target, 3) or (target, D) sampled points.
    """
    n = points.shape[0]
    if n == 0:
        return np.zeros((target, points.shape[1] if points.ndim > 1 else 3), dtype=np.float32)
    idx = np.random.choice(n, target, replace=(n < target))
    return points[idx]

def match_intrinsics_to_resolution(K: torch.Tensor, image_hw: Tuple[int, int]) -> torch.Tensor:
        """Rescale intrinsics if stored for a different base resolution than the actual image."""
        H, W = image_hw
        if H <= 0 or W <= 0:
            return K
        K_new = K.clone()
        cx = K_new[0, 2].item()
        cy = K_new[1, 2].item()
        denom_w = max(cx * 2.0, 1e-6)
        denom_h = max(cy * 2.0, 1e-6)
        scale_w = W / denom_w
        scale_h = H / denom_h
        if abs(scale_w - 1.0) < 1e-3 and abs(scale_h - 1.0) < 1e-3:
            return K_new
        K_new[0, :] *= scale_w
        K_new[1, :] *= scale_h
        return K_new

def load_KT(scene_dir,frame_id,use_color_subdir="color",intrinsic_filename="intrinsic.txt",pose_subdir="pose"):
    img_path = os.path.join(scene_dir, use_color_subdir, f"{frame_id}.jpg")
    img = Image.open(img_path).convert('RGB')
    orig_W, orig_H = img.size

    K_path = os.path.join(scene_dir, intrinsic_filename)
    T_path = os.path.join(scene_dir, pose_subdir, f"{frame_id}.txt")
    K = load_intrinsic(K_path)
    T_wc = load_pose(T_path)

    depth_path = os.path.join(scene_dir, "depth", f"{frame_id}.png")
    depth_np = None
    image_hw_for_frustum = (orig_H, orig_W)

    if os.path.isfile(depth_path):
        with Image.open(depth_path) as d_img:
            depth_np = np.array(d_img).astype(np.float32)
        if depth_np.max() > 50.0:
            depth_np /= 1000.0
        
        dh, dw = depth_np.shape[:2]
        if (dh, dw) != (orig_H, orig_W):
            sx, sy = dw / float(orig_W), dh / float(orig_H)
            K = K.clone()
            K[0, 0] *= sx
            K[1, 1] *= sy
            K[0, 2] *= sx
            K[1, 2] *= sy
            image_hw_for_frustum = (dh, dw)
    K = match_intrinsics_to_resolution(K, image_hw_for_frustum)
    return img, K, T_wc, depth_np, image_hw_for_frustum, frame_id, img_path

def sample_positive_points(
    pc: np.ndarray,
    K: torch.Tensor,
    T: torch.Tensor,
    image_hw: Tuple[int, int],
    depth_map: Optional[np.ndarray],
    depth_min: float,
    depth_max: float,
    num_points: int,
    min_points: int = 256,
    pairing_mode: str = "local",
    crop_ratio_range: Tuple[float, float] = (0.5, 0.9),
    max_retry: int = 10,
    depth_tolerance: float = 0.03
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Sample positive points from the point cloud using frustum-based cropping.
    Unified method for both local and global pairing modes.
    
    This function is the authoritative implementation for positive sample generation,
    ensuring consistency with the visibility and frustum logic.
    
    Args:
        pc: (N, 3+) point cloud in world coordinates.
        K: (3, 3) camera intrinsics.
        T: (4, 4) world-to-camera transformation (extrinsics).
        image_hw: (H, W) image dimensions.
        depth_map: (H, W) depth map in meters, or None.
        depth_min: Minimum depth for frustum clipping.
        depth_max: Maximum depth for frustum clipping.
        num_points: Target number of points to sample.
        min_points: Minimum number of points required in the frustum.
        pairing_mode: "local" for cropped region, "global" for full image.
        crop_ratio_range: (min_ratio, max_ratio) for random crop size in local mode.
        max_retry: Maximum number of retries to find a valid crop in local mode.
        depth_tolerance: Tolerance for depth-based visibility check.
        
    Returns:
        sampled_points: (num_points, 3) sampled points, or None if failed.
        crop_box: (4,) [x0, y0, x1, y1] crop coordinates, or None if failed.
                  For global mode, returns [0, 0, W, H].
    """
    pts_t = torch.from_numpy(pc[:, :3]).float().unsqueeze(0)  # (1, N, 3)
    K_t = K.unsqueeze(0)  # (1, 3, 3)
    T_t = T.unsqueeze(0)  # (1, 4, 4)
    H, W = image_hw
    
    if pairing_mode == "local":
        # Local mode: try to find a valid crop region
        for attempt in range(max_retry):
            # Generate random crop box
            x0, y0, x1, y1 = rand_crop_box(H, W, crop_ratio_range)
            crop_box = (x0, y0, x1, y1)
            
            # Apply frustum mask with crop
            mask = frustum_mask(
                pts_t, K_t, T_t,
                image_hw,
                depth_min,
                depth_max,
                crop_box=crop_box
            )
            
            # Apply visibility mask if depth map is available
            if depth_map is not None:
                mask &= visibility_mask_from_depth(
                    pts_t, K_t, T_t,
                    image_hw,
                    torch.from_numpy(depth_map),
                    depth_tolerance=depth_tolerance
                )
            
            # Get visible points in this crop
            pos_pool = pc[mask.squeeze(0).numpy()]
            
            # Check if we have enough points
            if pos_pool.shape[0] >= min_points:
                pos_pts = sample_fixed(pos_pool, num_points)
                crop_box_coords = np.array([x0, y0, x1, y1], dtype=np.int32)
                return pos_pts, crop_box_coords
        
        # Failed to find valid crop after max_retry attempts
        return None, None
    
    else:  # global mode
        # Global mode: use the full image
        crop_box = (0, 0, W, H)
        
        # Apply frustum mask without crop
        mask = frustum_mask(
            pts_t, K_t, T_t,
            image_hw,
            depth_min,
            depth_max
        )
        
        # Apply visibility mask if depth map is available
        if depth_map is not None:
            mask &= visibility_mask_from_depth(
                pts_t, K_t, T_t,
                image_hw,
                torch.from_numpy(depth_map),
                depth_tolerance=depth_tolerance
            )
        
        # Get all visible points
        pos_pool = pc[mask.squeeze(0).numpy()]
        pos_pts = sample_fixed(pos_pool, num_points)
        crop_box_coords = np.array([0, 0, W, H], dtype=np.int32)
        
        return pos_pts, crop_box_coords


def process_local_view(
    img_np: np.ndarray,
    K: torch.Tensor,
    depth_np: np.ndarray,
    image_size: Tuple[int, int],
    crop_ratio: Tuple[float, float]
) -> Tuple[np.ndarray, torch.Tensor, np.ndarray, np.ndarray]:
    """
    Processes a local view by cropping and resizing the image, depth map,
    and adjusting camera intrinsics accordingly.
    """
    H, W = image_size
    x0, y0, x1, y1 = rand_crop_box(H, W, crop_ratio)
    crop_box_coords = np.array([x0, y0, x1, y1], dtype=np.int32)

    img_hwc = img_np.transpose(1, 2, 0)
    crop = img_hwc[y0:y1, x0:x1, :]
    cropH, cropW = crop.shape[:2]
    crop_img = Image.fromarray(crop.astype(np.uint8))
    
    outW, outH = W, H
    crop_img = crop_img.resize((outW, outH))
    img_np_new = np.array(crop_img).transpose(2, 0, 1)

    sx, sy = outW / float(cropW), outH / float(cropH)
    
    M_transform = torch.tensor([
        [sx, 0, -x0 * sx],
        [0, sy, -y0 * sy],
        [0, 0, 1]
    ], dtype=K.dtype, device=K.device)
    
    K_new = M_transform @ K

    depth_new_np = None
    if depth_np is not None:
        depth_crop = depth_np[y0:y1, x0:x1]
        depth_crop_img = Image.fromarray((depth_crop * 1000.0).astype(np.uint16))
        depth_crop_img = depth_crop_img.resize((W, H), resample=Image.Resampling.NEAREST)
        depth_new_np = np.array(depth_crop_img).astype(np.float32) / 1000.0

    return img_np_new, K_new, depth_new_np, crop_box_coords


# def sample_frustum_based_hard_negatives(
#     global_points: torch.Tensor,
#     K: torch.Tensor,
#     T_cam_world: torch.Tensor,
#     image_hw: Tuple[int, int],
#     pos_crop_box: Tuple[int, int, int, int],
#     depth_min: float,
#     depth_max: float,
#     num_samples: int = 1,
#     max_retry: int = 10,
#     min_iou: float = 0.0,
#     max_iou: float = 0.05,
# ) -> list:
#     """
#     生成基于视锥体裁剪的困难负样本，而不是使用 AABB。
    
#     这个方法通过在图像上随机采样其他裁剪区域，然后使用视锥体裁剪来提取对应的点云，
#     从而保证负样本的几何分布与正样本一致（都是视锥形），避免模型学到形状捷径。
    
#     Args:
#         global_points: (N,3) 整个场景的点云
#         K: (3,3) 相机内参
#         T_cam_world: (4,4) 世界到相机的变换矩阵
#         image_hw: (H, W) 图像尺寸
#         pos_crop_box: (x0, y0, x1, y1) 正样本的裁剪框
#         depth_min, depth_max: 深度范围
#         num_samples: 要生成的困难负样本数量
#         max_retry: 每个负样本的最大重试次数
#         min_iou, max_iou: 与正样本裁剪框的 IoU 范围
        
#     Returns:
#         hard_negative_indices_list: 每个困难负样本对应的点云索引列表
#     """
#     H, W = image_hw
#     x0_pos, y0_pos, x1_pos, y1_pos = pos_crop_box
#     pos_w, pos_h = x1_pos - x0_pos, y1_pos - y0_pos
    
#     hard_negative_indices_list = []
    
#     for _ in range(num_samples):
#         success = False
#         for attempt in range(max_retry):
#             # 生成一个随机的裁剪框，尺寸与正样本相近
#             scale_w = np.random.uniform(0.8, 1.2)
#             scale_h = np.random.uniform(0.8, 1.2)
            
#             crop_w = int(pos_w * scale_w)
#             crop_h = int(pos_h * scale_h)
#             crop_w = max(8, min(crop_w, W))
#             crop_h = max(8, min(crop_h, H))
            
#             # 随机选择起始位置
#             x0_neg = np.random.randint(0, max(1, W - crop_w))
#             y0_neg = np.random.randint(0, max(1, H - crop_h))
#             x1_neg = x0_neg + crop_w
#             y1_neg = y0_neg + crop_h
            
#             # 计算与正样本裁剪框的 IoU
#             inter_x0 = max(x0_pos, x0_neg)
#             inter_y0 = max(y0_pos, y0_neg)
#             inter_x1 = min(x1_pos, x1_neg)
#             inter_y1 = min(y1_pos, y1_neg)
            
#             inter_w = max(0, inter_x1 - inter_x0)
#             inter_h = max(0, inter_y1 - inter_y0)
#             inter_area = inter_w * inter_h
            
#             pos_area = pos_w * pos_h
#             neg_area = crop_w * crop_h
#             union_area = pos_area + neg_area - inter_area
            
#             iou = inter_area / (union_area + 1e-6)
            
#             # 检查 IoU 是否在目标范围内
#             if not (min_iou <= iou <= max_iou):
#                 continue
            
#             # 使用视锥体裁剪提取这个区域对应的点云
#             pts_t = global_points.unsqueeze(0)  # (1, N, 3)
#             K_t = K.unsqueeze(0)  # (1, 3, 3)
#             T_t = T_cam_world.unsqueeze(0)  # (1, 4, 4)
            
#             mask = frustum_mask(
#                 pts_t, K_t, T_t, 
#                 image_hw, 
#                 depth_min, 
#                 depth_max, 
#                 crop_box=(x0_neg, y0_neg, x1_neg, y1_neg)
#             )
            
#             indices = torch.where(mask.squeeze(0))[0]
            
#             # 检查是否有足够的点
#             if indices.numel() >= 32:
#                 hard_negative_indices_list.append(indices)
#                 success = True
#                 break
        
#         # 如果所有尝试都失败，使用随机点作为后备
#         if not success:
#             rand_ids = torch.randperm(global_points.shape[0], device=global_points.device)[:1024]
#             hard_negative_indices_list.append(rand_ids)
    
#     return hard_negative_indices_list


def sample_multiview_hard_negatives(
    global_points_np: np.ndarray,
    scene_dir: str,
    pos_frame_id: str,
    depth_min: float,
    depth_max: float,
    num_samples: int = 1,
    local_sample_points: int = 1024,
    min_local_points: int = 128,
    max_retry: int = 10,
    color_subdir: str = "color",
    pose_subdir: str = "pose",
    depth_subdir: str = "depth",
    intrinsic_filename: str = "intrinsic_depth.txt",
    crop_ratio_range: Tuple[float, float] = (0.5, 0.9),
    depth_tolerance: float = 0.03,
    image_hw: Optional[Tuple[int, int]] = None
) -> Tuple[list, list]:
    """
    Generates hard negative samples from different views within the same scene.

    This rewritten version ensures maximum consistency with positive sample generation
    by delegating the core sampling logic to `sample_positive_points`. Its main
    responsibility is to find a valid alternative camera view (context) and then
    invoke the standard sampling procedure on it.
    """
    import os
    from PIL import Image

    color_dir = os.path.join(scene_dir, color_subdir)
    if not os.path.exists(color_dir):
        return [], []

    frames = [f for f in os.listdir(color_dir) if f.endswith('.jpg')]
    if not frames:
        return [], []

    stems = sorted([os.path.splitext(f)[0] for f in frames], key=lambda x: int(x))
    candidate_frames = [f for f in stems if f != str(pos_frame_id)]

    if not candidate_frames:
        return [], []

    hard_negative_indices_list = []
    hard_negative_metadata_list = []

    for _ in range(num_samples):
        success = False
        for attempt in range(max_retry):
            neg_frame_id = np.random.choice(candidate_frames)
            neg_frame_id = 720

            try:
                # --- 1. Load the negative view's data ---
                img, K_neg, T_neg, depth_np_neg, image_hw_for_frustum, frame_id, img_path = load_KT(
                    scene_dir, neg_frame_id, color_subdir, intrinsic_filename, pose_subdir
                )

                # --- 2. Delegate the sampling logic to the "positive" function ---
                # This ensures the core frustum/visibility logic is IDENTICAL.
                neg_pts, crop_box_coords = sample_positive_points(
                    pc=global_points_np,
                    K=K_neg,
                    T=T_neg,
                    image_hw=image_hw_for_frustum,
                    depth_map=depth_np_neg,
                    depth_min=depth_min,
                    depth_max=depth_max,
                    num_points=local_sample_points,
                    min_points=min_local_points,
                    pairing_mode="local",  # Hard negatives are always "local" crops
                    crop_ratio_range=crop_ratio_range,
                    max_retry=10, # Give it a few tries to find a crop
                    depth_tolerance=depth_tolerance
                )

                # --- 3. Check if sampling was successful ---
                if neg_pts is not None:
                    # To get indices, we need to find which points from the global cloud
                    # landed in the sampled frustum. Re-run the mask calculation.
                    pts_t = torch.from_numpy(global_points_np[:, :3]).float().unsqueeze(0)
                    K_t = K_neg.unsqueeze(0)
                    T_t = T_neg.unsqueeze(0)
                    
                    mask = frustum_mask(
                        pts_t, K_t, T_t,
                        image_hw_for_frustum,
                        depth_min,
                        depth_max,
                        crop_box=tuple(crop_box_coords)
                    )
                    
                    if depth_np_neg is not None:
                        mask &= visibility_mask_from_depth(
                            pts_t, K_t, T_t,
                            image_hw_for_frustum,
                            torch.from_numpy(depth_np_neg),
                            depth_tolerance
                        )
                    
                    indices = torch.where(mask.squeeze(0))[0]

                    hard_negative_indices_list.append(indices)
                    
                    metadata = {
                        'frame_id': neg_frame_id, 'K': K_neg, 'T': T_neg,
                        'crop_box': torch.tensor(crop_box_coords, dtype=torch.int32),
                        'image_path': img_path, 'image_hw': image_hw_for_frustum,
                    }
                    hard_negative_metadata_list.append(metadata)
                    success = True
                    break

            except ZeroDivisionError as e:
                # print(f"Debug: Error processing neg frame {neg_frame_id}: {e}")
                continue
        
        if not success:
            # Fallback if no valid negative view could be found
            print(f"[Warning] Failed to find hard negative after {max_retry} retries, using random points.")
            rand_ids = torch.randperm(global_points_np.shape[0])[:local_sample_points]
            hard_negative_indices_list.append(rand_ids)
            hard_negative_metadata_list.append(None)
            
    return hard_negative_indices_list, hard_negative_metadata_list