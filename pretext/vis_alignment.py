import os
import shutil
import numpy as np  
import torch  
from typing import Optional, Tuple
from PIL import Image, ImageDraw  

# 动态添加项目根目录到系统路径
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from dataset.scannet_base_dataset import DATASET_ROOT_DIR
from utils.io import write_ply, save_camera_params, _to_numpy


def _load_scene_points(scan_name: str) -> np.ndarray:
    raw = os.path.join(DATASET_ROOT_DIR, scan_name + "_vert.npy")
    aligned = os.path.join(DATASET_ROOT_DIR, scan_name + "_aligned_vert.npy")
    if os.path.isfile(raw):
        pts = np.load(raw)
    elif os.path.isfile(aligned):
        pts = np.load(aligned)
    else:
        raise FileNotFoundError(f"No point cloud found for {scan_name}")
    return pts[:, :3].astype(np.float32)


def _sample_indices(n: int, k: int) -> np.ndarray:
    if n <= 0 or k <= 0:
        return np.zeros((0,), dtype=np.int64)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    return np.random.choice(n, size=k, replace=False)


def visualize_alignment_sample(
    scan_name: str,
    pos_pts: np.ndarray,
    hard_pts: np.ndarray,
    out_dir: str,
    step: Optional[int] = None,
    pos_count: int = 1024,
    hard_count: int = 1024,
    image_array: Optional[np.ndarray] = None,
    image_path: Optional[str] = None,
    frame_id: Optional[str] = None,
    K: Optional[np.ndarray] = None,
    T_world_cam: Optional[np.ndarray] = None,
    crop_box: Optional[np.ndarray] = None,
    orig_dims: Optional[np.ndarray] = None,
    hard_metadata_list: Optional[list] = None,
):
    """
    可视化对齐样本，保存正样本和所有负样本的点云及图像。
    
    Args:
        scan_name: 场景名称
        pos_pts: 正样本点云 (N, 3)
        hard_pts: 困难负样本点云 (K, N, 3) 或 (N, 3)
        out_dir: 输出目录
        step: 训练步数
        pos_count: 正样本可视化点数
        hard_count: 每个负样本可视化点数
        image_array: 正样本图像数组 (3, H, W)
        image_path: 正样本图像路径
        frame_id: 正样本帧ID
        K: 正样本相机内参
        T_world_cam: 正样本相机外参
        crop_box: 正样本裁剪框
        orig_dims: 原始图像尺寸
        hard_metadata_list: 困难负样本元数据列表 list[dict]，长度为K
    """
    pos_np = _to_numpy(pos_pts).astype(np.float32)
    if pos_np.ndim > 2:
        pos_np = pos_np.reshape(-1, pos_np.shape[-1])

    hard_np = _to_numpy(hard_pts).astype(np.float32)
    
    # 保存正样本
    if pos_np.shape[0] > 0:
        pos_np = pos_np[_sample_indices(pos_np.shape[0], pos_count)]

    tag = f"step{step}" if step is not None else "preview"
    if frame_id is not None:
        tag = f"{tag}_f{frame_id}"
    base = os.path.join(out_dir, f"{scan_name}_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    
    # 保存正样本点云
    write_ply(base + "_pos.ply", pos_np if pos_np.size else np.zeros((0, 3), dtype=np.float32))

    # 保存所有负样本点云
    num_saved_hard = 0
    if hard_np.ndim == 3:  # (K, N, 3)
        K = hard_np.shape[0]
        for k in range(K):
            hard_k = hard_np[k]  # (N, 3)
            if hard_k.shape[0] > 0:
                hard_k_sampled = hard_k[_sample_indices(hard_k.shape[0], hard_count)]
            else:
                hard_k_sampled = np.zeros((0, 3), dtype=np.float32)
            
            # 文件名格式: {base}_hard{k}.ply
            write_ply(base + f"_hard{k}.ply", hard_k_sampled)
            num_saved_hard += 1
    elif hard_np.ndim == 2:  # (N, 3) - 单个负样本
        if hard_np.shape[0] > 0:
            hard_sampled = hard_np[_sample_indices(hard_np.shape[0], hard_count)]
        else:
            hard_sampled = np.zeros((0, 3), dtype=np.float32)
        write_ply(base + "_hard0.ply", hard_sampled)
        num_saved_hard = 1
    else:
        # 空的或者格式错误
        write_ply(base + "_hard0.ply", np.zeros((0, 3), dtype=np.float32))

    image_out = None
    # 保存正样本的图像上下文
    if image_path and os.path.isfile(image_path):
        try:
            with Image.open(image_path) as img:
                img = img.convert('RGB')
                
                if crop_box is not None and orig_dims is not None and image_array is not None:
                    # Get dimensions
                    orig_W, orig_H = _to_numpy(orig_dims)
                    resized_H, resized_W = _to_numpy(image_array).shape[1:]
                    
                    # Get crop box coordinates (which are in the resized space)
                    box_resized = _to_numpy(crop_box)
                    x0, y0, x1, y1 = box_resized
                    
                    # Scale the coordinates back to the original image space
                    box_original = [x0, y0, x1, y1]
                    
                    # Draw the correctly scaled box on the original, un-resized image
                    draw = ImageDraw.Draw(img)
                    draw.rectangle(box_original, outline="red", width=3)

                image_out = base + "_pos_context.png"
                img.save(image_out)
        except Exception as e:
            print(f"[Viz][Warning] Failed to draw context image: {e}")
            image_out = None

    # 保存所有困难负样本对应的图像
    num_saved_images = 0
    if hard_metadata_list:
        for k, hard_meta in enumerate(hard_metadata_list):
            if hard_meta is not None and isinstance(hard_meta, dict):
                with Image.open(hard_meta['image_path']) as img:
                    img = img.convert('RGB')
                    crop_box = hard_meta.get('crop_box', None)
                    # 根据文件读取img大小
                    orig_dims = img.size  # (W, H)
                    image_array = hard_meta.get('image_hw', None)
                    if crop_box is not None:
                        # Get dimensions
                        orig_W, orig_H = _to_numpy(orig_dims)
                        resized_H, resized_W = _to_numpy(image_array)
                        
                        # Get crop box coordinates (which are in the resized space)
                        box_resized = _to_numpy(crop_box)
                        x0, y0, x1, y1 = box_resized
                        
                        # Scale the coordinates back to the original image space
                        box_original = [x0, y0, x1, y1]
                        
                        # Draw the correctly scaled box on the original, un-resized image
                        draw = ImageDraw.Draw(img)
                        draw.rectangle(box_original, outline="red", width=3)

                        image_out = base + "_hard" + str(k) + "_img.png"
                        img.save(image_out)
                num_saved_images += 1

    return {
        "pos": pos_np.shape[0],
        "hard_count": num_saved_hard,
        "hard_images": num_saved_images,
        "out_base": base,
        "image_out": image_out,
    }
