"""
ScanNet dataset loader for alignment pretext tasks.
This implementation is a complete rewrite based on the principles of frustum_visualize.py
to ensure geometric correctness. All frustum calculations are performed in the original
image coordinate system before any image resizing or cropping for the network.
"""

import os
import torch
import random
import numpy as np
from torch.utils.data import Dataset, default_collate
from typing import Dict, Any, Tuple, List
from PIL import Image

from pretext.alignment_utils import (
    sample_multiview_hard_negatives,
    sample_positive_points,
    sample_fixed,
    load_intrinsic,
    load_pose,
    match_intrinsics_to_resolution,
    load_KT
)
from dataset.scannet_base_dataset import DATASET_ROOT_DIR


def custom_collate_fn(batch: List[Dict]) -> Dict:
    """
    自定义 collate 函数，用于正确处理 hard_metadata。
    
    hard_metadata 结构：
    - 单个样本：list[dict]，长度为 num_hard_negatives
    - Batch后：list[list[dict]]，长度为 batch_size
    
    每个 dict 包含：{frame_id, K, T, crop_box, image_path, image_hw}
    """
    # 提取所有的 hard_metadata（它们是列表）
    hard_metadata_batch = [item.pop('hard_metadata') for item in batch]
    
    # 使用默认 collate 处理其他字段
    collated = default_collate(batch)
    
    # 将 hard_metadata 添加回去（保持为 list[list[dict]]）
    collated['hard_metadata'] = hard_metadata_batch
    
    return collated

class ImagePointAlignmentDataset(Dataset):
    """
    Wraps a ScanNet-style dataset to create image-point cloud pairs.
    It strictly follows the principle of separating geometric calculations from
    image pre-processing for the neural network.
    """
    def __init__(self,
                 base_dataset,
                 image_root: str,
                 camera_meta_root: str = "",
                 local_sample_points: int = 1024,
                 min_local_points: int = 256,
                 num_hard_negatives: int = 1,
                 hard_negative_max_retry: int = 50,
                 pairing_mode: str = "local",
                 local_crop_ratio: Tuple[float, float] = (0.5, 0.9),
                 local_repeats: int = 1,
                 frustum_depth_min: float = 0.1,
                 frustum_depth_max: float = 10.0,
                 image_size: Tuple[int, int] = (384, 384),
                 frame_sample: str = "random",
                 use_color_subdir: str = "color",
                 pose_subdir: str = "pose",
                 intrinsic_filename: str = "intrinsic_depth.txt",
                 **kwargs): # Absorb unused params
        self.base = base_dataset
        self.image_root = image_root
        self.camera_root = camera_meta_root or image_root
        self.local_sample_points = local_sample_points
        self.min_local_points = min_local_points
        self.num_hard_negatives = num_hard_negatives
        self.hard_negative_max_retry = hard_negative_max_retry
        self.pairing_mode = pairing_mode
        self.local_crop_ratio = local_crop_ratio
        self.local_repeats = max(1, int(local_repeats))
        self.frustum_depth_min = frustum_depth_min
        self.frustum_depth_max = frustum_depth_max
        self.image_size = image_size
        self.frame_sample = frame_sample
        self.use_color_subdir = use_color_subdir
        self.pose_subdir = pose_subdir
        self.intrinsic_filename = intrinsic_filename

    def __len__(self):
        return len(self.base) * self.local_repeats

    def _scene_dir(self, scan_name: str) -> str:
        if hasattr(self.base, 'scan_names') and not scan_name.startswith('scene'):
            idx = int(scan_name)
            scan_name = self.base.scan_names[idx]
        return os.path.join(self.image_root, scan_name)

    def _pick_frame_id(self, scene_dir: str) -> str:
        color_dir = os.path.join(scene_dir, self.use_color_subdir)
        frames = [f for f in os.listdir(color_dir) if f.endswith('.jpg')]
        if not frames:
            raise FileNotFoundError(f"No jpg frames in {color_dir}")
        stems = sorted([os.path.splitext(f)[0] for f in frames], key=lambda x: int(x))
        if self.frame_sample == 'random':
            return random.choice(stems)
        elif self.frame_sample == 'middle':
            return stems[len(stems) // 2]
        else:
            return str(self.frame_sample) if str(self.frame_sample) in stems else random.choice(stems)

    def _load_raw_data(self, scan_name: str):
        """Loads all data without any geometric modifications."""
        scene_dir = self._scene_dir(scan_name)
        frame_id = self._pick_frame_id(scene_dir)
        return load_KT(scene_dir,frame_id,self.use_color_subdir,self.intrinsic_filename,self.pose_subdir)


    def __getitem__(self, idx: int) -> Dict[str, Any]:
        base_idx = idx % len(self.base)
        scan_name = self.base.scan_names[base_idx]
        scan_name = "scene0000_00"

        raw_vert_path = os.path.join(DATASET_ROOT_DIR, scan_name + "_vert.npy")
        pc = np.load(raw_vert_path) if os.path.isfile(raw_vert_path) else self.base[base_idx]['point_clouds']
        
        img_orig, K_orig, T, depth_orig, image_hw, frame_id, img_path = self._load_raw_data(scan_name)

        out_H, out_W = self.image_size
        
        # Use unified positive sampling method from alignment_utils
        pos_pts, crop_box_coords = sample_positive_points(
            pc=pc,
            K=K_orig,
            T=T,
            image_hw=image_hw,
            depth_map=depth_orig,
            depth_min=self.frustum_depth_min,
            depth_max=self.frustum_depth_max,
            num_points=self.local_sample_points,
            min_points=self.min_local_points,
            pairing_mode=self.pairing_mode,
            crop_ratio_range=self.local_crop_ratio,
            max_retry=10,
            depth_tolerance=0.03
        )
        
        if pos_pts is None:
            return self.__getitem__((idx + 1) % len(self))
        
        x0, y0, x1, y1 = crop_box_coords

        if self.pairing_mode == 'local':
            img_crop = img_orig.crop((x0, y0, x1, y1))
            final_img_pil = img_crop.resize((out_W, out_H), resample=Image.Resampling.BICUBIC)
            
            crop_W, crop_H = img_crop.size
            sx, sy = out_W / float(crop_W), out_H / float(crop_H)
            M_transform = torch.tensor([[sx, 0, -x0 * sx], [0, sy, -y0 * sy], [0, 0, 1]], dtype=K_orig.dtype, device=K_orig.device)
            final_K = M_transform @ K_orig

        else: # global mode
            final_img_pil = img_orig.resize((out_W, out_H), resample=Image.Resampling.BICUBIC)
            
            orig_W, orig_H = img_orig.size
            sx, sy = out_W / float(orig_W), out_H / float(orig_H)
            final_K = K_orig.clone()
            final_K[0, 0] *= sx
            final_K[1, 1] *= sy
            final_K[0, 2] *= sx
            final_K[1, 2] *= sy

        hard_patches = []
        hard_metadata = []
        if self.num_hard_negatives > 0:
            # 统一使用多视角困难负样本生成方法
            scene_dir = self._scene_dir(scan_name)
            hard_indices_list, hard_metadata_list = sample_multiview_hard_negatives(
                pc,
                scene_dir,
                frame_id,
                self.frustum_depth_min,
                self.frustum_depth_max,
                num_samples=self.num_hard_negatives,
                local_sample_points=self.local_sample_points,
                max_retry=self.hard_negative_max_retry,
                color_subdir=self.use_color_subdir,
                pose_subdir=self.pose_subdir,
                depth_subdir='depth',
                intrinsic_filename=self.intrinsic_filename,
                image_hw=image_hw,
                crop_ratio_range=self.local_crop_ratio
            )
            for ids in hard_indices_list:
                hard_patch = sample_fixed(pc[ids.cpu().numpy()], self.local_sample_points)
                hard_patches.append(hard_patch[:, :3].astype(np.float32))
            hard_metadata = hard_metadata_list
        if hard_patches:
            hard_pts = np.stack(hard_patches, axis=0)
        else:
            hard_pts = np.zeros((0, self.local_sample_points, 3), dtype=np.float32)

        final_img_np = np.array(final_img_pil).transpose(2, 0, 1)

        res = {
            'image': final_img_np.astype(np.float32) / 255.0,
            'K': final_K.cpu().numpy().astype(np.float32),
            'T_world_cam': T.cpu().numpy().astype(np.float32),
            'pts_pos': pos_pts[:, :3].astype(np.float32),
            'pts_hard': hard_pts.astype(np.float32),
            'hard_metadata': hard_metadata,  # 负样本元数据用于可视化
            'scan_name': scan_name,
            'frame_id': str(frame_id),
            'image_path': img_path,
            'crop_box': crop_box_coords,
            'orig_dims': np.array([image_hw[1], image_hw[0]], dtype=np.int32),
        }
        return res
