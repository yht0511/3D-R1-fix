
# python3 pretext/frustum_visualize.py --pose 720 --crop_box "300,0,320,240" # sw,sh,ew,eh
import os
import argparse
import sys
import re
from typing import Tuple, Optional

import torch  
import numpy as np  
from PIL import Image 

# 动态添加项目根目录到系统路径，以便导入其他模块
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import dataset.scannet_base_dataset as BS
import pretext.alignment_utils as FU
from utils.io import write_ply

# --- 全局常量 ---
# Blender可执行文件路径 (请根据您的系统进行修改)
BLENDER_EXECUTABLE_PATH_MACOS = '/Applications/Blender.app/Contents/MacOS/Blender'
BLENDER_EXECUTABLE_PATH_LINUX = 'blender'  # 假设已添加到系统PATH中
if sys.platform == 'darwin':
    BLENDER_EXECUTABLE_PATH = BLENDER_EXECUTABLE_PATH_MACOS
else:
    BLENDER_EXECUTABLE_PATH = BLENDER_EXECUTABLE_PATH_LINUX
# 临时文件存储目录
TEMP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', "temp"))


def setup_paths():
    """配置并创建所有必要的目录路径。"""
    if not os.path.exists(TEMP_DIR):
        os.makedirs(TEMP_DIR)
    
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    BS.BASE = base_dir
    BS.DATASET_ROOT_DIR = os.path.join(base_dir, "data", "scannet", "scannet_data")
    BS.DATASET_METADATA_DIR = os.path.join(base_dir, "data", "scannet", "meta_data")
    return base_dir

def parse_arguments() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Visualize camera frustum and point cloud intersection.")
    parser.add_argument("--scene_id", type=str, default="scene0000_00", help="Scene ID to visualize.")
    parser.add_argument("--pose_id", type=str, default="0", help="Pose ID to visualize.")
    parser.add_argument("--ply_path", type=str, default="", help="Optional path to an external point cloud file (PLY or NPY).")
    parser.add_argument("--crop_box", type=str, default=None, help="Optional crop box in 'xmin,ymin,xmax,ymax' format.")
    args = parser.parse_args()

    # 如果提供了外部点云路径，尝试从中自动检测 scene_id
    if args.ply_path:
        match = re.search(r"scene\d{4}_\d{2}", args.ply_path)
        if match:
            detected_scene_id = match.group(0)
            if detected_scene_id != args.scene_id:
                print(f"[Info] Auto-detected scene_id from ply_path: {detected_scene_id} (was {args.scene_id})")
                args.scene_id = detected_scene_id
    return args

def read_points_from_file(path: str) -> np.ndarray:
    """从PLY或NPY文件中读取点云数据。"""
    def read_ply_xyz(ply_path: str) -> np.ndarray:
        with open(ply_path, 'r') as f:
            lines = f.readlines()
        points = [list(map(float, line.strip().split())) for line in lines if re.match(r"^[-\d\.]+\s+[-\d\.]+\s+[-\d\.]+", line)]
        return np.array(points, dtype=np.float32)

    ext = os.path.splitext(path)[1].lower()
    if ext == '.ply':
        return read_ply_xyz(path)
    elif ext == '.npy':
        arr = np.load(path)
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise ValueError("NPY array must be of shape (N, 3[+])")
        return arr[:, :3].astype(np.float32)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

def load_point_cloud(args: argparse.Namespace) -> np.ndarray:
    """根据参数加载点云，从ScanNet数据集中加载。"""
    # 优先使用原始（未对齐）的点云，以匹配相机的原始位姿坐标系
    raw_vert_path = get_scannet_npy_path(args.scene_id)
    if os.path.isfile(raw_vert_path):
        try:
            raw_vertices = np.load(raw_vert_path)
            if raw_vertices.shape[1] >= 3:
                print("Using raw (unaligned) vertices for frustum check.")
                return raw_vertices[:, :3].astype(np.float32)
        except Exception as e:
            print(f"Failed to load raw vertices, falling back to aligned version: {e}")
    
    # 如果原始点云不可用，则加载对齐后的点云
    base_ds = BS.ScanNetBaseDataset(args=None, dataset_config=BS.DatasetConfig(), split_set="train")
    data = base_ds._get_scan_data(args.scene_id)
    print("Using aligned vertices for frustum check.")
    return data['point_clouds'][:, 0:3]

def load_camera_data(args: argparse.Namespace) -> Tuple[torch.Tensor, torch.Tensor, Optional[np.ndarray], Tuple[int, int]]:
    """加载相机内参、外参、深度图和图像尺寸。"""
    scene_dir = os.path.join(BS.BASE, "data", "scannet", "frames_square", "frames_square", args.scene_id)
    K = FU.load_intrinsic(os.path.join(scene_dir, "intrinsic_depth.txt"))
    pose = FU.load_pose(os.path.join(scene_dir, "pose", f"{args.pose_id}.txt"))
    depth_path = os.path.join(scene_dir, "depth", f"{args.pose_id}.png")

    image_h, image_w = 480, 640
    depth_np = None
    if os.path.isfile(depth_path):
        with Image.open(depth_path) as d_img:
            depth_np = np.array(d_img).astype(np.float32)
        if depth_np.max() > 50.0:  # 假设单位为毫米，转换为米
            depth_np /= 1000.0
        
        dh, dw = depth_np.shape[:2]
        if (dh, dw) != (image_h, image_w):
            # 如果深度图分辨率不同，则缩放内参以匹配
            sx, sy = dw / float(image_w), dh / float(image_h)
            K = K.clone()
            K[0, 0] *= sx; K[1, 1] *= sy
            K[0, 2] *= sx; K[1, 2] *= sy
            image_h, image_w = dh, dw
            
    return K, pose, depth_np, (image_h, image_w)

def get_scannet_npy_path(scene_id: str) -> str:
    """获取ScanNet场景的点云文件路径。"""
    ply_path = os.path.join(BS.DATASET_ROOT_DIR, scene_id + "_vert.npy")
    if not os.path.isfile(ply_path):
        raise FileNotFoundError(f"Point cloud file not found for scene_id '{scene_id}' at '{ply_path}'")
    return ply_path

def npy2ply(npy_path: str) -> str:
    """将NPY点云文件转换为PLY格式，并返回PLY文件路径。"""
    points = np.load(npy_path)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("NPY array must be of shape (N, 3[+])")
    ply_path = os.path.splitext(npy_path)[0] + ".ply"
    write_ply(ply_path, points[:, :3])
    return ply_path

def compute_and_save_frustum(points: np.ndarray, K: torch.Tensor, pose: torch.Tensor, image_hw: Tuple[int, int], 
                               depth_map: Optional[np.ndarray], crop_box: Optional[str], scene_id: str) -> Tuple[str, str]:
    """计算视锥，并保存视锥内外的点云。"""
    points_tensor = torch.from_numpy(points).float().unsqueeze(0)
    K, pose = K.unsqueeze(0), pose.unsqueeze(0)

    crop_box_parsed = None
    if crop_box:
        try:
            crop_box_parsed = tuple(map(int, crop_box.split(',')))
            assert len(crop_box_parsed) == 4, "Crop box must have 4 values"
        except (ValueError, AssertionError):
            raise ValueError("Invalid crop_box format. Expected 'xmin,ymin,xmax,ymax'")
    mask = FU.frustum_mask(points_tensor, K, pose, image_hw, 0.1, 10.0, crop_box=crop_box_parsed)

    if depth_map is not None:
        visible_mask = FU.visibility_mask_from_depth(
            points_tensor, K, pose, image_hw, torch.from_numpy(depth_map), depth_tolerance=0.03
        )
        mask &= visible_mask
        print("Applied depth-based visibility filtering.")

    mask_np = mask.squeeze(0).cpu().numpy()
    points_in_frustum = points[mask_np]
    points_outside = points[~mask_np]

    print(f"Total points: {points.shape[0]}")
    print(f"Points in frustum: {len(points_in_frustum)}")

    frustum_ply_path = os.path.join(TEMP_DIR, f"temp_{scene_id}_frustum.ply")
    outside_ply_path = os.path.join(TEMP_DIR, f"temp_{scene_id}_outside.ply")

    write_ply(frustum_ply_path, points_in_frustum)
    write_ply(outside_ply_path, points_outside)
    
    print(f"Saved frustum points to: {frustum_ply_path}")
    print(f"Saved outside points to: {outside_ply_path}")
    return frustum_ply_path, outside_ply_path

def run_blender_visualization(frustum_ply_path: str, outside_ply_path: str):
    """生成并执行Blender脚本以进行可视化。"""
    blender_script_content = f"""
import bpy
try:
    bpy.ops.wm.addon_enable(module="io_mesh_ply")
except Exception as e:
    print(f"Could not enable PLY addon: {{e}}")

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)

bpy.ops.import_mesh.ply(filepath=r'{outside_ply_path}')
bpy.ops.import_mesh.ply(filepath=r'{frustum_ply_path}')

print("Successfully imported point clouds into Blender.")
"""
    script_path = os.path.join(TEMP_DIR, "blender_import_script.py")
    with open(script_path, "w") as f:
        f.write(blender_script_content)

    print("\nExecuting Blender for visualization...")
    os.system(f'{BLENDER_EXECUTABLE_PATH} --python {script_path}')
   
   
def main():
    """主执行函数。"""
    setup_paths()
    args = parse_arguments()
    if args.ply_path:
        frustum_ply = args.ply_path
        outside_ply = npy2ply(get_scannet_npy_path(args.scene_id))
    else:
        points = load_point_cloud(args)
        K, pose, depth_map, image_hw = load_camera_data(args)
        
        frustum_ply, outside_ply = compute_and_save_frustum(
            points, K, pose, image_hw, depth_map, args.crop_box, args.scene_id
        )
    
    run_blender_visualization(frustum_ply, outside_ply)

if __name__ == "__main__":
    main()

