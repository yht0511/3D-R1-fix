import os
import sys
import argparse
import re
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.nn.utils import clip_grad_norm_

from configs.pretext_config import get_pretext_config, PretextConfig
from pretext.model_pretext import ImagePointAlignModel
from pretext.dataset_pretext import ImagePointAlignmentDataset, custom_collate_fn
import dataset.scannet_base_dataset as BS
from dataset.scannet_base_dataset import DatasetConfig
from pretext.vis_alignment import visualize_alignment_sample
from pretext.alignment_utils import matrix_to_quaternion_and_translation

def setup_paths(cfg):
    """配置并创建所有必要的目录路径。"""
    base_dir = os.path.abspath(os.path.dirname(__file__))
    BS.BASE = base_dir
    BS.DATASET_ROOT_DIR = os.path.join(base_dir, "data", "scannet", "scannet_data")
    BS.DATASET_METADATA_DIR = os.path.join(base_dir, "data", "scannet", "meta_data")
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)

def make_args_parser() -> argparse.Namespace:
    """
    创建并解析所有命令行参数。
    """
    parser = argparse.ArgumentParser("3D-R1 Pretext Alignment Training")
    # --- 路径和配置 ---
    parser.add_argument('--checkpoint_dir', type=str, default=None, help="保存检查点的目录 (覆盖配置文件)")
    parser.add_argument('--image_root', type=str, default='data/scannet/frames_square/frames_square', help='ScanNet frames_square 目录的路径')
    parser.add_argument('--resume', type=str, default='', help="从指定的检查点恢复训练")
    
    # --- 评估参数 ---
    parser.add_argument('--eval_only', action='store_true', help="仅运行评估模式")
    parser.add_argument('--eval_checkpoint', type=str, default='', help="用于评估的检查点路径")
    
    # --- 训练超参数 ---
    parser.add_argument('--epochs', type=int, default=None, help="训练的总轮数 (覆盖配置文件)")
    parser.add_argument('--batch_size', type=int, default=None, help="批量大小 (覆盖配置文件)")
    parser.add_argument('--lr', type=float, default=None, help="基础学习率 (覆盖配置文件)")
    parser.add_argument('--grad_accum', type=int, default=1, help="梯度累积步数")
    parser.add_argument('--pose_loss_weight', type=float, default=0.1, help="相机姿态预测损失的权重")
    
    # --- 模型和优化器 ---
    parser.add_argument('--image_backbone', type=str, default='none', help='图像主干网络: none|fallback|clip-vitb32|clip-vitb16|clip-vitl14|google/siglip-large-patch16-384')
    parser.add_argument('--train_last_n_layers', type=int, default=0, help='解冻图像主干网络的最后N个Transformer块 (0=完全冻结)')
    parser.add_argument('--backbone_lr_scale', type=float, default=0.25, help='解冻的主干网络层的学习率缩放因子')
    parser.add_argument('--disable_margin', action='store_true', help='在损失函数中禁用负样本间隔项')

    # --- 数据集和数据加载 ---
    parser.add_argument('--frame_sample', type=str, default='random', help='帧采样策略: random|middle|<int>')
    parser.add_argument('--image_size', type=int, nargs=2, default=[384,384], help='图像缩放尺寸 H W')
    parser.add_argument('--num_workers', type=int, default=None, help="数据加载的工作进程数 (覆盖配置文件)")
    parser.add_argument('--pairing_mode', type=str, default='local', choices=['local','global'], help='图像-点云配对模式')
    parser.add_argument('--local_crop_ratio', type=float, nargs=2, default=[0.5, 0.9], help='局部裁剪的尺寸比例范围 (min max)')
    parser.add_argument('--local_repeats', type=int, default=1, help='每个样本重复N次以进行不同的局部裁剪')
    parser.add_argument('--no_pin_memory', action='store_true', help='禁用DataLoader的pin_memory (用于调试或低内存环境)')
    parser.add_argument('--persistent_workers', action='store_true', help='为DataLoader启用persistent_workers')
    parser.add_argument('--min_local_points', type=int, default=None, help="局部裁剪中最小点数 (覆盖配置文件)")

    # --- 可视化和调试 ---
    parser.add_argument('--viz_out', type=str, default='outputs/pretext/vis', help='导出PLY预览的目录')
    parser.add_argument('--viz_every', type=int, default=0, help='每N步导出一次可视化结果 (0=禁用)')
    parser.add_argument('--viz_counts', type=int, nargs=3, default=[1024,1024,1024], help='可视化点数: 正样本 简单负样本 困难负样本')
    parser.add_argument('--amp', action='store_true', help='启用torch.cuda.amp混合精度训练')
    parser.add_argument('--debug_device', action='store_true', help='打印CUDA调试信息')
    parser.add_argument('--single_batch_debug', action='store_true', help='仅使用首个batch重复训练(定位loss/梯度问题)')
    parser.add_argument('--disable_queue', action='store_true', help='禁用模型中的queue功能(若配置里默认开启)')
    parser.add_argument('--debug_log_interval', type=int, default=10, help='调试信息打印间隔step')
    parser.add_argument('--no_pose_loss', action='store_true', help='临时关闭pose损失便于对比分析contrastive收敛')
    parser.add_argument('--contrastive_only', action='store_true', help='忽略其余损失(优先级高于pose关闭)')
    # ---- 高级调试/消融 ----
    parser.add_argument('--no_sym', action='store_true', help='关闭对称(点->图)方向loss')
    parser.add_argument('--fixed_tau', action='store_true', help='固定温度不更新log_tau')
    parser.add_argument('--fixed_tau_value', type=float, default=0.07, help='固定温度值，与--fixed_tau配合使用')
    parser.add_argument('--no_feature_norm', action='store_true', help='关闭特征L2归一化(诊断collapse)')
    parser.add_argument('--use_distill', action='store_true', help='使用图像raw特征蒸馏到点云raw特征')
    parser.add_argument('--distill_weight', type=float, default=0.5, help='蒸馏loss权重')
    parser.add_argument('--log_grad_norms', action='store_true', help='打印关键层梯度范数用于诊断')
    # ---- 数据导出调试 ----
    parser.add_argument('--debug_dump_step', type=int, default=-1, help='在指定global_step导出当前batch中的调试样本( -1 关闭 )')
    parser.add_argument('--debug_dump_max', type=int, default=2, help='导出前N个样本的图像与点云')
    parser.add_argument('--debug_dump_dir', type=str, default='outputs/pretext/debug', help='调试样本输出目录')
    
    return parser.parse_args()

def build_dataset_and_loader(args, cfg):
    """
    构建并返回对齐任务的数据集和数据加载器。
    """
    dataset_config = DatasetConfig()
    base_ds = BS.ScanNetBaseDataset(
        args=None,
        dataset_config=dataset_config,
        split_set='train',
        augment=True,
        use_random_cuboid=False
    )
    
    align_ds = ImagePointAlignmentDataset(
        base_dataset=base_ds,
        image_root=args.image_root,
        camera_meta_root=args.image_root,
        local_sample_points=cfg.local_sample_points,
        min_local_points=cfg.min_local_points,
        num_hard_negatives=cfg.num_hard_negatives,
        pairing_mode=args.pairing_mode,
        local_crop_ratio=tuple(args.local_crop_ratio),
        local_repeats=args.local_repeats,
        frustum_depth_min=cfg.frustum_depth_min,
        frustum_depth_max=cfg.frustum_depth_max,
        frame_sample=args.frame_sample,
        image_size=tuple(args.image_size)
    )

    loader = DataLoader(
        align_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=True,
        pin_memory=not args.no_pin_memory,
        persistent_workers=args.persistent_workers and cfg.num_workers > 0,
        collate_fn=custom_collate_fn  # 使用自定义 collate 函数
    )
    return loader

def build_eval_loader(args, cfg):
    """
    为评估构建并返回数据加载器。
    """
    dataset_config = DatasetConfig()
    # 使用 'val' 分割进行评估
    base_ds = BS.ScanNetBaseDataset(
        args=None,
        dataset_config=dataset_config,
        split_set='val',
        augment=False,  # 评估时禁用增强
        use_random_cuboid=False
    )
    
    align_ds = ImagePointAlignmentDataset(
        base_dataset=base_ds,
        image_root=args.image_root,
        camera_meta_root=args.image_root,
        local_sample_points=cfg.local_sample_points,
        min_local_points=cfg.min_local_points,
        num_hard_negatives=cfg.num_hard_negatives,
        pairing_mode=args.pairing_mode,
        local_crop_ratio=tuple(args.local_crop_ratio),
        local_repeats=1,  # 评估时无需重复
        frustum_depth_min=cfg.frustum_depth_min,
        frustum_depth_max=cfg.frustum_depth_max,
        frame_sample=args.frame_sample,
        image_size=tuple(args.image_size)
    )

    loader = DataLoader(
        align_ds,
        batch_size=cfg.batch_size,
        shuffle=False,  # 评估时无需打乱
        num_workers=cfg.num_workers,
        drop_last=False, # 评估时处理所有样本
        pin_memory=not args.no_pin_memory,
        persistent_workers=args.persistent_workers and cfg.num_workers > 0,
        collate_fn=custom_collate_fn  # 使用自定义 collate 函数
    )
    return loader

def build_model_and_optimizer(args, cfg, device):
    """
    构建模型和优化器。
    """
    model = ImagePointAlignModel(
        image_out_dim=cfg.image_encoder_dim,
        image_model_name=args.image_backbone,
        point_in_channels=0,
        point_out_dim=cfg.point_encoder_dim,
        align_dim=cfg.align_dim,
        temperature_init=cfg.temperature_init,
        train_last_n_layers=args.train_last_n_layers,
        backbone_lr_scale=args.backbone_lr_scale,
        use_queue=(False if args.disable_queue else cfg.use_queue),
        queue_size=cfg.queue_size,
        momentum=cfg.momentum,
        use_momentum_encoder=cfg.use_momentum_encoder
    ).to(device)

    def wd_filter(n):
        n_low = n.lower()
        return not (n_low.endswith('bias') or 'norm' in n_low or 'bn' in n_low or 'layernorm' in n_low)

    param_groups = []
    if hasattr(model.image_encoder, 'get_param_groups') and args.train_last_n_layers > 0:
        base_groups = model.image_encoder.get_param_groups(cfg.base_lr)
        collected_ids = set(id(p) for g in base_groups for p in g['params'])
        other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in collected_ids]
        if other_params:
            base_groups.append({'params': other_params, 'lr': cfg.base_lr, 'name': 'other'})
        
        name_map = {id(p): n for n, p in model.named_parameters()}
        seen_param_ids = set()
        for g in base_groups:
            with_wd, without_wd = [], []
            for p in g['params']:
                if id(p) not in seen_param_ids:
                    seen_param_ids.add(id(p))
                    name = name_map.get(id(p), '')
                    (with_wd if wd_filter(name) else without_wd).append(p)
            
            if with_wd:
                param_groups.append({'params': with_wd, 'lr': g['lr'], 'weight_decay': cfg.weight_decay, 'name': g.get('name','grp')+'_wd'})
            if without_wd:
                param_groups.append({'params': without_wd, 'lr': g['lr'], 'weight_decay': 0.0, 'name': g.get('name','grp')+'_nowd'})
    else:
        with_wd = [p for n, p in model.named_parameters() if p.requires_grad and wd_filter(n)]
        without_wd = [p for n, p in model.named_parameters() if p.requires_grad and not wd_filter(n)]
        if with_wd:
            param_groups.append({'params': with_wd, 'lr': cfg.base_lr, 'weight_decay': cfg.weight_decay, 'name': 'all_wd'})
        if without_wd:
            param_groups.append({'params': without_wd, 'lr': cfg.base_lr, 'weight_decay': 0.0, 'name': 'all_nowd'})

    optimizer = torch.optim.AdamW(param_groups, lr=cfg.base_lr)
    print("[ParamGroups]", [(g.get('name'), len(g['params']), g['lr'], g.get('weight_decay', -1)) for g in param_groups])
    
    return model, optimizer

def do_train(args, cfg, model, optimizer, loader, device):
    """
    执行训练循环。
    """
    # 处理固定tau
    if args.fixed_tau:
        with torch.no_grad():
            model.log_tau.data.fill_(torch.log(torch.tensor(args.fixed_tau_value)))
        model.log_tau.requires_grad_(False)
        print(f"[Info] Using fixed tau={args.fixed_tau_value}")
    # 冻结图像投影头
    for p in model.img_proj.parameters():
        p.requires_grad = False
    scaler = GradScaler(enabled=args.amp)
    global_step = 0
    
    cached_first_batch = None
    dumped_flag = False
    for epoch in range(cfg.max_epochs):
        model.train()
        for batch_idx, batch in enumerate(loader):
            if args.single_batch_debug:
                if cached_first_batch is None:
                    cached_first_batch = batch
                batch = cached_first_batch
            image = batch['image'].to(device, non_blocking=True).float()
            pts_pos = batch['pts_pos'].to(device, non_blocking=True).float()
            pose_gt_matrix = batch['T_world_cam'].to(device, non_blocking=True).float()

            pts_hard = batch.get('pts_hard')
            if pts_hard is not None:
                pts_hard = pts_hard.to(device, non_blocking=True).float()
                if pts_hard.numel() == 0 or (pts_hard.dim() >= 2 and pts_hard.shape[1] == 0):
                    pts_hard = None

            batch_tensors = {'image': image, 'pts_pos': pts_pos}
            if pts_hard is not None:
                batch_tensors['pts_hard'] = pts_hard

            with autocast(enabled=args.amp):
                out = model(batch_tensors, no_feature_norm=args.no_feature_norm)
                contrastive_loss = model.contrastive_loss(
                    out['z_img'], out['z_pos'], out['z_negs'], out['tau'],
                    sym=(False if args.no_sym else cfg.sym_loss),
                    sym_weight=cfg.sym_loss_weight,
                    disable_margin=args.disable_margin,
                    queue_pts=out.get('queue_pts'),
                    queue_img=out.get('queue_img')
                )
                pose_loss = torch.tensor(0.0, device=device)
                if not args.no_pose_loss and not args.contrastive_only:
                    pose_gt = matrix_to_quaternion_and_translation(pose_gt_matrix)
                    pose_loss = F.l1_loss(out['pred_pose'], pose_gt)
                distill_loss = torch.tensor(0.0, device=device)
                if args.use_distill:
                    if 'z_img_raw' in out and 'z_pos_raw' in out:
                        distill_loss = F.mse_loss(out['z_pos_raw'], out['z_img_raw'].detach())
                if args.contrastive_only:
                    loss = contrastive_loss + (args.distill_weight * distill_loss if args.use_distill else 0.0)
                else:
                    loss = contrastive_loss + args.pose_loss_weight * pose_loss + (args.distill_weight * distill_loss if args.use_distill else 0.0)

            if global_step % args.debug_log_interval == 0:
                with torch.no_grad():
                    # 计算正样本对角logit与最大负样本
                    logits_pos = (out['z_img'] @ out['z_pos'].t()) / out['tau']
                    logits_neg = (out['z_img'] @ out['z_negs'][0].t()) / out['tau'] if out['z_negs'] is not None else None
                    pos_diag = torch.diag(logits_pos)
                    max_offdiag = (logits_pos - torch.eye(logits_pos.size(0), device=logits_pos.device) * 1e9).max()
                    msg_extra = ''
                    if args.use_distill:
                        msg_extra += f" d_loss={distill_loss.item():.4f}"
                    t = max_offdiag.item() if max_offdiag.item()>-999 else 0.0
                    print(f"[Dbg] step={global_step} c_loss={contrastive_loss.item():.4f} p_loss={pose_loss.item():.4f}{msg_extra} tau={out['tau'].item():.4f} pos_logit_mean={pos_diag.mean().item():.4f} max_offdiag_logit={t:.4f} z_neg:{logits_neg.mean():.4f} {True if logits_neg.max()<logits_pos.mean() else False}")
            
            if torch.isnan(loss):
                print(f"[Warning] NaN loss detected at step {global_step}. Skipping batch.")
                optimizer.zero_grad(set_to_none=True)
                continue

            loss_for_backward = loss / args.grad_accum
            scaler.scale(loss_for_backward).backward()

            if (batch_idx + 1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                if args.log_grad_norms:
                    with torch.no_grad():
                        g_img, g_pt = None, None
                        for n,p in model.named_parameters():
                            if p.grad is None: continue
                            if n.startswith('img_proj') and g_img is None:
                                g_img = p.grad.detach().norm().item()
                            if n.startswith('pt_proj') and g_pt is None:
                                g_pt = p.grad.detach().norm().item()
                        print(f"[Grad] step={global_step} grad_norm(img_proj)={g_img} grad_norm(pt_proj)={g_pt}")
                clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            if global_step % cfg.log_interval == 0:
                print(f"[Epoch {epoch}] [Step {global_step}] Loss: {loss.item():.4f}, Temp: {out['tau'].item():.4f}")

            if args.viz_every > 0 and global_step % args.viz_every == 0:
                visualize_sample(args, batch, batch_tensors, global_step)

            if global_step > 0 and global_step % cfg.save_interval == 0:
                save_checkpoint(model, global_step, epoch, cfg)
            
            global_step += 1
            
    save_checkpoint(model, "final", epoch, cfg)

def visualize_sample(args, batch_cpu, batch_gpu, step):
    """
    对单个样本进行可视化，包括所有负样本对应的图像。
    """
    try:
        idx = 0
        scan_name = batch_cpu['scan_name'][idx]
        
        # 获取困难负样本 - 保持 (K, N, 3) 形状
        hard_tensor = batch_gpu.get('pts_hard')
        if hard_tensor is not None and hard_tensor[idx].numel() > 0:
            hard_np = hard_tensor[idx].detach().cpu().numpy()  # (K, N, 3)
        else:
            hard_np = np.zeros((0, 1024, 3), dtype=np.float32)  # 空的负样本

        # hard_metadata 是 list[list[dict]]
        # batch_cpu['hard_metadata'][idx] 是第idx个样本的metadata list，长度为K
        hard_metadata_list = batch_cpu.get('hard_metadata', [[]])[idx]
            
        stats = visualize_alignment_sample(
            scan_name=scan_name,
            pos_pts=batch_gpu['pts_pos'][idx].detach().cpu().numpy(),
            hard_pts=hard_np,  # (K, N, 3)
            out_dir=args.viz_out,
            step=step,
            pos_count=args.viz_counts[0],
            hard_count=args.viz_counts[2],
            image_array=batch_gpu['image'][idx].detach().cpu().numpy(),
            image_path=batch_cpu['image_path'][idx],
            frame_id=batch_cpu['frame_id'][idx],
            K=batch_cpu['K'][idx],
            T_world_cam=batch_cpu['T_world_cam'][idx],
            crop_box=batch_cpu['crop_box'][idx],
            orig_dims=batch_cpu['orig_dims'][idx],
            hard_metadata_list=hard_metadata_list  # 传递整个列表
        )
        extra = f" img={stats['image_out']}" if stats.get('image_out') else ""
        print(f"[Viz] {scan_name} -> pos={stats['pos']}点 hard_count={stats['hard_count']} hard_images={stats['hard_images']} out={stats['out_base']}_*.ply{extra}")
        
    except Exception as e:
        print(f"[Viz][Warning] Failed to export visualization: {e}")
        import traceback
        traceback.print_exc()

def save_checkpoint(model, step, epoch, cfg):
    """
    保存模型检查点。
    """
    ckpt_path = os.path.join(cfg.checkpoint_dir, f"pretext_step{step}.pth")
    ckpt = {
        'model': model.state_dict(),
        'step': step,
        'epoch': epoch,
        'cfg': vars(cfg)
    }
    torch.save(ckpt, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


def do_eval(args, cfg, model, loader, device):
    """
    执行评估并报告指标。
    """
    model.eval()
    
    all_img_features = []
    all_pts_features = []

    print("开始在验证集上提取特征...")
    with torch.no_grad():
        for batch in loader:
            image = batch['image'].to(device, non_blocking=True).float()
            pts_pos = batch['pts_pos'].to(device, non_blocking=True).float()
            
            batch_tensors = {'image': image, 'pts_pos': pts_pos}
            
            with autocast(enabled=args.amp):
                out = model(batch_tensors, no_feature_norm=args.no_feature_norm)
            
            all_img_features.append(out['z_img'].cpu())
            all_pts_features.append(out['z_pos'].cpu())

    all_img_features = torch.cat(all_img_features, dim=0)
    all_pts_features = torch.cat(all_pts_features, dim=0)
    
    total_samples = all_img_features.size(0)
    print(f"特征提取完成，共 {total_samples} 个样本。")
    
    # 计算 Top-1 准确率
    # 我们计算图像到点云的检索准确率
    print("计算图像 -> 点云的 Top-1 准确率...")
    sim_matrix = all_img_features @ all_pts_features.t()
    top1_indices = sim_matrix.argmax(dim=1)
    
    correct_predictions = (top1_indices == torch.arange(total_samples)).sum().item()
    
    accuracy = correct_predictions / total_samples
    
    print("-" * 30)
    print("评估结果")
    print(f"总样本数: {total_samples}")
    print(f"Top-1 正确预测数: {correct_predictions}")
    print(f"Top-1 准确率 (图像 -> 点云): {accuracy:.4f}")
    print("-" * 30)

def main():
    """
    主入口函数。
    """
    args = make_args_parser()
    cfg_raw = get_pretext_config()
    cfg: PretextConfig = cfg_raw if isinstance(cfg_raw, PretextConfig) else PretextConfig(**cfg_raw)
    
    # 使用命令行参数覆盖默认配置
    if args.epochs:
        cfg.max_epochs = args.epochs
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.lr:
        cfg.base_lr = args.lr
    if args.checkpoint_dir:
        cfg.checkpoint_dir = args.checkpoint_dir
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    if args.min_local_points is not None:
        cfg.min_local_points = args.min_local_points
    setup_paths(cfg)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.debug_device:
        print(f"[DEBUG] Using device: {device}")

    model, optimizer = build_model_and_optimizer(args, cfg, device)

    if args.eval_only:
        if not args.eval_checkpoint:
            raise ValueError("--eval_checkpoint 必须在 --eval_only 模式下指定")
        print(f"正在加载评估模型: {args.eval_checkpoint}")
        checkpoint = torch.load(args.eval_checkpoint, map_location=device)
        
        # 使用 strict=False 允许部分权重加载
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint['model'], strict=False)
        
        # 过滤掉预期的缺失键和多余键
        expected_missing = {'queue_img', 'queue_pts'}
        unexpected_missing = [k for k in missing_keys if k not in expected_missing]
        
        # 过滤掉文本模型相关的多余键（SigLIP 包含文本编码器，但我们只用视觉部分）
        text_model_keys = [k for k in unexpected_keys if 'text_model' in k or 'logit_scale' in k or 'logit_bias' in k]
        truly_unexpected = [k for k in unexpected_keys if k not in text_model_keys]
        
        if unexpected_missing:
            print(f"[警告] 发现意外的缺失键: {unexpected_missing}")
        if truly_unexpected:
            print(f"[警告] 发现意外的多余键: {truly_unexpected[:5]}...")  # 只显示前5个
        
        print(f"[信息] 模型加载成功 (跳过了 {len(expected_missing)} 个预期缺失的键，{len(text_model_keys)} 个文本模型相关的键)")
        
        eval_loader = build_eval_loader(args, cfg)
        do_eval(args, cfg, model, eval_loader, device)
    else:
        loader = build_dataset_and_loader(args, cfg)
        do_train(args, cfg, model, optimizer, loader, device)

if __name__ == '__main__':
    main()
