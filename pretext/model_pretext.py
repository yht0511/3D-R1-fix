"""
Pretext model training for alignment.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, List

from models.encoders.image_encoder import SigLIP2ImageEncoder
from models.point_transformer_v3.detector import detector_PointTransformerV3
from dataset.scannet_base_dataset import DatasetConfig



class ImagePointAlignModel(nn.Module):
    """Wraps the image and point encoders for pretext alignment."""
    def __init__(self,
                 image_out_dim: int = 256,
                 image_model_name: str = "none",
                 point_in_channels: int = 0,
                 point_out_dim: int = 256,
                 align_dim: int = 256,
                 temperature_init: float = 0.07,
                 train_last_n_layers: int = 0,
                 backbone_lr_scale: float = 0.25,
                 use_queue: bool = False,
                 queue_size: int = 0,
                 momentum: float = 0.995,
                 use_momentum_encoder: bool = False):
        super().__init__()
        # 'none' can be passed to use a simple convnet instead of downloading a large model
        self.image_encoder = SigLIP2ImageEncoder(
            model_name=image_model_name,
            output_dim=image_out_dim,
            train_last_n_layers=train_last_n_layers,
            backbone_lr_scale=backbone_lr_scale
        )
        self.img_encoder = self.image_encoder # for backward compatibility

        # 构造与 models/model_general.py 一致的 PointTransformerV3 detector
        class _PTArgs:
            # 仅需这些字段来计算 in_channel；为避免 Linear(0,·) 错误，启用 use_height
            use_color = False
            use_normal = False
            use_multiview = False
            use_height = True

        self._dataset_config = DatasetConfig()
        self.pt_encoder_pretrained_path = "./pretrained/scannet_point.pth"
        self.pt_encoder = detector_PointTransformerV3(_PTArgs, self._dataset_config)
        # 加载预训练权重
        # if self.pt_encoder_pretrained_path:
        #     checkpoint = torch.load(self.pt_encoder_pretrained_path, map_location='cpu')    
        #     self.pt_encoder.load_state_dict(checkpoint['model'], strict=False)
        #     print(f"Loaded PointTransformerV3 weights from {self.pt_encoder_pretrained_path}")
        self.img_proj = nn.Sequential(
            nn.Linear(image_out_dim, align_dim),
            nn.ReLU(),
            nn.Linear(align_dim, align_dim),
        )
        self.pt_proj = nn.Sequential(
            nn.Linear(point_out_dim * 2, align_dim),
            nn.ReLU(),
            nn.Linear(align_dim, align_dim),
        )
        self.log_tau = nn.Parameter(torch.log(torch.tensor(temperature_init)))

        # Queue / memory bank settings
        self.use_queue = use_queue and queue_size > 0
        self.queue_size = int(queue_size)
        self.momentum = momentum
        self.use_momentum_encoder = use_momentum_encoder and self.use_queue
        if self.use_momentum_encoder:
            raise NotImplementedError("Momentum encoder is not implemented for ImagePointAlignModel yet.")

        if self.use_queue:
            self.register_buffer("queue_img", torch.zeros(self.queue_size, align_dim))
            self.register_buffer("queue_pts", torch.zeros(self.queue_size, align_dim))
            self._queue_ptr: int = 0
            self._queue_full: bool = False

        # --- 姿态预测头 ---
        self.pose_head = nn.Sequential(
            nn.Linear(align_dim * 2, align_dim),
            nn.ReLU(),
            nn.Linear(align_dim, align_dim // 2),
            nn.ReLU(),
            nn.Linear(align_dim // 2, 7),  # 3位移 + 4四元数
        )

    def _queue_length(self) -> int:
        if not self.use_queue:
            return 0
        if self._queue_full:
            return self.queue_size
        return self._queue_ptr

    def _current_queue(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.use_queue:
            return None, None
        q_len = self._queue_length()
        if q_len <= 0:
            return None, None
        return self.queue_img[:q_len], self.queue_pts[:q_len]

    @torch.no_grad()
    def _enqueue(self, img_feat: torch.Tensor, pts_feat: torch.Tensor) -> None:
        if not self.use_queue:
            return
        if img_feat.ndim != 2 or pts_feat.ndim != 2:
            raise ValueError("Queued features must have shape (B, D)")

        img_feat = img_feat.detach()
        pts_feat = pts_feat.detach()
        batch_size = img_feat.shape[0]
        if batch_size == 0:
            return

        if batch_size > self.queue_size:
            img_feat = img_feat[-self.queue_size:]
            pts_feat = pts_feat[-self.queue_size:]
            batch_size = self.queue_size

        ptr = self._queue_ptr
        end = ptr + batch_size

        if end <= self.queue_size:
            self.queue_img[ptr:end] = img_feat
            self.queue_pts[ptr:end] = pts_feat
        else:
            first = self.queue_size - ptr
            self.queue_img[ptr:] = img_feat[:first]
            self.queue_pts[ptr:] = pts_feat[:first]
            remaining = batch_size - first
            if remaining > 0:
                self.queue_img[:remaining] = img_feat[first:first + remaining]
                self.queue_pts[:remaining] = pts_feat[first:first + remaining]

        new_ptr = (ptr + batch_size) % self.queue_size
        self._queue_ptr = new_ptr
        if not self._queue_full and ptr + batch_size >= self.queue_size:
            self._queue_full = True

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encodes an image and projects it to the alignment space.
        Note: The image encoder handles its own preprocessing and freezing logic.
        """
        feats = self.img_encoder(images)
        return self.img_proj(feats)

    def encode_points(self, pts: torch.Tensor) -> torch.Tensor:
        """Encodes a point set and projects it to the alignment space."""
        # 期望输入形状为 (B, N, 3)。若为 (N, 3)，升维为 batch=1
        if pts.dim() == 2:
            pts = pts.unsqueeze(0)
        # 直接使用编码器路径以获得点特征，避免进入解码器分支
        enc_xyz, enc_feats, _ = self.pt_encoder.run_encoder(pts)
        feats_mean = enc_feats.mean(dim=1)
        feats_max = enc_feats.max(dim=1)[0]
        feats = torch.cat([feats_mean, feats_max], dim=-1) 
        return self.pt_proj(feats)

    def forward(self, batch: Dict, no_feature_norm: bool = False) -> Dict:
        """
        Takes a batch with image, positive points, and optional negative points.
        Returns normalized embeddings and the temperature.
        """
        z_img_raw = self.encode_image(batch['image'])  # (B,D)
        z_pos_raw = self.encode_points(batch['pts_pos'])  # (B,D)

        negs: List[torch.Tensor] = []

        pts_hard = batch.get('pts_hard')
        if pts_hard is not None and pts_hard.numel() > 0:
            if pts_hard.dim() == 4 and pts_hard.shape[1] > 0:
                B, K, N, C = pts_hard.shape
                pts_hard = pts_hard.view(B * K, N, C)
            if pts_hard.dim() == 3 and pts_hard.shape[0] > 0:
                negs.append(self.encode_points(pts_hard))

        pts_out = batch.get('pts_out')
        if pts_out is not None and pts_out.numel() > 0:
            if pts_out.dim() == 4 and pts_out.shape[1] > 0:
                B_out, K_out, N_out, C_out = pts_out.shape
                pts_out = pts_out.view(B_out * K_out, N_out, C_out)
            elif pts_out.dim() == 2:
                pts_out = pts_out.unsqueeze(0)
            if pts_out.dim() == 3 and pts_out.shape[0] > 0:
                negs.append(self.encode_points(pts_out))

        if not no_feature_norm:
            def safe_norm(x, dim=-1, eps=1e-6):
                denom = x.norm(dim=dim, keepdim=True).clamp_min(eps)
                return x / denom
            z_img = safe_norm(z_img_raw)
            z_pos = safe_norm(z_pos_raw)
            z_negs = [safe_norm(n) for n in negs if n is not None and n.shape[0] > 0]
        else:
            z_img, z_pos = z_img_raw, z_pos_raw
            z_negs = [n for n in negs if n is not None and n.shape[0] > 0]

        queue_img_neg, queue_pts_neg = self._current_queue()
        if self.use_queue and self.training:
            self._enqueue(z_img.detach(), z_pos.detach())

        # --- 姿态预测 ---
        # 使用归一化之前的特征来保留更多信息
        fused_feats = torch.cat([z_img_raw, z_pos_raw], dim=1)
        pred_pose = self.pose_head(fused_feats)

        return {
            'z_img': z_img,
            'z_pos': z_pos,
            'z_img_raw': z_img_raw,
            'z_pos_raw': z_pos_raw,
            'z_negs': z_negs,
            'queue_img': queue_img_neg,
            'queue_pts': queue_pts_neg,
            'tau': torch.clamp(self.log_tau.exp(), 1e-3, 100.0),
            'pred_pose': pred_pose
        }

    @staticmethod
    def contrastive_loss(
        z_img,
        z_pos,
        negs,
        tau,
        sym: bool = False,
        sym_weight: float = 1.0,
        disable_margin: bool = False,
        queue_pts: Optional[torch.Tensor] = None,
        queue_img: Optional[torch.Tensor] = None,
    ):
        """
        Computes the contrastive loss.
        - Main part is InfoNCE between image and positive points (in-batch negatives).
        - Can also handle explicit hard negatives with a margin term.
        - Can add an optional symmetric (point->image) loss.
        """
        B = z_img.size(0)
        
        # In-batch contrastive loss (image -> point)
        logits_pos = (z_img @ z_pos.t()) / tau
        logits_pos = torch.clamp(logits_pos, -50, 50) # Clamp for numerical stability
        if queue_pts is not None and queue_pts.numel() > 0:
            logits_queue = torch.clamp((z_img @ queue_pts.t()) / tau, -50, 50)
            logits = torch.cat([logits_pos, logits_queue], dim=1)
        else:
            logits = logits_pos
        target = torch.arange(B, device=z_img.device)
        loss_main = F.cross_entropy(logits, target)

        # Optional: Add a margin term for explicit negatives
        extra_sources: List[torch.Tensor] = []
        if negs:
            extra_sources.extend(negs)
        if queue_pts is not None and queue_pts.numel() > 0:
            extra_sources.append(queue_pts)

        if extra_sources and not disable_margin:
            z_all_negs = torch.cat(extra_sources, dim=0)
            if z_all_negs.shape[0] > 0:
                extra_logits = (z_img @ z_all_negs.t()) / tau
                extra_logits = torch.clamp(extra_logits, -50, 50)

                # Simple margin: push the hardest negative further away from the positive
                margin_term = F.relu(extra_logits.max(dim=1)[0] - torch.diag(logits_pos) + 0.05).mean()
                loss_main = loss_main + 0.1 * margin_term

        # NaN fallback to prevent training crash
        if torch.isnan(loss_main):
            loss_main = torch.nan_to_num(loss_main, nan=10.0)

        if not sym:
            return loss_main

        # Optional symmetric loss (point -> image)
        logits_sym_pos = (z_pos @ z_img.t()) / tau
        logits_sym_pos = torch.clamp(logits_sym_pos, -50, 50)
        if queue_img is not None and queue_img.numel() > 0:
            logits_sym_queue = torch.clamp((z_pos @ queue_img.t()) / tau, -50, 50)
            logits_sym = torch.cat([logits_sym_pos, logits_sym_queue], dim=1)
        else:
            logits_sym = logits_sym_pos
        loss_sym = F.cross_entropy(logits_sym, target)
        return loss_main + sym_weight * loss_sym
