"""
Pretext task training configuration for 3D-R1
"""

from dataclasses import dataclass, asdict


@dataclass
class PretextConfig:
	# -------- Data / sampling --------
	num_points_global: int = 20000          # points loaded per scene
	local_sample_points: int = 2048         # number of points to sample for a local patch (M)
	min_local_points: int = 256             # min points in a patch before we expand the frustum
	frustum_depth_min: float = 0.1         # frustum near clip plane (in meters)
	frustum_depth_max: float = 10.0        # frustum far clip plane (in meters)
	frustum_expand_ratio: float = 1.05      # how much to expand frustum if not enough points found
	hard_negative_method: str = "cluster"   # 'cluster' | 'random_box'
	hard_negative_iou_thresh: float = 0.05  # overlap threshold with positive bbox
	hard_negative_max_retry: int = 5
	num_hard_negatives: int = 3             # number of hard negatives per sample (K_hard)
	num_out_negatives: int = 8              # TODO: extra negatives from a queue/other batches (K_out)

	# -------- Queue / momentum encoder (optional) --------
	use_queue: bool = True                  # use a memory queue for more negatives
	queue_size: int = 4096                  # size of the memory queue
	momentum: float = 0.995                 # momentum for the momentum encoder (MoCo style)
	use_momentum_encoder: bool = False      # use a momentum encoder for the point branch

	# -------- Model dims --------
	image_encoder_dim: int = 256            # image encoder output feature dim (before projection)
	point_encoder_dim: int = 256            # point encoder output feature dim
	align_dim: int = 256                    # the shared dimension for image and point features

	# -------- Loss / optimization --------
	temperature_init: float = 0.1          # initial temperature for contrastive loss, can be learnable
	sym_loss: bool = True                   # use symmetric loss (image->point and point->image)
	sym_loss_weight: float = 1.0            # weight for the symmetric loss term
	pose_loss_weight: float = 0.1           # weight for the pose prediction auxiliary loss
	base_lr: float = 1e-4                  # base learning rate
	weight_decay: float = 0.05
	max_epochs: int = 1000
	warmup_epochs: int = 2                  # TODO: learning rate warmup epochs
	batch_size: int = 32
	grad_clip: float = 1.0                  # gradient clipping value

	# -------- Logging / ckpt --------
	log_interval: int = 50                  # log training info every N steps
	eval_interval: int = 10000               # placeholder for future evaluation
	save_interval: int = 5000               # save checkpoint every N steps
	checkpoint_dir: str = "pretrained/pretext"

	# -------- Misc --------
	seed: int = 0
	num_workers: int = 16                    # dataloader workers
	distributed: bool = False               # placeholder for distributed training
	ngpus: int = 1


def get_pretext_config(as_dict: bool = False):
	cfg = PretextConfig()
	return asdict(cfg) if as_dict else cfg


__all__ = ["PretextConfig", "get_pretext_config"]
