import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple
import clip
from PIL import Image
import torchvision.transforms as transforms
from .point_renderer import create_point_cloud_renderer

class DynamicViewSelection(nn.Module):
    """Dynamic View Selection for 3D-R1"""
    
    def __init__(self, device="cuda", num_views=4, use_pytorch3d=True):
        super().__init__()
        self.device = device
        self.num_views = num_views
        
        # Load CLIP
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=device)
        
        # Initialize point cloud renderer
        self.renderer = create_point_cloud_renderer(
            use_pytorch3d=use_pytorch3d,
            image_size=224,
            device=device,
            render_method="pulsar" if use_pytorch3d else "fallback"
        )
        
        # Learnable weights
        self.wt = nn.Parameter(torch.tensor(0.3))  # text relevance
        self.wc = nn.Parameter(torch.tensor(0.35))  # coverage
        self.wclip = nn.Parameter(torch.tensor(0.35))  # CLIP alignment
        
        # Coverage network
        self.coverage_net = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
    def compute_scores(self, view_features, text_features, point_cloud_features=None):
        """Compute three scoring functions
        
        Args:
            view_features: (num_candidates, 512) - CLIP features of rendered views
            text_features: (1, 512) - CLIP text features
            point_cloud_features: (N, 512) - Point cloud features (optional)
        """
        # SText→3D: Text-to-3D relevance score
        # Measures how well the view aligns with the textual description
        text_relevance = F.cosine_similarity(view_features.float(), text_features.float(), dim=-1)
        
        # SImage→3D: Coverage score
        # Measures how well the view covers the 3D scene content
        coverage = torch.sigmoid(self.coverage_net(view_features.float()).squeeze(-1))
        
        # SCLIP: CLIP alignment score
        # Measures semantic alignment between view and text using CLIP
        # This is different from text_relevance as it uses CLIP's semantic understanding
        if point_cloud_features is not None:
            # If we have point cloud features, compute alignment with 3D content
            point_cloud_features = point_cloud_features.float()
            clip_alignment = F.cosine_similarity(view_features.float(), point_cloud_features.mean(0, keepdim=True), dim=-1)
        else:
            # Otherwise, use a different CLIP-based alignment
            clip_alignment = F.cosine_similarity(view_features.float(), text_features.float(), dim=-1) * 0.8  # Different weight
        
            # Otherwise, use a different CLIP-based alignment
            clip_alignment = F.cosine_similarity(view_features, text_features, dim=-1) * 0.8  # Different weight
        
        return text_relevance, coverage, clip_alignment
    
    def compute_utility(self, text_relevance, coverage, clip_alignment):
        """Compute utility score U(v)"""
        wc_norm = self.wc / (self.wc + self.wclip)
        wclip_norm = self.wclip / (self.wc + self.wclip)
        
        utility = (self.wt * text_relevance + 
                  wc_norm * coverage + 
                  wclip_norm * clip_alignment)
        return utility
    
    def render_candidate_views(self, point_cloud, num_candidates=8):
        """Render candidate views from point cloud using proper 3D rendering
        
        Args:
            point_cloud: (N, 3) - Point cloud coordinates
            num_candidates: Number of candidate views to generate
        """
        # Sample camera positions around the point cloud
        center = point_cloud[:, :3].mean(0)
        radius = torch.norm(point_cloud[:, :3] - center, dim=1).max()
        
        # Generate camera parameters for different viewpoints
        camera_params_list = []
        
        # Generate camera positions in a sphere around the scene
        angles = torch.linspace(0, 2*np.pi, num_candidates)
        heights = torch.linspace(-0.5, 0.5, num_candidates)
        
        for i in range(num_candidates):
            angle = angles[i]
            height = heights[i]
            x = center[0] + radius * 1.5 * torch.cos(angle)
            y = center[1] + radius * 1.5 * torch.sin(angle)
            z = center[2] + radius * 1.5 * height
            
            camera_pos = torch.tensor([x, y, z])
            look_at = center[:3].to(device=self.device)
            camera_pos = camera_pos.to(device=self.device)
            
            # Calculate camera orientation
            forward = F.normalize(look_at - camera_pos, dim=-1)
            right = F.normalize(torch.cross(forward, torch.tensor([0, 0, 1.0], device=self.device)), dim=-1)
            up = F.normalize(torch.cross(right, forward), dim=-1)
            
            # Create rotation matrix
            rotation_matrix = torch.stack([right, up, forward], dim=-1)
            
            camera_params = {
                'position': camera_pos,
                'rotation': rotation_matrix,
                'look_at': look_at
            }
            camera_params_list.append(camera_params)
        
        # Render all views using the proper renderer
        rendered_images = self.renderer.render_multiple_views(
            point_cloud[:, :3], camera_params_list
        )
        
        return rendered_images
    
    
    def encode_views_with_clip(self, rendered_images):
        """Encode rendered images with CLIP"""
        # Preprocess images for CLIP
        processed_images = []
        for img in rendered_images:
            # Renderer outputs (C, H, W), PIL expects (H, W, C). Permute dimensions.
            img_for_pil = img.permute(1, 2, 0).cpu().numpy()

            # Normalize to [0, 1] and scale to [0, 255] for uint8 conversion
            # Add a small epsilon to avoid division by zero for single-color images
            denominator = img_for_pil.max() - img_for_pil.min()
            if denominator > 1e-6:
                img_normalized = (img_for_pil - img_for_pil.min()) / denominator
            else:
                img_normalized = np.zeros_like(img_for_pil)

            img_np = (img_normalized * 255).astype(np.uint8)
            
            # Convert to PIL Image
            pil_img = Image.fromarray(img_np)
            
            # Apply CLIP preprocessing
            processed_img = self.clip_preprocess(pil_img)
            processed_images.append(processed_img)
        
        if not processed_images:
            # CLIP features are 512-dimensional for ViT-B/32
            return torch.empty(0, 512, device=self.device)

        processed_images = torch.stack(processed_images).to(self.device)
        
        # Encode with CLIP
        with torch.no_grad():
            view_features = self.clip_model.encode_image(processed_images)
        
        return view_features
    
    def _encode_text_with_clip(self, text: str):
        """Encodes text with CLIP, handling long texts by chunking."""
        try:
            # Try to encode the whole text directly
            tokens = clip.tokenize([text]).to(self.device)
            with torch.no_grad():
                return self.clip_model.encode_text(tokens)
        except RuntimeError:
            # If it fails, the text is too long. Proceed with chunking.
            print("[INFO] Text is too long for CLIP, chunking...")
            
            # Simple chunking strategy: split by words
            words = text.split()
            # Group words into chunks of 60. This is a heuristic.
            chunk_size = 30
            chunks = [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
            
            # Tokenize and encode each chunk
            try:
                tokens = clip.tokenize(chunks).to(self.device)
                with torch.no_grad():
                    chunk_features = self.clip_model.encode_text(tokens)
                
                # Average the features to get a single representation
                aggregated_features = chunk_features.mean(dim=0, keepdim=True)
                return aggregated_features
            except RuntimeError as e:
                # If even a chunk is too long, fall back to truncating the original text
                print(f"[WARNING] A text chunk was still too long. Falling back to truncation. Error: {e}")
                tokens = clip.tokenize([text], truncate=True).to(self.device)
                with torch.no_grad():
                    return self.clip_model.encode_text(tokens)

    def forward(self, point_cloud, text):
        """Forward pass with real rendering and encoding"""
        # Render candidate views from point cloud
        rendered_images = self.render_candidate_views(point_cloud)
        
        # Encode views with CLIP
        view_features = self.encode_views_with_clip(rendered_images)
        
        # Encode text with CLIP, handling long text
        text_features = self._encode_text_with_clip(text)
        
        # Compute scores
        text_relevance, coverage, clip_alignment = self.compute_scores(
            view_features, text_features
        )
        
        # Compute utility
        utility = self.compute_utility(text_relevance, coverage, clip_alignment)
        
        # Select top views
        _, indices = torch.topk(utility, self.num_views)
        selected_features = view_features[indices]
        
        return selected_features, indices
    
    def get_reg_loss(self):
        """L2 regularization for wt"""
        target = torch.tensor(0.3, device=self.device)
        return F.mse_loss(self.wt, target)
