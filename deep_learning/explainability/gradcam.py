"""
Model 4: Grad-CAM Explainability Generator.

Generates class-activation heatmaps highlighting image regions that contributed
most to a model prediction. Clearly labeled as an interpretability visualization,
NOT a medically validated diagnostic boundary.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(
        self,
        input_tensor: torch.Tensor,
        task_name: str = "appearance",
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """Compute normalized [H, W] Grad-CAM heatmap in range [0, 1]."""
        self.model.zero_grad(set_to_none=True)
        logits_dict, _ = self.model(input_tensor)
        if task_name not in logits_dict:
            task_name = next(iter(logits_dict.keys()))
        logits = logits_dict[task_name]
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        score = logits[0, class_idx]
        score.backward()

        if self.activations is None or self.gradients is None:
            return np.zeros((input_tensor.shape[-2], input_tensor.shape[-1]), dtype=np.float32)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max - c_min > 1e-6:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np.astype(np.float32)


def render_gradcam_overlay(rgb_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    """Blend a [0,1] Grad-CAM heatmap over an RGB uint8 image."""
    h, w = rgb_image.shape[:2]
    hm_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    hm_u8 = np.clip(hm_resized * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_TURBO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = rgb_image.astype(np.float32) * (1.0 - alpha) + colored_rgb.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)
