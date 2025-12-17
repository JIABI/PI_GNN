import torch
import torch.nn as nn
from transformers import DetrImageProcessor, DetrForObjectDetection
from PIL import Image
import requests
from typing import List, Dict, Union


class VisionFrontend(nn.Module):
    """
    A wrapper class for the DETR (DEtection TRansformer) model to serve as the
    Vision Frontend for a Physics-Informed World Model.
    This module performs two critical tasks:
    1. Object Detection: Extracts explicit states (bounding boxes/positions).
    2. Feature Extraction: Extracts implicit latent embeddings from the Transformer Decoder.
       These embeddings (z_vis) serve as 'prompts' for downstream Physics Kernel Gating (LibraKAN).
    """

    def __init__(self, model_name: str = "facebook/detr-resnet-50", device: str = 'cuda'):
        """
        Args:
            model_name (str): HuggingFace model identifier (e.g., 'facebook/detr-resnet-50'
                              or 'SenseTime/deformable-detr').
            device (str): Computation device ('cuda' or 'cpu').
        """
        super().__init__()
        self.device = device
        print(f"[Info] Loading Vision Backbone: {model_name}...")
        # 1. Load the Image Processor (handles resizing and normalization)
        self.processor = DetrImageProcessor.from_pretrained(model_name)
        # 2. Load the Object Detection Model
        # We need the model to return hidden states to extract the latent embeddings.
        self.model = DetrForObjectDetection.from_pretrained(model_name)
        self.model.to(self.device)
        # Set to evaluation mode (freezes BatchNorm layers, dropout, etc.)
        self.model.eval()

    def forward(self, images: List[Image.Image], confidence_threshold: float = 0.9) -> List[Dict[str, torch.Tensor]]:
        """
        Forward pass to extract object nodes from a batch of images.

        Args:
            images (List[PIL.Image]): A list of input images (batch).
            confidence_threshold (float): Threshold to filter out background/low-confidence queries.

        Returns:
            List[Dict]: A list of dictionaries (one per image), where each dict contains:
                - 'x_pos' (Tensor): [N, 4] Normalized bounding boxes (cx, cy, w, h). Explicit State.
                - 'z_vis' (Tensor): [N, D] Transformer decoder embeddings. Implicit Physical Feature.
                - 'labels' (Tensor): [N] Predicted class indices.
                - 'num_nodes' (int): Number of detected objects N.
        """
        # 1. Preprocess images
        # return_tensors="pt" converts images to PyTorch tensors
        inputs = self.processor(images=images, return_tensors="pt")
        # Move inputs to the correct device (GPU/CPU)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # 2. Model Inference
        with torch.no_grad():
            # Critical Step: output_hidden_states=True
            # We need the internal representations, not just the final class/box predictions.
            outputs = self.model(**inputs, output_hidden_states=True)

        # 3. Extract Key Tensors
        # logits: [batch_size, num_queries, num_classes+1] -> Classification scores
        logits = outputs.logits
        # pred_boxes: [batch_size, num_queries, 4] -> Coordinates (0-1 relative)
        pred_boxes = outputs.pred_boxes
        # Extract the output of the last decoder layer.
        # Shape: [batch_size, num_queries, hidden_dim] (usually 256 for ResNet-50)
        # This tensor contains the high-level semantic understanding of each object.
        raw_embeddings = outputs.decoder_hidden_states[-1]

        # 4. Post-processing & Filtering
        batch_size = logits.shape[0]
        graph_data_list = []

        for i in range(batch_size):
            # Apply Softmax to get probabilities
            probs = logits[i].softmax(-1)
            # Exclude the last class (DETR's 'no_object' background class)
            scores, labels = probs[..., :-1].max(-1)
            # Create a boolean mask for objects exceeding the confidence threshold
            keep = scores > confidence_threshold
            # Safety check: If no object is detected, keep the one with the highest score
            # to prevent downstream GNN errors (empty graphs).
            if keep.sum() == 0:
                keep = scores.argmax().unsqueeze(0)

            # --- Extract Node Features ---
            # A. Explicit State: Position/Geometry
            # Used for computing relative distances (r_ij) in the GNN
            valid_boxes = pred_boxes[i][keep]
            # B. Implicit Feature: Latent Embeddings
            # Used as the 'Prompt' for the LibraKAN / Kernel Gating Network
            # Encodes properties like material, texture, shape, etc.
            valid_embeddings = raw_embeddings[i][keep]
            valid_labels = labels[keep]

            # Construct the graph data dictionary for this frame
            graph_data_list.append({
                'x_pos': valid_boxes,  # Node Attributes: Position
                'z_vis': valid_embeddings,  # Node Attributes: Physics Embedding
                'labels': valid_labels,  # Node Attributes: Semantic Type
                'num_nodes': valid_boxes.shape[0]
            })

        return graph_data_list


# ==========================================
# Example Usage (For Testing)
# ==========================================
if __name__ == "__main__":
    # 1. Download a demo image
    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    print("Downloading demo image...")
    image = Image.open(requests.get(url, stream=True).raw)
    # 2. Initialize the Frontend
    # Use 'cuda' if available for A100, otherwise 'cpu'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    vision_frontend = VisionFrontend(model_name="facebook/detr-resnet-50", device=device)

    # 3. Process a batch (Simulating a video sequence of 2 frames)
    batch_images = [image, image]
    print("Extracting nodes from image batch...")
    # Using a lower threshold for demo purposes to ensure detection
    graph_data = vision_frontend(batch_images, confidence_threshold=0.7)

    # 4. Inspect the output
    # This data structure is ready to be fed into the Physics Kernel GNN
    first_frame_data = graph_data[0]
    print("\n--- Extraction Result (Frame 0) ---")
    print(f"Detected Nodes: {first_frame_data['num_nodes']}")
    print(f"Explicit State (x_pos): {first_frame_data['x_pos'].shape}  <- Shape: [N, 4] (cx, cy, w, h)")
    print(f"Implicit Feature (z_vis): {first_frame_data['z_vis'].shape}   <- Shape: [N, 256] (Latent Vector)")
    print("\n[Success] Data is ready for the Physics-GNN module.")