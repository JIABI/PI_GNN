import torch

import torch.nn as nn

from torchvision import transforms


class DinoVisionEncoder(nn.Module):

    def __init__(self, z_dim=2):

        super().__init__()

        print("Loading DINOv2 (Small) backbone...")

        # --- 自动修复逻辑 ---

        repo = 'facebookresearch/dinov2'

        model_name = 'dinov2_vits14'

        try:

            # 尝试正常加载

            self.backbone = torch.hub.load(repo, model_name, verbose=False)

        except Exception as e:

            print(f"⚠️ Cache error detected: {e}")

            print("🔄 Force reloading DINOv2 from GitHub...")

            # 如果报错，强制重新下载最新代码

            self.backbone = torch.hub.load(repo, model_name, force_reload=True, verbose=True)

        # 冻结参数 (不参与训练)

        for param in self.backbone.parameters():
            param.requires_grad = False

        # 映射头: 384 (Small Dim) -> z_dim (2)

        self.head = nn.Sequential(

            nn.Linear(384, 256),

            nn.LayerNorm(256),  # 加个 Norm 会更稳

            nn.GELU(),

            nn.Linear(256, z_dim)

        )

        # DINOv2 标准预处理

        self.transform = transforms.Compose([

            transforms.Resize((224, 224)),

            transforms.ToTensor(),

            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        ])

    def forward(self, image_tensor):

        # 确保输入在同一设备

        x = image_tensor

        if image_tensor.shape[-1] != 224:
            # 如果 dataset 没做 transform，这里补救一下（一般 dataset 做了就不需要）

            # 但 DINOv2 严格要求 Normalize，建议放在 Dataset 里做

            pass

        with torch.no_grad():
            features = self.backbone(x)  # Output: [B, 384]

        return self.head(features)
