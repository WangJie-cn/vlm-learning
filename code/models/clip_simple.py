"""
简化版 CLIP 实现 - 用于学习理解
适合 RTX 4070 (12GB) 训练小规模数据
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel


class SimpleCLIP(nn.Module):
    """
    简化的 CLIP 架构演示
    
    核心思想：
    1. 图像编码器 -> 图像特征向量
    2. 文本编码器 -> 文本特征向量  
    3. 对比学习：让匹配的图文对相似度高，不匹配的相似度低
    """
    
    def __init__(self, embed_dim=512, vision_dim=768, text_dim=512):
        super().__init__()
        
        # 图像投影层（假设使用 ViT 提取特征）
        self.image_projection = nn.Linear(vision_dim, embed_dim)
        
        # 文本投影层
        self.text_projection = nn.Linear(text_dim, embed_dim)
        
        # 可学习的温度参数
        self.temperature = nn.Parameter(torch.ones([]) * 0.07)
        
    def forward(self, image_features, text_features):
        """
        Args:
            image_features: (batch, vision_dim) 图像特征
            text_features: (batch, text_dim) 文本特征
            
        Returns:
            logits_per_image: (batch, batch) 图像到文本的相似度
            logits_per_text: (batch, batch) 文本到图像的相似度
        """
        # 投影到共同空间
        image_embeds = self.image_projection(image_features)
        text_embeds = self.text_projection(text_features)
        
        # L2 归一化
        image_embeds = F.normalize(image_embeds, dim=-1)
        text_embeds = F.normalize(text_embeds, dim=-1)
        
        # 计算余弦相似度矩阵
        logits_per_image = image_embeds @ text_embeds.T / self.temperature
        logits_per_text = logits_per_image.T
        
        return logits_per_image, logits_per_text


def contrastive_loss(logits_per_image, logits_per_text):
    """
    CLIP 对比学习损失 (InfoNCE)
    
    目标：对角线元素（正样本对）的相似度要高于其他位置
    """
    batch_size = logits_per_image.shape[0]
    labels = torch.arange(batch_size, device=logits_per_image.device)
    
    # 图像到文本的损失
    loss_i2t = F.cross_entropy(logits_per_image, labels)
    
    # 文本到图像的损失
    loss_t2i = F.cross_entropy(logits_per_text, labels)
    
    # 双向损失的平均
    return (loss_i2t + loss_t2i) / 2


# ==================== 使用示例 ====================

def demo_training_loop():
    """演示训练流程"""
    
    # 初始化模型
    model = SimpleCLIP(embed_dim=512, vision_dim=768, text_dim=512)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    # 模拟数据 (实际使用时替换为真实数据加载器)
    batch_size = 32
    image_features = torch.randn(batch_size, 768)  # 假设 ViT 输出
    text_features = torch.randn(batch_size, 512)   # 假设文本编码器输出
    
    # 训练步骤
    model.train()
    optimizer.zero_grad()
    
    logits_i, logits_t = model(image_features, text_features)
    loss = contrastive_loss(logits_i, logits_t)
    
    loss.backward()
    optimizer.step()
    
    print(f"Loss: {loss.item():.4f}")
    print(f"Temperature: {model.temperature.item():.4f}")


if __name__ == "__main__":
    print("=" * 50)
    print("CLIP 简化实现演示")
    print("=" * 50)
    demo_training_loop()
