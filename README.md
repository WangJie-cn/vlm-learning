# 🚗 自动驾驶 VLM 学习平台

> 基于 Ruflo 多 Agent 系统的 VLM 学习环境

## 📋 目录结构

```
vlm-learning/
├── notes/              # 学习笔记
│   ├── papers/         # 论文笔记
│   ├── concepts/       # 概念总结
│   └── experiments/    # 实验记录
├── code/               # 代码实现
│   ├── data/           # 数据处理
│   ├── models/         # 模型实现
│   └── training/       # 训练脚本
├── datasets/           # 数据集（不上传 GitHub）
└── checkpoints/        # 模型权重（不上传 GitHub）
```

## 🖥️ 硬件配置

- **GPU:** NVIDIA RTX 4070 (12GB VRAM)
- **适合任务:** 
  - 小规模 VLM 微调
  - 数据预处理
  - 推理测试

## 📚 学习路线

### Phase 1: 基础
- [ ] CLIP 原理与实现
- [ ] Vision Transformer (ViT)
- [ ] 图文对齐损失函数

### Phase 2: VLM 架构
- [ ] LLaVA 架构分析
- [ ] Qwen-VL / InternVL
- [ ] 多模态 Tokenization

### Phase 3: 自动驾驶应用
- [ ] BEV 感知 (BEVFormer)
- [ ] 端到端自动驾驶
- [ ] nuScenes 数据集

## 🤖 Ruflo Agent 使用

```bash
# 启动学习助手
ruflo swarm spawn --type researcher --task "搜索最新的 VLM 论文"

# 代码生成
ruflo agent spawn coder --task "实现 CLIP 对比学习损失"

# 论文解读
ruflo agent spawn analyst --task "分析 LLaVA 论文的核心创新点"
```

## 📝 快速命令

```bash
# 查看系统状态
ruflo status

# 存储学习笔记到记忆系统
ruflo memory store -k "clip-loss" --value "CLIP 使用 InfoNCE 损失..."

# 搜索之前的笔记
ruflo memory search -q "对比学习"
```

---
*Created: 2026-03-01*
