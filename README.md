# MinVis: Visual Semantic Minimum Representation

> **核心问题：一张图像至少需要多少像素，才能完整传递其语义信息？**

MinVis 是一个自监督的视觉语义压缩框架。它将任意 RGB 图像压缩为 **32×32 的二值图（1024 个像素，每个像素非黑即白）**，并从这 1024 个像素重建出原始图像——以此验证：哪些像素是语义不可缺少的，哪些是视觉冗余的。

---

## 研究动机

传统图像压缩（JPEG、WebP）优化像素保真度，而非语义保留。现有视觉表征研究缺乏一个能回答"语义最小像素集合"的端到端框架。

本项目借鉴 **DeepJSCC 联合编解码范式**，通过重建自监督替代配对标注，彻底规避人工标注瓶颈。

---

## 架构

```
RGB (224×224×3)
    │
    ▼
CLIP ViT-B/16  [冻结，提供语义先验]
    │  768-dim patch features (14×14)
    ▼
Compress Module  [可训练, ~8M params]
  ResBlock × 3 → ResBlock × 3 → ResBlock × 3
  14×14 → 22×22 → 32×32
  STE 直通估计器 (可微二值化)
    │
    ▼
32×32 Binary Map  [1024 像素, {0,1}]
    │
    ▼
Recon Decoder  [可训练, ~22M params]
  ResBlock × 3 → ↑56 → ResBlock × 3 → ↑112 → ResBlock × 3 → ↑224
    │
    ▼
Reconstructed RGB (224×224×3)
```

**可训练参数：~30M**（+ 冻结 CLIP 86M）

---

## 损失函数

| 损失项 | 权重 | 作用 |
|--------|------|------|
| L1 重建 | 1.0 | 像素级基础结构 |
| LPIPS 感知 | 0.5 | 语义感知质量（非像素级） |
| CLIP 循环一致性 | 1.0 | cos(CLIP(rgb), CLIP(recon)) 语义保留 |
| 二值化正则 | 0.1 | 推动输出趋向 {0,1} |
| 稀疏性 | 0.01 | 信息瓶颈，减少"开启"像素数量 |

---

## 数据集

使用 **LVIS v1**（基于 COCO 2017 图像）：
- 训练图像：~118K
- 实例标注：~1.27M（1203 个细粒度类别）
- 长尾采样：RFS（Repeat Factor Sampling）

---

## 快速开始

**1. 安装依赖**
```bash
pip install -r requirements.txt
```

**2. 准备数据**

LVIS 标注文件（COCO 2017 图像可直接复用）：
```bash
wget "https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip"
wget "https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip"
unzip lvis_v1_train.json.zip && unzip lvis_v1_val.json.zip
```

修改 `configs/default.yaml` 中的路径：
```yaml
data:
  root: "data/lvis"
  img_dir: "/path/to/coco/train2017"   # 指向已有的 COCO 图像目录
```

**3. 训练**
```bash
python train.py --config configs/default.yaml
```

**4. 从断点恢复**
```bash
python train.py --config configs/default.yaml --resume checkpoints/last.pth
```

---

## 评估指标

| 指标 | 说明 |
|------|------|
| `clip_cycle_similarity` | cos(CLIP(rgb), CLIP(recon))，主指标 |
| `recon_lpips` | 感知重建质量 |
| `recon_psnr` | 像素级重建质量（参考用） |
| `binary_density` | 二值图中"开启"像素比例 |
| `compression_ratio` | bits(binary) / bits(rgb) |

---

## 项目结构

```
MinVis/
├── configs/
│   └── default.yaml          # 全局配置
├── models/
│   ├── encoder.py            # CLIP 冻结编码器
│   ├── compress.py           # 压缩模块 + STE 二值化
│   ├── recon.py              # 重建解码器
│   └── minvis.py             # 完整 pipeline
├── losses/
│   └── multi_loss.py         # 复合损失函数
├── data/
│   └── lvis_dataset.py       # LVIS 数据加载 + RFS 采样
├── utils/
│   ├── config.py             # YAML → SimpleNamespace
│   ├── ema.py                # 指数移动平均权重
│   └── metrics.py            # 评估指标计算
├── scripts/
│   └── download_lvis.sh      # 数据下载脚本
├── train.py                  # 训练主脚本
└── requirements.txt
```

---

## 硬件要求

| 配置 | 说明 |
|------|------|
| GPU | RTX 4070 Super (12GB VRAM) 或同等 |
| 精度 | AMP FP16/BF16（默认开启） |
| 显存占用 | ~8GB（batch_size=32） |

---

## 引用

如果本项目对你的研究有帮助，欢迎引用。

```bibtex
@misc{minvis2025,
  title   = {MinVis: Visual Semantic Minimum Representation via Binary Bottleneck Autoencoder},
  year    = {2025}
}
```
