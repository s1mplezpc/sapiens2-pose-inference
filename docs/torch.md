# Sapiens2-Pose 图片推理：PyTorch

输入一张图片，输出每个人的 **308 个原图关键点坐标、关键点分数和骨架叠加图**。支持 0.4B、0.8B、1B、5B；以下用 1B。

Sapiens2-Pose 是 top-down 姿态模型。完整流程为：图片 → 官方 DETR 人物检测 → 官方裁剪/归一化 → FP16 姿态网络 → 官方 UDP 解码/坐标还原 → 官方骨架绘图。多人图片自动逐人处理，不需要用户准备张量或手写人框。

## 环境与权重

使用包含可用 HCU PyTorch 的 DTK 26.10 环境，Python 3.12、PyTorch ≥ 2.7。先确认 `torch.cuda.is_available()` 为 `True`；DCU 版 PyTorch 也使用 `cuda` API。保留环境中已安装的 HCU PyTorch/Torchvision。

从工作目录克隆并安装本项目：

```bash
git clone https://github.com/s1mplezpc/sapiens2-pose-inference.git
cd sapiens2-pose-inference
python -m pip install -e .

export MODEL_SIZE=1b  # 可改为 0.4b、0.8b、5b
hf download "facebook/sapiens2-pose-${MODEL_SIZE}" \
  "sapiens2_${MODEL_SIZE}_pose.safetensors" --local-dir "weights/${MODEL_SIZE}"
hf download facebook/detr-resnet-101-dc5 --local-dir weights/detr-resnet-101-dc5
```

沿用官方模型许可证及权重使用条件。仓库内 `sapiens/` 已包含固定版本官方源码，用于绑定配置、关键点顺序和前后处理接口，无需另外克隆。

## 输入图片，输出 Pose

```bash
sapiens2-pose infer --backend torch \
  --model-size "${MODEL_SIZE}" \
  --checkpoint "weights/${MODEL_SIZE}/sapiens2_${MODEL_SIZE}_pose.safetensors" \
  --detector ./weights/detr-resnet-101-dc5 \
  --image ./person.jpg --output ./output/torch --device cuda:0
```

`--image` 可以是单人或多人图片。默认 DETR 在 CPU 上运行，姿态网络在 GPU 上运行；需要时加 `--detector-device cuda:0`。默认沿用官方配置的水平翻转测试，因而每个人有原图和翻转图两次前向；加 `--no-flip` 可关闭，两种后端比较时应保持相同选项。可选 `--compile` 启用 `torch.compile`，首次推理包含编译，单张图片通常不需要。

每个检测框按 B1 推理，输入 `[1,3,1024,768]`（NCHW、FP16），原始输出 `[1,308,256,192]`。官方预处理在 FP32 中完成 UDP 仿射裁剪、BGR→RGB 和归一化，之后转换 FP16。UDP 解码在 CPU/FP32 中执行。

## 输出文件

| 文件 | 内容 |
| --- | --- |
| `output/torch/pose.jpg` | 原图上叠加官方 308 点骨架、颜色和连线 |
| `output/torch/pose.json` | 图片尺寸、模型名、坐标约定、flip 设置和逐人预测 |

JSON 中 `instances` 的每一项包含 `bbox_xyxy`、`keypoints`（308×2）和 `keypoint_scores`（308）。坐标单位为原图像素，左上角为原点；点序为官方 Sociopticon-308，不是 COCO17。分数用于筛选关键点，不应直接当作概率。

官方检测器在没有检出人物时会回退到整图框。这仍会产生姿态预测，不代表图片中确实有人；业务需要“无人”结果时，应另外根据检测结果决定是否执行姿态推理。

脚本逐次检查完整热图和解码结果的 NaN/Inf；遇到非有限输出直接报错。通过这些检查表示产物可用，不能替代数据集 AP 或与参考后端的一致性验证。本文示例已做静态检查，尚未在 GPU 上完成这套新图片入口的端到端验收。

## 实现与官方参考

- [推理脚本](../sapiens2_pose/torch_backend.py) · [共用官方前后处理适配](../sapiens2_pose/common.py)
- [MIGraphX Cookbook](migraphx.md)
- [官方姿态指南](https://github.com/facebookresearch/sapiens2/blob/7e5bae88456ac418ff0e58e74106c9fe192055d4/docs/POSE.md) · [官方图片推理实现](https://github.com/facebookresearch/sapiens2/blob/7e5bae88456ac418ff0e58e74106c9fe192055d4/sapiens/pose/tools/vis/vis_pose.py)
