# Sapiens2-Pose 推理源码

一个源码项目，两种后端：**PyTorch / MIGraphX**。输入 JPG/PNG，输出每个人的 308 个原图关键点、分数 JSON 和骨架叠加图。支持 0.4B、0.8B、1B、5B。

本仓库包含固定版本的 Meta 官方模型、配置、前后处理和骨架绘图源码，**无需再克隆 Sapiens2 仓库**。模型权重需要单独下载；MIGraphX 路径还需要系统中安装已合入 Sapiens2 修复的 GPU 版 MIGraphX。

## 安装

在已安装 GPU 版 PyTorch / Torchvision 的 DTK 26.10、Python 3.12 环境中：

```bash
git clone https://github.com/s1mplezpc/sapiens2-pose-inference.git
cd sapiens2-pose-inference
python -m pip install -e '.[export]'
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

安装会解析 Python 依赖，保留已经满足版本要求的 HCU PyTorch。请使用与 DTK 配套的 Torch/Torchvision；不要用普通 CPU/CUDA wheel 替换 HCU 版本。MIGraphX Python binding 与运行库由系统提供，需匹配 Python ABI 和 GPU 架构。

## 下载权重

```bash
export MODEL_SIZE=1b  # 0.4b / 0.8b / 1b / 5b
hf download "facebook/sapiens2-pose-${MODEL_SIZE}" \
  "sapiens2_${MODEL_SIZE}_pose.safetensors" --local-dir "weights/${MODEL_SIZE}"
hf download facebook/detr-resnet-101-dc5 --local-dir weights/detr-resnet-101-dc5
```

## Torch：输入图片

```bash
sapiens2-pose infer --backend torch \
  --model-size "${MODEL_SIZE}" \
  --checkpoint "weights/${MODEL_SIZE}/sapiens2_${MODEL_SIZE}_pose.safetensors" \
  --detector ./weights/detr-resnet-101-dc5 \
  --image ./person.jpg --output ./output/torch
```

## MIGraphX：导出并推理

```bash
sapiens2-pose export --model-size "${MODEL_SIZE}" \
  --checkpoint "weights/${MODEL_SIZE}/sapiens2_${MODEL_SIZE}_pose.safetensors" \
  --onnx "models/${MODEL_SIZE}/pose.onnx"

export MIGRAPHX_DISABLE_REPLACE_SINGLE_OP=1
export MIGRAPHX_ENABLE_GEMM_SOFTMAX_GEMM_FUSE=1
export MIGRAPHX_ENABLE_DEBUG_MHA=2
sapiens2-pose infer --backend migraphx \
  --model-size "${MODEL_SIZE}" --onnx "models/${MODEL_SIZE}/pose.onnx" \
  --detector ./weights/detr-resnet-101-dc5 \
  --image ./person.jpg --output ./output/migraphx
```

自动检测人物、官方 UDP 裁剪/归一化、逐人静态 B1 前向、官方热图解码/坐标还原，最后输出 `pose.json` 和 `pose.jpg`。默认保留官方 flip test，每人会做原图和翻转图两次前向；两后端均可用 `--no-flip` 关闭。检测器默认跑 CPU，可用 `--detector-device cuda:0` 改为 GPU。

官方检测器无检出时会回退整图框；这不能用于判断“图中有人”。关键点顺序是 Sociopticon-308，而非 COCO17。完整热图及解码结果的 NaN/Inf 检查失败会终止，不填假结果。

## Cookbook

| 后端 | 文档 | 包含内容 |
| --- | --- | --- |
| PyTorch | [Torch Cookbook](docs/torch.md) | 环境、四尺寸权重、图片推理、输出格式、可选 compile |
| MIGraphX | [MIGraphX Cookbook](docs/migraphx.md) | 修复版库要求、ONNX 导出、图片推理、FA 编译图检查 |

## 源码结构

```text
sapiens2_pose/        统一 CLI、Torch/MIGraphX 后端与官方流程适配
sapiens/             Meta 官方固定版本源码（未改模型数学）
docs/torch.md        Torch Cookbook
docs/migraphx.md     MIGraphX Cookbook
UPSTREAM_SOURCE.json 官方来源、commit 和逐文件 blob SHA
```

`sapiens/` 保留官方注册机制需要的模块，包含原框架的通用模块；应用入口只执行推理。MIGraphX 编译器源码及权重不放入仓库。已通过官方源码逐文件 SHA 核对、wheel 构建、独立虚拟环境安装、仓库外 CLI 启动及四尺寸配置/绘图源码打包检查。上述检查不能代替 GPU 验证：新项目尚未做图片入口的 GPU 端到端验收，不把旧实验结果作为本项目已验结果。

## 来源和许可证

官方源码来自 [facebookresearch/sapiens2](https://github.com/facebookresearch/sapiens2)，固定 commit `7e5bae88456ac418ff0e58e74106c9fe192055d4`。保留原版权声明和 [Sapiens2 License](LICENSE)，使用及再分发遵循该许可证；权重也有相应使用条件。详见 [第三方来源](THIRD_PARTY_NOTICES.md)。本仓库是推理集成项目，不是 Meta 官方发布。
