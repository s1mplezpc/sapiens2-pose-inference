# Sapiens2-Pose 图片推理：MIGraphX

输入图片，输出每个人的 **308 个原图关键点和骨架叠加图**。支持 0.4B、0.8B、1B、5B；以下用 1B。MIGraphX 执行姿态网络，人物检测、裁剪、归一化、UDP 解码、坐标还原和绘图复用 Meta 官方实现，与 [PyTorch Cookbook](torch.md) 共用同一套代码。

## 环境与模型

使用 DTK 26.10、Python 3.12、HCU PyTorch，以及**包含已合入 Sapiens2 修复的 MIGraphX 构建**。Python binding 必须与当前 Python ABI 一致，GPU 目标必须包含当前设备架构。不要把先前的私有实验库路径直接当作交付依赖。

官方源码已经随本项目提供，无需单独克隆；已有权重可以复用。在本项目的上级目录执行以下准备步骤。

```bash
git clone https://github.com/s1mplezpc/sapiens2-pose-inference.git
cd sapiens2-pose-inference
python -m pip install -e '.[export]'

export MODEL_SIZE=1b  # 可改为 0.4b、0.8b、5b
hf download "facebook/sapiens2-pose-${MODEL_SIZE}" \
  "sapiens2_${MODEL_SIZE}_pose.safetensors" --local-dir "weights/${MODEL_SIZE}"
hf download facebook/detr-resnet-101-dc5 --local-dir weights/detr-resnet-101-dc5

python -c 'import migraphx as mg, torch; print(mg.__file__); print(torch.__version__); print(torch.cuda.get_device_name(0))'
```

MIGraphX 源码与构建说明见[项目仓库](https://developer.sourcefind.cn/codes/OpenDAS/migraphx)。从包含修复的 main 构建时保留实际 commit、DTK 版本和 GPU 架构作为复现记录；本文不要求回退到合入前的实验分支。按官方模型许可证使用权重。

## 导出 ONNX（每个模型只需一次）

```bash
sapiens2-pose export \
  --model-size "${MODEL_SIZE}" \
  --checkpoint "weights/${MODEL_SIZE}/sapiens2_${MODEL_SIZE}_pose.safetensors" \
  --onnx "models/${MODEL_SIZE}/pose.onnx"
```

导出原 FP16 姿态网络，opset 18、静态 B1，输入名 `images`，输出名 `heatmaps`。不把检测、裁剪或解码嵌入 ONNX，也不额外运行 `quantize_fp16`。导出会生成外部权重文件，必须与 ONNX 一起保留，不能只搬走 `.onnx` 文件。导出需要足够 CPU 内存及磁盘，5B 尤其如此。

## 输入图片，输出 Pose

在当前进程只暴露一张 GPU 的环境中运行，使用逻辑设备 `cuda:0`。

```bash
# 在后端导入和编译前设置，沿用已验 FA 路径的编译开关。
export MIGRAPHX_DISABLE_REPLACE_SINGLE_OP=1
export MIGRAPHX_ENABLE_GEMM_SOFTMAX_GEMM_FUSE=1
export MIGRAPHX_ENABLE_DEBUG_MHA=2

sapiens2-pose infer --backend migraphx \
  --model-size "${MODEL_SIZE}" \
  --onnx "models/${MODEL_SIZE}/pose.onnx" \
  --detector ./weights/detr-resnet-101-dc5 \
  --image ./person.jpg --output ./output/migraphx
```

`MIGRAPHX_DISABLE_REPLACE_SINGLE_OP=1` 避开旧 replace-single-op 的 concat 问题；GEMM/Softmax/GEMM 开关允许 MHA 匹配。vendor 中 `MIGRAPHX_ENABLE_DEBUG_MHA=2` 用于选择 FA 候选，并非性能计时器；具体编译结果须看 IR，不能只凭环境变量宣称已融合。不同发布版本可能改变这些开关，升级库时需重新核实。设置开关后必须重新编译原 ONNX。

默认人物检测在 CPU 上执行；多人图片逐人 B1 推理。默认保留官方 flip test，因此每个人有原图和翻转图两次前向；加 `--no-flip` 可关闭。Torch 对照也必须使用相同设置。

这个一次推理示例使用 `offload_copy=True` 和 `mg.argument(numpy)`：运行时自动处理 CPU/GPU 输入输出拷贝。其目的在于图片入口易用。它与此前设备驻留 I/O、`offload_copy=False` 的纯模型性能测试口径不同，不能把脚本总耗时直接与性能表比较；总耗时还包括 ONNX 编译、检测和前后处理。

## 输出及检查

| 文件 | 内容 |
| --- | --- |
| `output/migraphx/pose.jpg` | 使用官方骨架定义的姿态叠加图 |
| `output/migraphx/pose.json` | 逐人 `bbox_xyxy`、308×2 原图坐标及 308 个分数 |
| `output/migraphx/compiled_ir.txt` | 实际 GPU 编译图，便于检查 MHA/FA 路径 |

查看编译图中 `gpu::multi_head_attention_fa_` 算子；0.4B、0.8B、1B、5B 预期分别对应 24、32、40、56 个 Transformer 层，但是否实际全部融合应逐图核实。`--model-size` 必须与 ONNX 所属模型一致。

输入为 NCHW FP16 `[1,3,1024,768]`，输出为 FP16 `[1,308,256,192]`。官方裁剪与归一化使用 FP32，前向前转 FP16；完整热图逐次检查 NaN/Inf 后交给官方 CPU/FP32 UDP 解码。JSON 坐标在原图像素系中，点序为 Sociopticon-308。官方检测器无检出时回退到整图框，不能据此判断图片必有人。

有限输出和可视化不等于数据集精度通过。新 Cookbook 已做静态检查，这套图片入口、自动 offload 和当前发布库的组合尚未做 GPU 端到端验收；先用同一图片和相同 flip 设置对照 Torch，再做数据集评价。历史精度与性能结论只适用于对应已验版本及协议。

## 实现与官方参考

- [ONNX 导出](../sapiens2_pose/export_onnx.py) · [MIGraphX 推理](../sapiens2_pose/migraphx_backend.py) · [共用官方前后处理适配](../sapiens2_pose/common.py)
- [官方姿态指南](https://github.com/facebookresearch/sapiens2/blob/7e5bae88456ac418ff0e58e74106c9fe192055d4/docs/POSE.md) · [官方图片推理实现](https://github.com/facebookresearch/sapiens2/blob/7e5bae88456ac418ff0e58e74106c9fe192055d4/sapiens/pose/tools/vis/vis_pose.py)
