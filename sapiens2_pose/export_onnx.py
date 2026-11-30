"""Export only the pose network; preprocessing/UDP remain official Python code."""
import argparse
from pathlib import Path
from .common import config_path, official_modules


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-size', choices=['0.4b', '0.8b', '1b', '5b'], default='1b')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--onnx', type=Path, required=True)
    args = parser.parse_args(argv)
    official_modules(args)
    import onnx
    import torch
    from sapiens.pose.models import init_model

    model = init_model(config_path(args), args.checkpoint, device='cpu')
    model = model.eval().requires_grad_(False).half()
    args.onnx.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(model, (torch.zeros(1, 3, 1024, 768, dtype=torch.float16),),
            str(args.onnx), input_names=['images'], output_names=['heatmaps'],
            opset_version=18, dynamo=True, external_data=True, optimize=True)
    onnx.checker.check_model(str(args.onnx))
    print(f'Exported static B1: {args.onnx}; keep all accompanying external-data files')


if __name__ == '__main__':
    main()
