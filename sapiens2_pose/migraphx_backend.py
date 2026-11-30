"""Image inference with MIGraphX pose and official Python pre/postprocessing."""
from pathlib import Path
from .common import arguments, official_modules, run_image


def main(argv=None):
    parser = arguments('Sapiens2-Pose: MIGraphX image inference')
    parser.add_argument('--onnx', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.device != 'cuda:0':
        parser.error('Expose one physical GPU to this process and use logical cuda:0')
    official_modules(args)
    import migraphx as mg
    import numpy as np
    import torch

    program = mg.parse_onnx(str(args.onnx), map_input_dims={'images': [1, 3, 1024, 768]})
    # Single-image usability: automatic host/device copies, no manual GPU pointer binding.
    program.compile(mg.get_target('gpu'), offload_copy=True, device_id=0,
                    fast_math=True, exhaustive_tune=False)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'compiled_ir.txt').write_text(str(program), encoding='utf-8')
    print(f'MIGraphX module: {mg.__file__}; compiled IR: {args.output / "compiled_ir.txt"}')

    def forward(inputs):
        array = np.ascontiguousarray(inputs.cpu().numpy(), dtype=np.float16)
        if not np.isfinite(array).all():
            raise RuntimeError('Non-finite input')
        outputs = program.run({'images': mg.argument(array)})
        mg.gpu_sync()
        if len(outputs) != 1:
            raise RuntimeError(f'Expected one heatmap output, got {len(outputs)}')
        heatmaps = np.array(outputs[0], copy=True)
        if heatmaps.dtype != np.float16:
            raise RuntimeError(f'Expected FP16 heatmaps, got {heatmaps.dtype}')
        return torch.from_numpy(heatmaps)

    run_image(args, forward)


if __name__ == '__main__':
    main()
