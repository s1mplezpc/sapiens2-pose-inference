"""Image -> official person detection -> Torch pose -> official UDP/rendering."""
from pathlib import Path
from .common import arguments, config_path, official_modules, run_image


def main(argv=None):
    parser = arguments('Sapiens2-Pose: PyTorch image inference')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--compile', action='store_true', help='Optional torch.compile (first call compiles)')
    args = parser.parse_args(argv)
    official_modules(args)
    import torch
    from sapiens.pose.models import init_model

    model = init_model(config_path(args), args.checkpoint, device='cpu')
    model = model.eval().requires_grad_(False).half().to(args.device)
    if args.compile:
        model = torch.compile(model, dynamic=False)

    def forward(inputs):
        with torch.inference_mode():
            return model(inputs.to(device=args.device, dtype=torch.float16).contiguous())

    run_image(args, forward)


if __name__ == '__main__':
    main()
