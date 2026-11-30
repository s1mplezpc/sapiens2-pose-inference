"""One command for both inference backends and ONNX export."""
import argparse
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog='sapiens2-pose', description=(
        'Sapiens2-Pose image inference: Torch / MIGraphX. '
        'Use infer --backend torch|migraphx --help, or export --help.'))
    parser.add_argument('command', choices=['infer', 'export'])
    if not argv or argv[0] in ('-h', '--help'):
        parser.print_help()
        return
    args = parser.parse_args(argv[:1])
    rest = argv[1:]
    if args.command == 'export':
        from .export_onnx import main as export
        return export(rest)
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument('--backend', choices=['torch', 'migraphx'], default='torch')
    selected, remaining = selector.parse_known_args(rest)
    if selected.backend == 'torch':
        from .torch_backend import main as infer
    else:
        from .migraphx_backend import main as infer
    return infer(remaining)
