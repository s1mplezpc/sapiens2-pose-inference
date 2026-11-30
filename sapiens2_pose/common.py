"""Use Meta's preprocessing, UDP decoder, detector and skeleton renderer."""
import argparse
import json
import sys
from pathlib import Path


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--model-size', choices=['0.4b', '0.8b', '1b', '5b'], default='1b')
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--detector', type=Path, required=True, help='Local official DETR snapshot')
    parser.add_argument('--output', type=Path, default=Path('output/pose'))
    parser.add_argument('--device', default='cuda:0', help='Pose GPU; expose one GPU for MIGraphX')
    parser.add_argument('--detector-device', default='cpu')
    parser.add_argument('--no-flip', action='store_true', help='Disable official flip test')
    parser.add_argument('--bbox-thr', type=float, default=0.3)
    parser.add_argument('--nms-thr', type=float, default=0.3)
    parser.add_argument('--kpt-thr', type=float, default=0.3)
    return parser


def official_source():
    return Path(__file__).resolve().parent.parent / 'sapiens'


def config_path(args):
    return official_source() / (
        'pose/configs/keypoints308/shutterstock_goliath_3po/'
        f'sapiens2_{args.model_size}_keypoints308_shutterstock_goliath_3po-1024x768.py'
    )


def official_modules(args):
    root = official_source()
    sys.path.insert(0, str(root.parent))
    sys.path.insert(0, str(root / 'pose/tools/vis'))
    import vis_pose
    from pose_render_utils import visualize_keypoints
    return vis_pose, visualize_keypoints


class PoseAdapter:
    """Expose official demo interface; evaluate one person at a time (static B1)."""
    def __init__(self, args, forward):
        import torch
        from sapiens.engine.config import Config
        from sapiens.engine.datasets import Compose
        from sapiens.registry import MODELS
        from sapiens.pose.datasets import UDPHeatmap, parse_pose_metainfo

        self.cfg = Config.fromfile(config_path(args))
        self.pipeline = Compose(self.cfg.test_pipeline)
        self.data_preprocessor = MODELS.build(self.cfg.data_preprocessor).cpu().float().eval()
        codec = dict(self.cfg.codec)
        if codec.pop('type') != 'UDPHeatmap':
            raise ValueError('Expected official UDPHeatmap configuration')
        self.codec = UDPHeatmap(**codec)
        self.pose_metainfo = parse_pose_metainfo(dict(from_file=str(
            official_source() / 'pose/configs/_base_/keypoints308.py')))
        if args.no_flip:
            self.cfg.val_cfg['flip_test'] = False
        self.forward = forward

    def __call__(self, inputs):
        import torch
        outputs = []
        for person in inputs.split(1):
            result = self.forward(person)
            if tuple(result.shape) != (1, 308, 256, 192):
                raise RuntimeError(f'Unexpected heatmap shape: {tuple(result.shape)}')
            if not torch.isfinite(result).all().item():
                raise RuntimeError('Non-finite pose heatmaps; refusing to decode NaN/Inf')
            # Official flip averaging and CPU UDP decoding use FP32.
            outputs.append(result.detach().cpu().float())
        return torch.cat(outputs)


def run_image(args, forward):
    import cv2
    import numpy as np
    import torch
    from types import SimpleNamespace

    official, render = official_modules(args)
    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f'Cannot read image: {args.image}')
    model = PoseAdapter(args, forward)
    detector_args = SimpleNamespace(device=args.detector_device,
        det_checkpoint=str(args.detector.resolve()), bbox_thr=args.bbox_thr, nms_thr=args.nms_thr)
    with torch.inference_mode():
        points, scores, boxes = official.process_one_image(detector_args, image, model)
    if not all(np.isfinite(v).all() for v in (*points, *scores, boxes)):
        raise RuntimeError('Non-finite decoded results')
    rgb = render(image=cv2.cvtColor(image, cv2.COLOR_BGR2RGB), keypoints=points,
        keypoints_visible=[np.ones_like(v, dtype=bool) for v in scores],
        keypoint_scores=scores, radius=3, thickness=1, kpt_thr=args.kpt_thr,
        skeleton=model.pose_metainfo['skeleton_links'],
        kpt_color=model.pose_metainfo['keypoint_colors'],
        link_color=model.pose_metainfo['skeleton_link_colors'])
    instances = [dict(bbox_xyxy=np.asarray(box).tolist(), keypoints=np.asarray(p).tolist(),
                      keypoint_scores=np.asarray(s).tolist())
                 for box, p, s in zip(boxes, points, scores)]
    args.output.mkdir(parents=True, exist_ok=True)
    payload = dict(image=str(args.image), image_size_hw=list(image.shape[:2]),
        model=f'facebook/sapiens2-pose-{args.model_size}', keypoint_format='Sociopticon-308',
        coordinate_system='original_image_pixels',
        flip_test=bool(model.cfg.val_cfg.get('flip_test', False)), instances=instances)
    (args.output / 'pose.json').write_text(json.dumps(payload, ensure_ascii=False,
        indent=2, allow_nan=False), encoding='utf-8')
    if not cv2.imwrite(str(args.output / 'pose.jpg'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError('Failed to write pose.jpg')
    print(f'{len(instances)} person crop(s): {args.output / "pose.json"}, {args.output / "pose.jpg"}')
