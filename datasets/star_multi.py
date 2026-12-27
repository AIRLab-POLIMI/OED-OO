from pathlib import Path

import torch
import torch.utils.data
from pycocotools import mask as coco_mask
from .coco_video_parser import CocoVID
from .torchvision_datasets import CocoDetection as TvCocoDetection
from util.misc import get_local_rank, get_local_size
import datasets.transforms_multi as T
from torch.utils.data.dataset import ConcatDataset
import random
import pdb

from .ag_multi import DSGGDataset, ConvertCocoPolysToMask, make_coco_transforms
from .star_single import REL_GROUPS, ID_TO_COL, build_rel_labels, _xywh_to_xyxy_clamped, _valid


class DSGGDatasetOO(DSGGDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prepare = ConvertCocoPolysToMaskOO(self._transforms)
    
    def post_process_target(self, target):

        if type(target) == list:
            targets = []
            for tgt in target:
                tgt = self.post_process_target(tgt)
                targets.append(tgt)
            return targets

        out_boxes = target['boxes']
        out_labels = target['labels']
        n = target.pop('n')

        target['obj_boxes'] = out_boxes[:n]
        target['sub_boxes'] = out_boxes[n:]
        target['obj_labels'] = out_labels[:n]
        target['subj_labels'] = out_labels[n:]

        return target


class ConvertCocoPolysToMaskOO(ConvertCocoPolysToMask):

    def __call__(self, image, target):
        w, h = image.size
        anno = [o for o in target["annotations"]
                if 'iscrowd' not in o or o['iscrowd'] in (0, -1)]
        person, rels = (anno[0] if anno else None), anno[1:]
        is_oo = [o.get('isobjobj', False) for o in rels]

        o_boxes = _xywh_to_xyxy_clamped([o["bbox"] for o in rels], w, h)
        s_boxes = _xywh_to_xyxy_clamped(
            [o['subj_bbox'] if oo else person['bbox'] for o, oo in zip(rels, is_oo)], w, h)
        o_classes = torch.tensor([o["category_id"] for o in rels], dtype=torch.int64)
        s_classes = torch.tensor(
            [o['subj_id'] if oo else person['category_id'] for o, oo in zip(rels, is_oo)],
            dtype=torch.int64)

        rels = build_rel_labels(anno)
        spatial = rels["spatial"]
        contact = rels["contacting"]

        keep = _valid(o_boxes) & _valid(s_boxes)
        o_boxes, s_boxes = o_boxes[keep], s_boxes[keep]
        o_classes, s_classes = o_classes[keep], s_classes[keep]
        spatial, contact = spatial[keep], contact[keep]

        n = len(o_boxes)
        assert n == len(o_classes), "Labels and boxes count should be equal"

        boxes = torch.cat([o_boxes, s_boxes], dim=0)          # [objects..., subjects...]
        target = {
            "orig_size": torch.as_tensor([int(h), int(w)]),
            "size": torch.as_tensor([int(h), int(w)]),
            "boxes": boxes,
            "labels": torch.cat([o_classes, s_classes], dim=0),
            "iscrowd": torch.zeros(2 * n, dtype=torch.int64),
            "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
            "n": n,
            'spatial_labels': spatial,
            'contacting_labels': contact,
            'matching_labels': torch.ones(n, dtype=torch.int64)
        }
        
        return image, target


def build(image_set, args):
    root = Path(args.data_path)
    assert root.exists(), f'provided data path {root} does not exist'
    mode = 'instances'
    PATHS = {
        "train": (root / "action-genome", root / "star" / "annotations" / args.train_annotations_file),
        "val": (root / "action-genome", root / "star" / "annotations" / args.test_annotations_file),
    }
    img_folder, anno_file = PATHS[image_set]
    dataset = DSGGDatasetOO(img_folder, anno_file, transforms=make_coco_transforms(image_set), is_train=(not args.eval) or (image_set == 'val'), 
                          interval1=args.interval1, interval2=args.interval2, num_ref_frames=args.num_ref_frames, 
                          cache_mode=args.cache_mode, local_rank=get_local_rank(), local_size=get_local_size(), 
                          seq_sort=args.seq_sort, return_ref_targets=args.dsgg_task in ['sgcls', 'predcls'] or args.use_matched_query)

    return dataset