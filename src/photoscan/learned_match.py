"""Learned features and matching (DISK + LightGlue, kornia) for COLMAP.

Runs in the torch process and writes ``matches.npz``; ``sfm.run(features='learned')``
loads it into COLMAP's database in a separate pycolmap process, where COLMAP does
geometric verification (RANSAC) and bundle adjustment. This replaces COLMAP's own
ALIKED/LightGlue, which needs an ONNX-enabled build the macOS wheel lacks.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image


def extract_and_match(image_dir, out_npz, names=None, max_side=1024, num_features=2048, min_matches=15, log=print):
    import torch
    import kornia.feature as KF
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    image_dir = Path(image_dir)
    names = sorted(names or [p.name for p in image_dir.iterdir()
                             if p.suffix.lower() in ('.jpg', '.jpeg', '.png') and not p.name.startswith('._')])
    disk = KF.DISK.from_pretrained('depth').to(dev).eval()
    lg = KF.LightGlueMatcher('disk').to(dev).eval()
    feats = []
    with torch.inference_mode():
        for i, n in enumerate(names):
            img = Image.open(image_dir / n).convert('RGB')
            W, H = img.size
            s = min(1.0, max_side / max(W, H))
            w, h = (int(W * s) // 16 * 16, int(H * s) // 16 * 16)
            t = torch.from_numpy(np.asarray(img.resize((w, h)))).permute(2, 0, 1).float()[None].to(dev) / 255
            f = disk(t, num_features, pad_if_not_divisible=True)[0]
            kp = f.keypoints.cpu().numpy() * [W / w, H / h]
            feats.append((kp.astype(np.float32), f.descriptors, (W, H), (w / W, h / H)))
        if log:
            log(f'DISK features: {len(names)} images')
        pairs, matches = [], []
        for k, (i, j) in enumerate(combinations(range(len(names)), 2)):
            ki, di, _, si = feats[i]
            kj, dj, _, sj = feats[j]
            lafi = KF.laf_from_center_scale_ori(torch.from_numpy((ki * si).astype(np.float32)).to(dev)[None], torch.ones(1, len(ki), 1, 1, device=dev))
            lafj = KF.laf_from_center_scale_ori(torch.from_numpy((kj * sj).astype(np.float32)).to(dev)[None], torch.ones(1, len(kj), 1, 1, device=dev))
            dist, idx = lg(di, dj, lafi, lafj)
            if len(idx) >= min_matches:
                pairs.append((i, j)); matches.append(idx.cpu().numpy().astype(np.uint32))
            if log and k % 1000 == 0:
                log(f'LightGlue pair {k}: {len(pairs)} pairs kept')
    np.savez_compressed(out_npz, names=np.array(names), pairs=np.array(pairs, int).reshape(-1, 2),
                        keypoints=np.array([f[0] for f in feats], dtype=object),
                        matches=np.array(matches, dtype=object), allow_pickle=True)
    return len(names), len(pairs)


if __name__ == '__main__':
    import sys
    print(extract_and_match(sys.argv[1], sys.argv[2]))
