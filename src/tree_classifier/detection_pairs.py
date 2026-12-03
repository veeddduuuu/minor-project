"""Find conservative development-only crown candidates in Planet's detection chips.

Requires pyproj, the detection COCO export, COGs, and STAC footprint overlap CSV.
Coordinates link image views; the species labels still come from the publication.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer

from .audit import ROOT
from scipy.ndimage import binary_erosion
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import graycoprops, local_binary_pattern

from .features import extract, _color_features, DISTANCES, ANGLES, PROPERTIES

OUT = ROOT/'results/annotation_review'
DATA = ROOT/'data/detection_review'


def decode_mask(annotation):
    rle = annotation.get("segmentation")
    if not isinstance(rle, dict) or not isinstance(rle.get("counts"), list):
        return None
    sizes = np.asarray(rle["counts"], dtype=int)
    if sizes.sum() != np.prod(rle["size"]) or (sizes < 0).any():
        raise ValueError("Invalid COCO mask")
    return np.repeat(np.arange(len(sizes)) % 2, sizes).reshape(rle["size"], order="F").astype(bool)


def masked_features(rgb, mask):
    # Only real crown pixels, in-mask pairs, and complete LBP neighborhoods contribute.
    interior = binary_erosion(mask, structure=np.ones((3,3),dtype=bool))
    if not interior.any():
        return None
    color = rgb.astype(float) / 255
    values = _color_features(color[mask][:,None,:])
    values.extend(_color_features(rgb2hsv(color)[mask][:,None,:]))
    gray = np.rint(rgb2gray(color)*255).astype(np.uint8)
    levels = gray // 16
    matrices = np.empty((16,16,len(DISTANCES),len(ANGLES)))
    H,W = mask.shape
    for i,distance in enumerate(DISTANCES):
        for j,angle in enumerate(ANGLES):
            dy,dx = round(distance*np.sin(angle)),round(distance*np.cos(angle))
            a = np.s_[max(0,-dy):min(H,H-dy),max(0,-dx):min(W,W-dx)]
            b = np.s_[max(0,dy):min(H,H+dy),max(0,dx):min(W,W+dx)]
            valid = mask[a] & mask[b]
            if not valid.any():
                return None
            counts = np.bincount(16*levels[a][valid].astype(int)+levels[b][valid],minlength=256).reshape(16,16)
            matrices[:,:,i,j] = (counts+counts.T)/(2*valid.sum())
    for prop in PROPERTIES:
        values.extend(graycoprops(matrices,prop).ravel())
    codes = local_binary_pattern(gray,8,1,method="uniform")[interior].astype(int)
    values.extend(np.bincount(codes,minlength=10)/len(codes))
    result=np.array(values,dtype=np.float32)
    assert result.shape==(164,) and np.isfinite(result).all()
    return result


def main():
    scope = json.loads((ROOT/'results/77fe202ea07f/splits.json').read_text())['known']
    dev = {r['pixel_id'] for r in scope['train']}
    rows = {r['pixel_id']:r for r in json.loads((ROOT/'results/full_audit.json').read_text())['crops']}
    overlap = pd.read_csv(OUT/'chip_overlap.csv')
    chips = set(overlap.loc[overlap.pixel_id.isin(dev),'chip'])
    annotations = json.loads((DATA/'instances.json').read_text())
    chip_ids = {r['id']:Path(r['file_name']).stem for r in annotations['images']}
    boxes = defaultdict(list)
    for a in annotations['annotations']:
        name = chip_ids[a['image_id']]
        if name in chips:
            boxes[name].append(a)
    candidates = []
    usage = defaultdict(set)
    for chip, part in overlap[overlap.chip.isin(chips)].groupby('chip'):
        with Image.open(DATA/(chip+'.tif')) as image:
            geo = image.tag_v2[34735]
            epsg = next(geo[i+3] for i in range(4,len(geo),4) if geo[i]==3072)
            transform = Transformer.from_crs(4326,epsg,always_xy=True)
            x0,y0=image.tag_v2[33922][3:5]
            dx,dy=image.tag_v2[33550][:2]
            shape=image.size
        def pixel(lon,lat):
            x,y=transform.transform(lon,lat)
            return ((x-x0)/dx,(y0-y)/dy)
        for key in part.pixel_id:
            r=rows[key]
            cx,cy=pixel(r['longitude'],r['latitude'])
            inside=[]
            for a in boxes[chip]:
                x,y,w,h=a['bbox']
                if x<=cx<x+w and y<=cy<y+h:
                    usage[(chip,a['id'])].add(key)
                    inside.append(a)
            if key not in dev or len(inside)!=1 or not r['bbox']:
                continue
            west,south,east,north=r['bbox']
            corners=np.array([pixel(lon,lat) for lon in (west,east) for lat in (south,north)])
            l,t=corners.min(axis=0); rr,b=corners.max(axis=0)
            a=inside[0]; x,y,w,h=a['bbox']
            inter=max(0,min(rr,x+w)-max(l,x))*max(0,min(b,y+h)-max(t,y))
            union=(rr-l)*(b-t)+w*h-inter
            iou=inter/union if union>0 else 0
            if iou<0.5 or min(w,h)<3 or x<0 or y<0 or x+w>shape[0] or y+h>shape[1]:
                continue
            mask=decode_mask(a)
            if mask is None or not mask[int(cy),int(cx)]:
                continue
            candidates.append(dict(pixel_id=key,chip=chip,annotation_id=a['id'],iou=float(iou),
                                   x=x,y=y,w=w,h=h,gsd=dx,source_width=r['width'],source_height=r['height'],
                                   segmentation=bool(a.get('segmentation')),label=r['label']))
    chosen={}
    for c in sorted(candidates,key=lambda c:(-c['iou'],c['chip'])):
        if len(usage[(c['chip'],c['annotation_id'])])==1:
            chosen.setdefault(c['pixel_id'],c)
    annotations_by_id={a['id']:a for subset in boxes.values() for a in subset}
    vectors, masked, ids = [], [], []
    pd.DataFrame(list(chosen.values())).to_csv(OUT/'crown_pairs.csv',index=False)
    print('Unique development candidates',len(chosen),Counter(c['label'] for c in chosen.values()),flush=True)
    for c in chosen.values():
        with Image.open(DATA/(c['chip']+'.tif')) as image:
            x,y,w,h=(c[k] for k in ('x','y','w','h'))
            l,t,r,b=int(np.floor(x)),int(np.floor(y)),int(np.ceil(x+w)),int(np.ceil(y+h))
            rgb=np.asarray(image.convert('RGB').crop((l,t,r,b)))
            mask=decode_mask(annotations_by_id[c['annotation_id']])[t:b,l:r]
            feature=masked_features(rgb,mask)
            if feature is not None:
                ids.append(c['pixel_id'])
                masked.append(feature)
                vectors.append(extract(rgb))
    if ids:
        np.savez_compressed(OUT/'crown_features.npz',pixel_id=np.array(ids),features=np.stack(vectors),
                            masked=np.stack(masked))
    print('Mask-extractable pairs:',len(ids))


if __name__=='__main__':
    main()
