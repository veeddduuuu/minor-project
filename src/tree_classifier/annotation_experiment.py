"""Test whether agreement with one unambiguous source annotation helps training."""
from collections import Counter, defaultdict
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score

from .audit import RELEASE, ROOT, normalize
from .features import FEATURE_NAMES

REFERENCE = ROOT / 'results/77fe202ea07f'
OUTPUT = ROOT / 'results/annotation_review'
NAME = re.compile(r'^tree_(.+?)_(low|medium|high)_density_(near|far)_([a-z]+)_(\d+)_\d{8}_\d{6}_\d+\.jpg$')


def main():
    scope = json.loads((REFERENCE/'splits.json').read_text())['known']
    params = json.loads((REFERENCE/'evaluation.json').read_text())['selected_development']['params']
    train = pd.DataFrame(scope['train']).set_index('pixel_id')
    audit = json.loads((ROOT/'results/full_audit.json').read_text())
    rows = {r['pixel_id']:r for r in audit['crops'] if r['pixel_id'] in train.index}
    source = json.loads((RELEASE/'instances_default.json').read_text())
    categories = {r['id']:normalize(r['name']) for r in source['categories']}
    boxes = defaultdict(list)
    for ann in source['annotations']:
        boxes[ann['image_id']].append(categories[ann['category_id']])
    by_key = defaultdict(list)
    for image in source['images']:
        match = NAME.fullmatch(Path(image['file_name']).name)
        if match:
            prefix, _, _, direction, ordinal = match.groups()
            by_key[(normalize(prefix).replace(' ', '_'), direction, ordinal)].append(image)
    linked = []
    for key in train.index:
        r = rows[key]
        location, direction, ordinal = r['tree_id'].rsplit('_', 2)
        prefix = normalize(r['region']+'_'+location).replace(' ', '_')
        matches = by_key[(prefix,direction,ordinal)]
        anns = boxes[matches[0]['id']] if len(matches)==1 else []
        status = 'ambiguous_or_missing'
        category = ''
        if len(anns)==1:
            category = anns[0]
            status = 'agree' if category==r['label'] else 'disagree'
        linked.append(dict(pixel_id=key, species=r['label'],region=r['region'],status=status,
                           category=category, matched_image_count=len(matches),
                           image_name=matches[0]['file_name'] if len(matches)==1 else ''))
    review = pd.DataFrame(linked).set_index('pixel_id')
    OUTPUT.mkdir(exist_ok=True,parents=True)
    review.to_csv(OUTPUT/'development_links.csv')
    X = pd.read_parquet(ROOT/'features/features_a6cad5ba8fabe67d4a4e.parquet').set_index('pixel_id')
    trials={}
    for mode in ('baseline','double_weight_agreement','exclude_disagreements'):
        metrics=[]
        for fold in scope['folds']:
            fit,check=fold['fit'],fold['check']
            if mode=='exclude_disagreements':
                fit=review.loc[fit].query("status != 'disagree'").index.tolist()
            assert set(train.loc[fit,'group']).isdisjoint(train.loc[check,'group'])
            weights=1.+(review.loc[fit,'status'].eq('agree').to_numpy() if mode=='double_weight_agreement' else np.zeros(len(fit)))
            model=ExtraTreesClassifier(**params).fit(X.loc[fit,FEATURE_NAMES],train.loc[fit,'label'],sample_weight=weights)
            y=train.loc[check,'label']
            pred=model.predict(X.loc[check,FEATURE_NAMES])
            names=sorted(y.unique())
            metrics.append(dict(accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro'),
                                recall=dict(zip(names,recall_score(y,pred,labels=names,average=None)))))
        trials[mode]={'folds':metrics,'mean_accuracy':np.mean([r['accuracy'] for r in metrics]),
                      'mean_macro_f1':np.mean([r['macro_f1'] for r in metrics])}
        print(mode,trials[mode]['mean_accuracy'],flush=True)
    report={'link_status':dict(Counter(review.status)),'trials':trials,
            'scope':'Training-group cross-validation. Filename-derived single-image, single-box links are publisher evidence only.'}
    (OUTPUT/'results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
