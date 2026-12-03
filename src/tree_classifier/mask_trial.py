"""Evaluate recovered crown masks using the original grouped development folds."""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
from PIL import Image,ImageDraw
from .annotation_experiment import OUTPUT,REFERENCE
from .audit import ROOT
from .features import FEATURE_NAMES
from .detection_pairs import decode_mask,DATA


def main():
    scope=json.loads((REFERENCE/'splits.json').read_text())['known']
    params=json.loads((REFERENCE/'evaluation.json').read_text())['selected_development']['params']
    paired=np.load(OUTPUT/'crown_features.npz')
    ids=paired['pixel_id']
    train=pd.DataFrame(scope['train']).set_index('pixel_id')
    cache=pd.read_parquet(ROOT/'features/features_a6cad5ba8fabe67d4a4e.parquet').set_index('pixel_id')
    metrics=[]; detailed=[]
    for fold in scope['folds']:
        fit,check=fold['fit'],fold['check']
        assert set(train.loc[fit,'group']).isdisjoint(train.loc[check,'group'])
        fit_ix=np.flatnonzero(np.isin(ids,fit));chk_ix=np.flatnonzero(np.isin(ids,check))
        X=cache.loc[fit,FEATURE_NAMES].to_numpy(); y=train.loc[fit,'label'].to_numpy()
        per_fold={}
        for augment in (False,True):
            model=ExtraTreesClassifier(**params)
            if augment:
                model.fit(np.concatenate((X,paired['masked'][fit_ix])),np.r_[y,train.loc[ids[fit_ix],'label'].values])
            else:
                model.fit(X,y)
            scores=model.predict(cache.loc[check,FEATURE_NAMES].to_numpy())
            per_fold['augmented' if augment else 'baseline']=accuracy_score(train.loc[check,'label'],scores)
            if not augment and len(chk_ix):
                keys=ids[chk_ix]
                pred={'original':model.predict(cache.loc[keys,FEATURE_NAMES].to_numpy()),
                      'box':model.predict(paired['features'][chk_ix]),'mask':model.predict(paired['masked'][chk_ix])}
                detailed.extend(dict(pixel_id=k,reference=train.at[k,'label'],**{n:s[i] for n,s in pred.items()})
                                for i,k in enumerate(keys))
        metrics.append(per_fold)
    df=pd.DataFrame(detailed)
    assert set(df.pixel_id)==set(ids) and len(df)==len(ids)
    df.to_csv(OUTPUT/'paired_predictions.csv',index=False)
    summary={'pairs':len(ids),'correct':{n:int((df.reference==df[n]).sum()) for n in ('original','box','mask')},
             'fold_accuracy':metrics,'mean_development_accuracy':pd.DataFrame(metrics).mean().to_dict()}
    (OUTPUT/'mask_trial.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
    pairs=pd.read_csv(OUTPUT/'crown_pairs.csv').sort_values('iou',ascending=False)
    sample=pairs.groupby('label',sort=True).head(2)
    annotations=json.loads((DATA/'instances.json').read_text())
    masks={a['id']:decode_mask(a) for a in annotations['annotations'] if a['id'] in set(sample.annotation_id)}
    audit={r['pixel_id']:r for r in json.loads((ROOT/'results/full_audit.json').read_text())['crops']}
    sheet=Image.new('RGB',(620,32+100*len(sample)),'white');draw=ImageDraw.Draw(sheet)
    draw.text((0,5),'Original RGB       Detection RGB      Crown mask applied      Publication label / box overlap',fill='black')
    for i,r in enumerate(sample.itertuples()):
        l,t,rr,b=int(r.x),int(r.y),int(np.ceil(r.x+r.w)),int(np.ceil(r.y+r.h))
        with Image.open(DATA/(r.chip+'.tif')) as chip:
            box=np.array(chip.convert('RGB').crop((l,t,rr,b)))
        mask=masks[r.annotation_id][t:b,l:rr]
        with Image.open(audit[r.pixel_id]['image']) as image:
            original=image.convert('RGB')
        for j,img in enumerate((original,Image.fromarray(box),Image.fromarray(np.where(mask[:,:,None],box,0)))):
            scale=76/max(img.size); thumb=img.resize(tuple(max(1,round(n*scale)) for n in img.size),Image.Resampling.NEAREST)
            sheet.paste(thumb,(5+100*j,32+100*i))
        draw.text((310,40+100*i),f'{r.label}  IoU {r.iou:.2f}',fill='black')
    sheet.save(OUTPUT/'paired_views.png')


if __name__=='__main__':
    main()
