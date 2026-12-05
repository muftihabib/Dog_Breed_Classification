"""Sanity-check the dataset: python src/data/check_data.py data"""
import os,hashlib,collections,sys
import pandas as pd
from PIL import Image
sys.stdout.reconfigure(encoding='utf8')
D=sys.argv[1] if len(sys.argv)>1 else '.'
df=pd.read_csv(os.path.join(D,'labels.csv'))
print('columns',list(df.columns),'rows',len(df))
print('null values',int(df.isna().sum().sum()),'| duplicate ids',int(df.id.duplicated().sum()))
print('breed names with odd chars/whitespace/case:',[b for b in df.breed.unique() if b!=b.strip().lower()])
tr=set(os.listdir(os.path.join(D,'train'))); te=set(os.listdir(os.path.join(D,'test')))
ids={i+'.jpg' for i in df.id}
miss=sorted(ids-tr); extra=sorted(tr-ids)
print('train files',len(tr),'| labelled but missing',len(miss),'| files without label',len(extra),extra)
print('test files',len(te),'| overlap train/test names',len(te&tr),'| non-jpg',[f for f in tr|te if not f.endswith('.jpg')])
def scan(folder,files):
    bad=[];sizes=collections.Counter();modes=collections.Counter();h={}
    for f in files:
        p=os.path.join(D,folder,f)
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                im.load();modes[im.mode]+=1;sizes[im.size[0]*im.size[1]<100*100]+=1
        except Exception as e: bad.append((f,str(e)[:50]))
        h.setdefault(hashlib.md5(open(p,'rb').read()).hexdigest(),[]).append(f)
    dups=[v for v in h.values() if len(v)>1]
    return bad,modes,sizes,dups,h
bad,modes,sizes,dups,h=scan('train',sorted(tr))
print('TRAIN corrupt',len(bad),bad[:5],'| modes',dict(modes),'| tiny(<100x100)',sizes.get(True,0),'| exact duplicate groups',len(dups))
lab=dict(zip(df.id+'.jpg',df.breed))
conf=[[ (f,lab.get(f)) for f in v] for v in dups if len({lab.get(f) for f in v})>1]
print('duplicate groups with CONFLICTING labels',len(conf),conf[:3])
badt,modest,_,dupt,ht=scan('test',sorted(te))
print('TEST corrupt',len(badt),badt[:5],'| modes',dict(modest))
trh=set(h);print('test images identical to a train image',sum(1 for k in ht if k in trh))
vc=df.breed.value_counts();print('class count min/max/median',vc.min(),vc.max(),vc.median(),'| imbalance',round(vc.max()/vc.min(),2))
pres=df[df.id.add('.jpg').isin(tr)].breed.value_counts();print('after missing removed: min',pres.min(),'classes',len(pres),'| most affected:',(vc-pres).sort_values(ascending=False).head(3).to_dict())
