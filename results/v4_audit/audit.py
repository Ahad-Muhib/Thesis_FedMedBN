"""Read-only workbook audit. Run from the project root; no training imports."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import importlib
import json
import random
import sys

from openpyxl import load_workbook
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
old = importlib.import_module('01_preprocess_data')
out = Path(__file__).parent
def dump(name, data):
    (out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

checks = {p: digest(p) for p in (ROOT/'data').glob('*test.txt')}
folder = ROOT/'downloaded datasets'
books = [load_workbook(folder/name, read_only=True, data_only=True) for name in
         ('medical_entity_dataset v2.xlsx','medical_entity_dataset_v4_candidate.xlsx')]
groups = []
for book in books:
    rows = iter(book['medical_entity_dataset'].values)
    assert next(rows) == ('Text','Medical Entity','Label')
    grouped = defaultdict(list)
    for n,(t,e,l) in enumerate(rows,2):
        grouped[t].append((n,e,l))
    groups.append(grouped)
v2,v4 = groups
texts = sorted(v2)
allpass = [r[0] for r in list(books[1]['All passages'].values)[1:]]
assert set(allpass)==set(texts) and set(v4)<=set(texts)

issues = []
v4_proposals = {}
def issue(i, version, kind, **detail):
    issues.append(dict(id=i, version=version, kind=kind, **detail))

class Passage(list):
    pass

def parse(i, version, text, rows):
    tokens = old.tokenize_words(text)
    bases = list(map(old.base_form,tokens))
    labels = ['O']*len(tokens)
    atoms = Counter()
    stats = Counter(rows=len(rows))
    proposed = defaultdict(list)
    for row,e,l in rows:
        tag = old.LABEL_MAPPING.get(str(l).strip())
        if not e or not tag:
            issue(i,version,'missing entity or unknown label',row=row,entity=e,label=l)
            continue
        for raw in old.ENTITY_SPLIT_RE.split(e):
            raw = raw.strip()
            words = old.tokenize_words(raw)
            if not words:
                issue(i,version,'empty parsed item',row=row,entity=raw)
                continue
            atoms[raw,tag]+=1
            stats['items']+=1
            seq=list(map(old.base_form,words))
            length=len(seq)
            found=False
            exact=False
            j=0
            while j<=len(tokens)-length:
                if bases[j:j+length]!=seq:
                    j+=1
                    continue
                found=True
                exact |= tokens[j:j+length]==words
                proposed[j,j+length].append((row,tag,raw))
                for k in range(length):
                    if labels[j+k]=='O':
                        labels[j+k]=('B-' if k==0 else 'I-')+tag
                j+=length
            stats['matched']+=found
            stats['exact']+=exact
            if not found:
                issue(i,version,'unmatched',row=row,entity=raw,label=tag)
    spans=sorted(proposed)
    if version == 'v4':
        v4_proposals[i] = proposed
    for k,(a,b) in enumerate(spans):
        hits=proposed[a,b]
        if len({h[1] for h in hits})>1:
            issue(i,version,'conflicting labels at same span',span=[a,b],sources=hits)
        for c,d in spans[k+1:]:
            if c>=b: break
            issue(i,version,'overlapping spans',spans=[[a,b],[c,d]],sources=[hits,proposed[c,d]])
    for (e,t),n in atoms.items():
        if n>1: issue(i,version,'duplicate parsed annotation',entity=e,label=t,copies=n)
    for j,l in enumerate(labels):
        if l.startswith('I-') and (j==0 or labels[j-1] not in ['B-'+l[2:],l]):
            issue(i,version,'invalid BIO continuation',token=j,label=l)
    sent=Passage(zip(tokens,labels))
    sent.i=i
    return sent,atoms,stats

parsed=[[parse(i,v,t,g.get(t,[])) for i,t in enumerate(texts)] for v,g in zip(('v2','v4'),groups)]
clients=old.create_non_iid_partitions([r[0] for r in parsed[0]])
train,test=old.split_train_test(clients)
def readbio(path):
    return [[tuple(line.rsplit(' ',1)) for line in block.splitlines()] for block in path.read_text(encoding='utf-8').strip().split('\n\n')]
for label,split in [('train',train),('test',test)]:
    for c,ss in enumerate(split):
        assert ss==readbio(ROOT/'data'/f'client_{c}_{label}.txt')
    for name in ('centralized','global'):
        assert sum(split,[])==readbio(ROOT/'data'/f'{name}_{label}.txt')
client={s.i:c for c,ss in enumerate(train+test) for s in ss}
client={i:c%3 for i,c in client.items()}
hold={s.i for ss in test for s in ss}
keys=[' '.join(t.casefold() for t,_ in r[0]) for r in parsed[0]]
holdkeys={keys[i] for i in hold}
X=TfidfVectorizer(analyzer='char',ngram_range=(3,5),lowercase=False).fit_transform(keys)
G=(X@X.T).tocoo()
pairs=[(int(i),int(j),round(float(s),6)) for i,j,s in zip(G.row,G.col,G.data) if i<j and s>=.95]
G.data=(G.data>=.95).astype(float)
G=G.tocsr()
G.eliminate_zeros()
_,cluster=connected_components(G,directed=False)
holdgroups={cluster[i] for i in hold}
status={}
for i,t in enumerate(texts):
    if i in hold: status[i]='test'
    elif keys[i] in holdkeys: status[i]='exact test overlap'
    elif not parsed[1][i][2]['matched']: status[i]='no aligned V4 annotation'
    elif cluster[i] in holdgroups: status[i]='near test match for review'
    else: status[i]='train'
bycluster=defaultdict(list)
for i,s in status.items():
    if s=='train': bycluster[int(cluster[i])].append(i)
order=list(bycluster)
random.Random(42).shuffle(order)
targets=Counter(client[i] for ids in bycluster.values() for i in ids)
targets={c:round(n*.1) for c,n in targets.items()}
filled=Counter()
for g in order:
    ids=bycluster[g]
    counts=Counter(client[i] for i in ids)
    if all(filled[c]+n<=targets[c] for c,n in counts.items()):
        for i in ids: status[i]='validation'
        filled.update(counts)

changes=[]
summary={}
for name,ids in [('workbook',list(status)),('v2_usable_training_pool',[i for i in status if i not in hold and keys[i] not in holdkeys]),('paired_pool',[i for i,s in status.items() if s in ('train','validation')])]+[(s,[i for i in status if status[i]==s]) for s in sorted(set(status.values()))]:
    rec={}
    for v,pp in zip(('v2','v4_candidate'),parsed):
        counts=Counter()
        ents=Counter()
        strict=Counter()
        for i in ids:
            sent,atoms,st=pp[i]
            counts.update(st)
            for (_,t),n in atoms.items(): ents[t]+=n
            for _,l in sent:
                if l.startswith('B-'): strict[l[2:]]+=1
        rec[v]=dict(counts=counts,annotation_items=ents,bio_starts=strict)
    adds=Counter()
    removes=Counter()
    for i in ids:
        a,b=parsed[0][i][1],parsed[1][i][1]
        for (_,l),n in (a-b).items(): removes[l]+=n
        for (_,l),n in (b-a).items(): adds[l]+=n
    distinct_removed=sum(len(set(parsed[0][i][1])-set(parsed[1][i][1])) for i in ids)
    distinct_added=sum(len(set(parsed[1][i][1])-set(parsed[0][i][1])) for i in ids)
    relabeled=[]
    for i in ids:
        a,b=parsed[0][i][1],parsed[1][i][1]
        for e in {e for e,_ in a}&{e for e,_ in b}:
            before={l for w,l in a if w==e}
            after={l for w,l in b if w==e}
            if before!=after:
                relabeled.append(dict(id=i,entity=e,before=sorted(before),after=sorted(after)))
    rec.update(distinct_removed=distinct_removed,distinct_added=distinct_added,label_set_changes=relabeled,
               changed_bio_passages=sum(parsed[0][i][0]!=parsed[1][i][0] for i in ids),
               passages=len(ids),added=adds,removed=removes,client_counts=dict(Counter(client[i] for i in ids)),
               changed_passages=sum(parsed[0][i][1]!=parsed[1][i][1] for i in ids))
    summary[name]=rec
for i,t in enumerate(texts):
    a,b=parsed[0][i][1],parsed[1][i][1]
    for action,delta in [('removed',a-b),('added',b-a)]:
        for (e,l),n in delta.items(): changes.append(dict(id=i,split=status[i],action=action,entity=e,label=l,count=n))
manifest=[dict(id=i,text=t,client=client[i],split=status[i],similarity_group=int(cluster[i])) for i,t in enumerate(texts)]
review={}
for name in ('Corrections','Unresolved','Label conflicts'):
    rows=list(books[1][name].values)
    ti=rows[0].index('Text')
    ids={t:i for i,t in enumerate(texts)}
    review[name]=dict(Counter(status[ids[r[ti]]] if r[ti] in ids else 'unknown passage' for r in rows[1:]))
dump('split_manifest.json',manifest)
dump('annotation_changes.json',changes)
dump('issues.json',[dict(split=status[x['id']],**x) for x in issues])
dump('similar_passages.json',pairs)
assert all(digest(p)==h for p,h in checks.items())
dump('summary.json',dict(scopes=summary,review_sheets=review,all_passages_rows=len(allpass),test_sha256={p.name:h for p,h in checks.items()}))
for s,rec in summary.items(): print(s,rec['passages'],rec['client_counts'],rec['v2']['counts'],rec['v4_candidate']['counts'],sum(rec['added'].values()),sum(rec['removed'].values()),rec['changed_passages'])
print('review',review)
for s in ('train','validation','test'):
    print(s,summary[s]['v2' if s=='test' else 'v4_candidate']['bio_starts'])
    print(Counter(x['kind'] for x in issues if status[x['id']]==s and x['version']==('v2' if s=='test' else 'v4')))
