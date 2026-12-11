"""Re-run the workbook audit, flatten V4 development spans, and verify saved BIO."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import runpy

base = Path(__file__).resolve().parent
out = base / 'corrected'
out.mkdir(exist_ok=True)
frozen = json.loads((base/'summary.json').read_text(encoding='utf-8'))['test_sha256']
manifest_bytes = (base/'split_manifest.json').read_bytes()
a = runpy.run_path(str(base/'audit.py'))
assert manifest_bytes == (base/'split_manifest.json').read_bytes()
manifest = json.loads(manifest_bytes)
assert sum(r['split']=='test' for r in manifest)==249
def audit_tags(tags):
    spans = []
    invalid = []
    for j,tag in enumerate(tags):
        if tag.startswith('B-'):
            spans.append([j,j+1,tag[2:]])
        elif tag.startswith('I-'):
            if not j or tags[j-1] not in ('B-'+tag[2:],tag):
                invalid.append(j)
            elif spans and spans[-1][1]==j and spans[-1][2]==tag[2:]:
                spans[-1][1] = j+1
        else:
            assert tag=='O'
    return spans,invalid

def csv_file(name,fields,rows):
    with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

conflicts=[]
overlaps=[]
summary={}
for split in ('train','validation'):
    saved=[]
    selected_spans=[]
    counts=Counter()
    ids=[]
    for rec in manifest:
        if rec['split']!=split:
            continue
        i=rec['id']
        ids.append(i)
        sent=a['parsed'][1][i][0]
        tokens,prior=zip(*sent)
        props=a['v4_proposals'][i]
        tags=['O']*len(sent)
        chosen=[]
        for start,end in sorted(props,key=lambda p:(p[0]-p[1],p[0],p[1])):
            hits=sorted(props[start,end])
            label=hits[0][1]
            blocked=[s for s in chosen if start<s[1] and s[0]<end]
            info=dict(split=split,passage_id=i,start=start,end=end,entity=' '.join(tokens[start:end]),
                      sources=json.dumps(hits,ensure_ascii=False),passage=rec['text'])
            if len({h[1] for h in hits})>1:
                conflicts.append(dict(**info,provisional_label='' if blocked else label,
                                      status='suppressed by overlap' if blocked else 'provisional',reviewed_label=''))
            if blocked:
                overlaps.append(dict(**info,kept_spans=json.dumps(blocked,ensure_ascii=False)))
                continue
            chosen.append([start,end,label])
            tags[start:end]=['B-'+label]+['I-'+label]*(end-start-1)
        counts['passages']+=1
        counts['invalid_before']+=len(audit_tags(prior)[1])
        counts['changed_tags']+=sum(x!=y for x,y in zip(prior,tags))
        counts['changed_passages']+=tuple(tags)!=prior
        counts['accepted_spans']+=len(chosen)
        selected_spans.append(sorted(chosen))
        saved.append(list(zip(tokens,tags)))
    path=out/f'{split}.txt'
    path.write_text(''.join(''.join(f'{t} {l}\n' for t,l in sent)+'\n' for sent in saved),encoding='utf-8')
    reread=a['readbio'](path)
    assert reread==saved
    counts['invalid_after']=0
    for sent,expected in zip(reread,selected_spans):
        decoded,bad=audit_tags([l for _,l in sent])
        counts['invalid_after']+=len(bad)
        assert not bad and decoded==expected
    counts['conflict_occurrences']=sum(r['split']==split for r in conflicts)
    counts['suppressed_spans']=sum(r['split']==split for r in overlaps)
    summary[split]=dict(counts)
    (out/f'{split}_ids.json').write_text(json.dumps(ids),encoding='utf-8')

fields=['split','passage_id','start','end','entity','sources','passage']
csv_file('conflicts.csv',fields+['provisional_label','status','reviewed_label'],conflicts)
csv_file('overlaps.csv',fields+['kept_spans'],overlaps)
# Retain source-level flags even where token matching or span selection failed.
by_text={r['text']:r for r in manifest}
source_flags=[]
for row,(t,e,labels) in enumerate(list(a['books'][1]['Label conflicts'].values)[1:],2):
    rec=by_text[t]
    if rec['split'] in ('train','validation'):
        source_flags.append(dict(split=rec['split'],passage_id=rec['id'],sheet_row=row,
                                 entity=e,competing_labels=labels,passage=t))
csv_file('workbook_conflicts.csv',['split','passage_id','sheet_row','entity','competing_labels','passage'],source_flags)
assert {p.name:a['digest'](p) for p in a['checks']}==frozen
report=dict(splits=summary,test_passages=249,test_sha256=frozen,
            manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
            source_conflict_rows=len(source_flags))
(out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report))
