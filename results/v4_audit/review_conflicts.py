"""Apply passage-specific decisions after rerunning the structural audit."""
import csv
import json
import runpy
from collections import Counter
from pathlib import Path

base = Path(__file__).resolve().parent
stage = runpy.run_path(str(base/'repair_bio.py'))
source = base/'corrected'
out = base/'reviewed'
out.mkdir(exist_ok=True)
decisions = {}

def record(keys,label,reason):
    for key in keys.split():
        assert key not in decisions
        decisions[key]=(label,reason)

M='MEDICINE'
H='HORMONE'
D='DISEASE'
C='COMMON_MEDICAL_TERMS'
P='PHARMACOLOGICAL_CLASS'
A='ORGAN'
record('73:12',M,'400 mg oral dosing for a course of treatment.')
record('100:9',M,'Listed alongside oral contraceptives and other medicines in a drug allergy history.')
record('146:11 146:21',D,'Allergy is the patient condition in both the antibiotic warning and the drug history.')
record('176:2',H,'Team-directed HORMONE despite the passage describing tablets and a missed dose.')
record('219:1',H,'High levels and bodily preparation for pregnancy describe endogenous progesterone.')
record('276:11 276:12',A,'Lips and mouth are the anatomical sites where swelling occurs.')
record('282:8',D,'Ulcer is the condition whose risk is described.')
record('328:24',M,'Fexofenadine is the specific drug taken before the reported symptoms.')
record('374:3 1109:3 1220:4',P,'Antibiotic classifies the named drug in the sentence.')
record('478:1',M,'The passage explicitly names progesterone tablets.')
record('478:21',H,'Team-directed HORMONE for the ambiguous functions mention; the earlier tablet mention is a medicine.')
record('609:2 610:4',C,'Neurotransmitter describes a biological signaling role in the body.')
record('610:12',A,'Brain is the anatomical location of the nerve cells.')
record('627:5 627:18',H,'The passage discusses endogenous secretion and its biological regulation.')
record('675:0',H,'The listed physiological roles include regulation during ovulation.')
record('676:0',H,'Team-directed HORMONE for the ambiguous mention in a list of effects.')
record('678:0',M,'Long-term use together with estrogen describes treatment exposure.')
record('679:0 680:0 682:0 687:0 688:0',M,'The noun phrase explicitly names progesterone tablets.')
record('680:5',H,'The tablets mimic the progesterone naturally produced in the body.')
record('682:16',C,'Pregnancy loss is presented as an obstetric outcome to prevent.')
record('683:0 689:0',H,'The passage explicitly identifies the endogenous hormone and describes its physiological role.')
record('685:0',M,'The passage explicitly introduces a list of side effects of progesterone.')
record('700:1 700:23',M,'Prescription use and cautions about taking the treatment govern both mentions.')
record('717:0 717:29 718:17 718:35',M,'The passage identifies fexofenadine as the specific drug or active ingredient.')
record('717:2 717:37',P,'Antihistamine names the group to which fexofenadine belongs.')
record('720:0',M,'Fexofenadine is the named drug used for the listed symptoms.')
record('720:1 720:2 720:18',C,'Itching and sneezing are explicitly listed as symptoms of allergy.')
record('720:33',C,'Histamine is described as a substance produced during the allergic response, in a local signaling role.')
record('723:15',D,'Allergy is the underlying condition to which the symptoms are attributed.')
record('736:0 736:29',M,'Both mentions identify B-complex oral tablets.')
record('736:8 835:9',C,'Vitamin modifies supplement as a generic nutrient term.')
record('752:28',P,'Corticosteroids are discussed collectively as a class used over time in a passage on budesonide.')
record('830:0 831:0',C,'The opening describes a water-soluble nutrient and excretion; the later prescription mention denotes a preparation.')
record('830:52 831:51',M,'This occurrence identifies the B-complex preparation that may be prescribed for deficiency.')
record('835:0',C,'Generic nutrient term nested inside the longer B-complex preparation. The whole preparation occupies this span in flat BIO.')
record('844:15 844:14 852:2',D,'Named condition for which montelukast is prescribed or used in management.')
record('850:17',C,'Mental state is a general history heading; the passage gives anxiety and depression as specific examples.')
record('857:4 857:31',M,'Safety warnings about driving and using the preparation during breastfeeding refer to treatment.')
record('915:28',D,'Endometrial hyperplasia is the named condition targeted for prevention.')
record('915:20',M,'Progesterone modifies tablets in the treatment discussion.')
record('916:3',H,'Declining endogenous levels at menopause are discussed.')
record('916:20',M,'The second mention identifies tablets that supplement natural hormone production.')
record('967:2',M,'Missed-dose instructions identify an administered B-complex preparation.')
record('1082:1',P,'Advice applies across antihistamine products and formulations, with no individual drug named.')
record('1132:16 684:0',M,'Prescription or pre-use medical history cautions identify treatment use.')
record('1200:28',P,'Antibiotic is the class descriptor for the cefixime course.')
record('1230:0',C,'Low blood sugar occurs in a list of clinical findings alongside vomiting, without a separate diagnosis.')
record('184:8 184:12 185:8 185:13',M,'Both mentions describe a named drug being taken and its interaction with juice.')
record('364:10',P,'Antibiotics introduces a class followed by individual examples.')
record('689:4',C,'The generic word hormone describes the named progesterone, which itself is tagged HORMONE.')
record('783:0',M,'Buscopan names the tablet containing hyoscine butylbromide.')
record('819:0 819:12',C,'Both mentions describe the process of airway narrowing in asthma.')
record('845:0',M,'Montelukast is the named medicine in the storage instructions.')
record('848:17',A,'The respiratory tract is the anatomical site of inflammation; ORGAN includes anatomical system modifiers.')
record('1083:1',M,'Fexofenadine is the named medicine in a dosing and safety discussion.')

with (source/'conflicts.csv').open(encoding='utf-8-sig',newline='') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len(decisions)==85
summary={}
for split in ('train','validation'):
    ids=json.loads((source/f'{split}_ids.json').read_text())
    path=source/f'{split}.txt'
    original=stage['a']['readbio'](path)
    sentences={i:s.copy() for i,s in zip(ids,original,strict=True)}
    counts=Counter()
    expected_changes=set()
    for r in rows:
        if r['split']!=split: continue
        i,start,end=map(int,(r['passage_id'],r['start'],r['end']))
        label,reason=decisions.pop(f'{i}:{start}')
        sent=sentences[i]
        assert r['entity']==' '.join(t for t,_ in sent[start:end])
        r.update(reviewed_label=label,reason=reason,decision='resolved' if label else 'team decision')
        counts[r['decision']]+=1
        if r['status']=='suppressed by overlap':
            assert label in {x[1] for x in json.loads(r['sources'])}
            counts['resolved nested spans']+=1
            continue
        if label:
            assert label in {x[1] for x in json.loads(r['sources'])}
            for j in range(start,end):
                prefix='B-' if j==start else 'I-'
                token,old=sent[j]
                assert old==prefix+r['provisional_label']
                sent[j]=(token,prefix+label)
                if old!=prefix+label: expected_changes.add((i,j))
            counts['relabeled occurrences']+=label!=r['provisional_label']
    target=out/path.name
    target.write_text(''.join(''.join(f'{t} {l}\n' for t,l in sentences[i])+'\n' for i in ids),encoding='utf-8')
    reread=stage['a']['readbio'](target)
    actual_changes=set()
    for i,before,after in zip(ids,original,reread,strict=True):
        assert [t for t,l in before]==[t for t,l in after]
        assert not stage['audit_tags']([l for t,l in after])[1]
        actual_changes.update((i,j) for j,(a,b) in enumerate(zip(before,after)) if a!=b)
    assert actual_changes==expected_changes
    summary[split]=dict(counts,passages=len(ids),invalid_bio=0,changed_tokens=len(actual_changes))
    (out/f'{split}_ids.json').write_bytes((source/f'{split}_ids.json').read_bytes())
assert not decisions
for filename,subset in [('all_decisions.csv',rows),('team_decisions.csv',[r for r in rows if not r['reviewed_label']])]:
    with (out/filename).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(subset)
assert {p.name:stage['a']['digest'](p) for p in stage['a']['checks']}==stage['frozen']
summary.update(test_passages=249,test_sha256=stage['frozen'],manifest_sha256=stage['report']['manifest_sha256'])
(out/'audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary))
