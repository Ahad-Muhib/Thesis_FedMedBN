import json, collections, os

def load(p):
    sents, cur = [], []
    with open(p, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                if cur:
                    sents.append(cur); cur = []
            else:
                parts = line.rsplit(' ', 1)
                if len(parts) == 2:
                    cur.append(tuple(parts))
    if cur:
        sents.append(cur)
    return sents

files = ['unified_bio.txt', 'centralized_train.txt', 'centralized_test.txt',
         'client_0_train.txt', 'client_1_train.txt', 'client_2_train.txt',
         'client_0_test.txt', 'client_1_test.txt', 'client_2_test.txt']
for name in files:
    p = os.path.join('data', name)
    s = load(p)
    c = collections.Counter(t for sent in s for _, t in sent)
    ent = {k: v for k, v in c.items() if k != 'O'}
    print(f"{name}: {len(s)} sents, {sum(len(x) for x in s)} toks, entities={sum(ent.values())}")

print("\nlabel vocab:")
print(open('data/tag2id.json', encoding='utf-8').read())
print("centralized train entity distribution:")
s = load('data/centralized_train.txt')
c = collections.Counter(t for sent in s for _, t in sent)
for k, v in sorted(c.items()):
    print(f"  {k}: {v}")
