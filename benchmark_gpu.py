import time, json, sys, os
import torch
sys.path.insert(0, os.getcwd())
from config import load_tokenizer, build_token_classification_model, prepare_model_for_dp

tag2id = json.load(open('data/tag2id.json', encoding='utf-8'))
id2tag = {int(k): v for k, v in json.load(open('data/id2tag.json', encoding='utf-8')).items()}
dev = torch.device('cuda')
print('device:', torch.cuda.get_device_name(0), '| VRAM GB:',
      round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

def make_batch(n, L=128):
    ids = torch.randint(0, 1000, (n, L))
    mask = torch.ones(n, L, dtype=torch.long)
    labels = torch.full((n, L), -100, dtype=torch.long)
    labels[:, :20] = torch.randint(0, len(tag2id), (n, 20))
    return ids, mask, labels

model = build_token_classification_model('banglabert', len(tag2id), id2tag, tag2id).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
model.train()
for _ in range(2):
    a, b, c = (x.to(dev) for x in make_batch(8))
    out = model(input_ids=a, attention_mask=b, labels=c)
    out.loss.backward(); opt.step(); opt.zero_grad()
torch.cuda.synchronize()
t0 = time.time()
for _ in range(5):
    a, b, c = (x.to(dev) for x in make_batch(8))
    out = model(input_ids=a, attention_mask=b, labels=c)
    out.loss.backward(); opt.step(); opt.zero_grad()
torch.cuda.synchronize()
print(f'plain train step (batch 8, seq 128): {(time.time()-t0)/5:.4f}s')
print('max VRAM GB (plain):', round(torch.cuda.max_memory_allocated()/1e9, 2))

# Opacus check
from opacus import PrivacyEngine
from torch.utils.data import TensorDataset, DataLoader
m2 = build_token_classification_model('banglabert', len(tag2id), id2tag, tag2id).to(dev)
m2.train()
prepare_model_for_dp(m2)
o2 = torch.optim.AdamW([p for p in m2.parameters() if p.requires_grad], lr=2e-5)
ids, mask, labels = make_batch(8)
loader = DataLoader(TensorDataset(ids, mask, labels), batch_size=8)
eng = PrivacyEngine()
pm, po, pl = eng.make_private(module=m2, optimizer=o2, data_loader=loader,
                              noise_multiplier=1.1, max_grad_norm=1.0)
t0 = time.time()
for batch in pl:
    a, b, c = (x.to(dev) for x in batch)
    out = pm(input_ids=a, attention_mask=b, labels=c)
    out.loss.backward(); po.step(); po.zero_grad()
torch.cuda.synchronize()
print(f'DP train step (batch 8, seq 128): {time.time()-t0:.4f}s')
print('epsilon:', eng.get_epsilon(delta=1e-5))
print('max VRAM GB (DP):', round(torch.cuda.max_memory_allocated()/1e9, 2))
