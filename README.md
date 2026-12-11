# FedMed-BN experiment source

This snapshot contains the V2 Bangla medical entity recognition experiments and the V4 annotation audit for three simulated clients. The four models are BanglaBERT, Bangla-BERT-Base, mBERT and mT5.

## Inputs and entry points

Install the Python dependencies from requirements.txt in a suitable environment. Supply your own authorized copy of `downloaded datasets/medical_entity_dataset v2.xlsx`. Running `01_preprocess_data.py` generates the BIO data files. The pretrained model weights must also be available. The local defence launcher expects the original ROCm environment and cached weights.

The fixed-schedule experiment runner is `run_experiments.py`. Its defence settings are in `run_defence.ps1`. The numbered notebooks document the notebook workflow. The optional Colab notebook expects a separately supplied bundle. The dictionary baseline and report scripts evaluate or summarize local experiment outputs.

The V4 audit scripts live in `results/v4_audit/` because their relative paths are part of the original project layout. They require the V2 data files and the additional workbook `downloaded datasets/medical_entity_dataset_v4_candidate.xlsx`. The V4 work in this snapshot covers annotation review. Model training uses the V2 pipeline.
