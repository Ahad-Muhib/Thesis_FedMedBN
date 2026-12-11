"""
FedMed-BN shared configuration

Single source of truth for:
  - The active dataset (medical_entity_dataset v2)
  - The 4 pre-trained models used for centralized + federated NER
  - Model-family-aware loader helpers (mT5 needs MT5ForTokenClassification)
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# ------------------------------------------------------------------
# Raw dataset (single centralized source)
# ------------------------------------------------------------------
DATASET_NAME = "medical_entity_dataset v2.xlsx"
DATASET_PATH = os.path.join(BASE_DIR, "downloaded datasets", DATASET_NAME)
TEXT_COL = "Text"
ENTITY_COL = "Medical Entity"
LABEL_COL = "Label"

# Raw xlsx label string -> canonical entity type (all-UPPERCASE)
LABEL_MAPPING = {
    "Medicine\\ Chemical Name": "MEDICINE",
    "Disease": "DISEASE",
    "Common Medical Terms": "COMMON_MEDICAL_TERMS",
    "Pharmacological Class": "PHARMACOLOGICAL_CLASS",
    "Organ": "ORGAN",
    "Hormone": "HORMONE",
}

ENTITY_TYPES = [
    "DISEASE",
    "MEDICINE",
    "ORGAN",
    "HORMONE",
    "PHARMACOLOGICAL_CLASS",
    "COMMON_MEDICAL_TERMS",
]

# ------------------------------------------------------------------
# The 4 FL models
# ------------------------------------------------------------------
MODELS = {
    "mt5": {
        "name": "mT5",
        "model_id": "google/mt5-small",
        "family": "t5",
        "max_length": 128,
        "batch_size": 8,
        "description": "Multilingual T5 (300 M)",
    },
    "banglabert": {
        "name": "BanglaBERT",
        "model_id": "csebuetnlp/banglabert",
        "family": "auto",
        "max_length": 128,
        "batch_size": 8,
        "description": "BanglaBERT ELECTRA-style (110 M, BUET CSE)",
    },
    "bangla_bert_base": {
        "name": "Bangla-BERT-Base",
        "model_id": "sagorsarker/bangla-bert-base",
        "family": "auto",
        "max_length": 128,
        "batch_size": 16,
        "description": "Bangla BERT-Base (110 M, sagorsarker)",
    },
    "mbert": {
        "name": "mBERT",
        "model_id": "bert-base-multilingual-cased",
        "family": "auto",
        "max_length": 128,
        "batch_size": 16,
        "description": "Multilingual BERT (180 M, Google)",
    },
}

ALL_MODEL_KEYS = list(MODELS.keys())


def get_model_key(name):
    """Return the internal key from a friendly name (case-insensitive)."""
    lookup = {v["name"].lower(): k for k, v in MODELS.items()}
    return lookup.get(name.lower(), name)


# ------------------------------------------------------------------
# Loader helpers (keep imports lazy so config loads fast)
# ------------------------------------------------------------------

def load_tokenizer(model_key):
    """Load the tokenizer for the given model key.

    Requires transformers < 5 (see requirements.txt): in v5 the mT5
    token-classification weights are re-keyed to `transformer.*` and no longer
    match the google/mt5-small checkpoint, so mT5 silently loads as random
    initialisation.
    """
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODELS[model_key]["model_id"])


def build_token_classification_model(model_key, num_labels, id2label, label2id):
    """Build a token-classification model with a fresh classification head."""
    info = MODELS[model_key]
    kwargs = dict(num_labels=num_labels, id2label=id2label, label2id=label2id)
    if info["family"] == "t5":
        from transformers import MT5ForTokenClassification
        return MT5ForTokenClassification.from_pretrained(info["model_id"], **kwargs)
    from transformers import AutoModelForTokenClassification
    return AutoModelForTokenClassification.from_pretrained(info["model_id"], **kwargs)


def prepare_model_for_dp(model):
    """Make a HuggingFace token-classification model usable with Opacus.

    BERT / ELECTRA look up absolute position embeddings with a `position_ids`
    tensor whose batch dimension is 1, while every other embedding lookup in the
    same layer is batched. Opacus infers the per-sample batch dimension from the
    module input, so the position-embedding gradient is captured as
    (1, n_positions, dim) instead of (batch, n_positions, dim), and
    `clip_and_accumulate` dies with:

        RuntimeError: stack expects each tensor to be equal size,
                      but got [B] at entry 0 and [1] at entry 1

    Fix: expand `position_ids` to the true batch size before the lookup. This is
    numerically identical (all samples share the same position vectors), it only
    gives Opacus the batch dimension it expects.

    T5-family models need a second fix: `relative_attention_bias` is an
    nn.Embedding queried once for the whole batch, so its per-sample gradient
    comes back as (num_buckets, num_heads, head_dim) with no batch dimension at
    all and clipping fails the same way. It is a 32 x 6 embedding, so freezing it
    for DP runs is cheap and barely affects model quality.

    Returns the same model object, mutated in place.
    """
    frozen = []
    for name, module in model.named_modules():
        if name.endswith("relative_attention_bias"):
            module.weight.requires_grad_(False)
            frozen.append(name)

    embeddings = None
    for module in model.modules():
        if hasattr(module, "position_embedding_type") and hasattr(module, "position_embeddings"):
            embeddings = module
            break
    if embeddings is None:
        return model

    state = {"batch_size": None}

    def capture_batch_size(module, args, kwargs):
        tensor = kwargs.get("input_ids")
        if tensor is None and args:
            tensor = args[0]
        if tensor is None:
            tensor = kwargs.get("inputs_embeds")
        if tensor is None and len(args) > 1:
            tensor = args[1]
        if torch_is_tensor(tensor):
            state["batch_size"] = int(tensor.shape[0])

    def expand_position_ids(module, args, kwargs):
        position_ids = kwargs.get("position_ids")
        positional = args[0] if args else None
        if position_ids is None:
            position_ids = positional
        batch_size = state["batch_size"]
        if not torch_is_tensor(position_ids) or not batch_size or batch_size < 2:
            return None
        if position_ids.shape[0] != 1:
            return None
        position_ids = position_ids.expand(batch_size, -1)
        if args:
            return (position_ids,) + tuple(args[1:]), kwargs
        return (), {**kwargs, "position_ids": position_ids}

    model.register_forward_pre_hook(capture_batch_size, with_kwargs=True)
    embeddings.position_embeddings.register_forward_pre_hook(
        expand_position_ids, with_kwargs=True)
    return model


def torch_is_tensor(value):
    """Lazy torch.is_tensor without importing torch at config load time."""
    try:
        import torch
    except ImportError:
        return False
    return torch.is_tensor(value)
