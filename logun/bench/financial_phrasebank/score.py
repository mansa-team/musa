import os

import yaml
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


CONFIG = yaml.safe_load((Path(__file__).resolve().parent.parent.parent / "config.yaml").read_text(encoding="utf-8"))


SEED = CONFIG["seed"]
CACHE_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "models"))
os.makedirs(CACHE_DIR, exist_ok=True)
os.environ["HF_HUB_CACHE"] = CACHE_DIR
os.environ["HF_HOME"] = CACHE_DIR
os.environ["HUGGINGFACE_HUB_CACHE"] = CACHE_DIR
os.environ["TRANSFORMERS_CACHE"] = CACHE_DIR

import csv
import re
import time
import torch
from sklearn.metrics import confusion_matrix as skCM
from dotenv import load_dotenv
from transformers import AutoModel, AutoTokenizer
from flashlib.applications.logistic_regression import LogisticRegression as FlashLogisticRegression

load_dotenv()

TOKEN = os.environ.get("HF_TOKEN")
DEFAULT_CSV = os.path.join(SCRIPT_DIR, "financial_phrase_bank_pt_br.csv")
N_CLASSES = 3
PROBE_C = 1.0
MAX_LEN = 256
BATCH = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEXT_COLS = ("text_pt", "text", "sentence", "frase", "sentenca", "sentença",)
LABEL_COLS = ("y", "label", "sentiment", "sentimento", "rotulo", "rótulo",)
LABEL_MAP = {
    "negativo": 0,
    "negative": 0,
    "neutro": 1,
    "neutral": 1,
    "positivo": 2,
    "positive": 2,
}
ZS_PROMPT = ("Classify the sentiment of this financial sentence as positive, neutral, or negative.\n"
             "Sentence: {text}\n"
             "Answer with one word:")
ZS_LABEL_MAP = {
    "negative": 0,
    "negativo": 0,
    "neutral": 1,
    "neutro": 1,
    "positive": 2,
    "positivo": 2,
}
ZS_PATTERN = re.compile(r"positive|positivo|neutral|neutro|negative|negativo", re.IGNORECASE)


def loadDataset(path: str) -> tuple:
    with open(path, "r", encoding="latin-1") as handle:
        rows = list(csv.DictReader(handle))

    cols = {key.lower(): key for key in rows[0].keys()}
    textCol = next(cols[key] for key in TEXT_COLS if key in cols)
    labelCol = next(cols[key] for key in LABEL_COLS if key in cols)

    texts = []
    labels = []
    for row in rows:
        label = LABEL_MAP.get(row[labelCol].strip().lower())
        if row[textCol].strip() and label is not None:
            texts.append(row[textCol])
            labels.append(label)

    return texts, labels


def loadEncoder(modelId: str, configOverrides: dict | None = None) -> tuple:
    from transformers import AutoConfig
    print(f"encode {modelId} on {DEVICE}")
    if "|" in modelId:
        baseId, adapterRepo, adapterSub = modelId.split("|")
        from peft import PeftConfig, PeftModel
        from huggingface_hub import hf_hub_download
        # peft 0.22 joins the subfolder with os.path.join (backslash on Windows), and the adapter was saved
        # by peft 0.20 with legacy 'model.<layers>...lora_[AB].weight' keys -> load locally and remap keys.
        PeftConfig.from_pretrained(adapterRepo, subfolder=adapterSub, token=TOKEN)
        weights = hf_hub_download(adapterRepo, "adapter_model.safetensors", subfolder=adapterSub, token=TOKEN)
        adapterDir = os.path.dirname(weights)
        baseRepo, baseSep, baseRev = baseId.rpartition("@")
        baseKw = {"revision": baseRev} if baseSep and "/" not in baseRev and baseRepo else {}
        baseHub = baseRepo if baseKw else baseId
        tokenizer = AutoTokenizer.from_pretrained(baseHub, token=TOKEN, **baseKw)
        base = AutoModel.from_pretrained(baseHub, token=TOKEN, **baseKw)
        model = PeftModel.from_pretrained(
            base,
            adapterDir,
            token=TOKEN,
            key_mapping={r"^model\.(layers\..*\.lora_[AB])\.weight$": r"\1.default.weight"},
        )
        model.eval()
        model.to(DEVICE)
        return model, tokenizer
    repo, sep, rev = modelId.rpartition("@")
    revKw = {"revision": rev} if sep and "/" not in rev and repo else {}
    hubId = repo if revKw else modelId
    if configOverrides:
        cfg = AutoConfig.from_pretrained(hubId, token=TOKEN, **revKw)
        for key, val in configOverrides.items():
            setattr(cfg, key, val)
        tokenizer = AutoTokenizer.from_pretrained(hubId, token=TOKEN, **revKw)
        model = AutoModel.from_pretrained(hubId, config=cfg, **revKw)
    else:
        tokenizer = AutoTokenizer.from_pretrained(hubId, token=TOKEN, **revKw)
        model = AutoModel.from_pretrained(hubId, token=TOKEN, **revKw)
    model.eval()
    model.to(DEVICE)
    return model, tokenizer


def encodeTexts(modelId: str, texts: list, configOverrides: dict | None = None) -> list:
    model, tokenizer = loadEncoder(modelId, configOverrides)
    embs = []
    total = (len(texts) + BATCH - 1) // BATCH
    step = max(total // 10, 1)
    with torch.no_grad():
        for batchIdx, start in enumerate(range(0, len(texts), BATCH)):
            batch = texts[start:start + BATCH]
            if batchIdx % step == 0:
                print(f"encode {modelId}: batch {batchIdx + 1}/{total}")
            tok = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            tok = {key: val.to(DEVICE) for key, val in tok.items()}
            hidden = model(**tok).last_hidden_state
            mask = tok["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            embs.extend(pooled.cpu().tolist())
    return embs


def measureClassifyMs(modelId: str, texts: list, sample: int = 100, configOverrides: dict | None = None) -> float:
    model, tokenizer = loadEncoder(modelId, configOverrides)
    subset = texts[:max(min(sample, len(texts)), 1)]
    durs = []
    with torch.no_grad():
        for text in subset:
            tok = tokenizer([text], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            tok = {key: val.to(DEVICE) for key, val in tok.items()}
            start = time.perf_counter()
            hidden = model(**tok).last_hidden_state
            mask = tok["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            pooled.cpu().tolist()
            durs.append((time.perf_counter() - start) * 1000)
    return round(sum(durs) / max(len(durs), 1), 2)


def binaryProba(trainFeats: torch.Tensor, trainBinary: torch.Tensor, testFeats: torch.Tensor) -> torch.Tensor:
    clf = FlashLogisticRegression(C=PROBE_C)
    clf.fit(trainFeats, trainBinary)
    return torch.as_tensor(clf.predict_proba(testFeats), device=DEVICE)[:, 1]


def macroF1(pred: torch.Tensor, gold: torch.Tensor) -> float:
    scores = []
    for cls in range(N_CLASSES):
        tp = ((pred == cls) & (gold == cls)).sum().item()
        fp = ((pred == cls) & (gold != cls)).sum().item()
        fn = ((pred != cls) & (gold == cls)).sum().item()
        denom = 2 * tp + fp + fn
        scores.append(2 * tp / denom if denom else 0.0)
    return sum(scores) / len(scores)


def confusionMatrix(pred, gold, n=3) -> list:
    def toList(x):
        t = x if torch.is_tensor(x) else torch.as_tensor(x)
        return t.detach().to("cpu").tolist()
    return skCM(toList(gold), toList(pred), labels=list(range(n))).tolist()


def scoreEmbeddings(embs: list, labels: list) -> dict:
    feats = torch.tensor(embs, device=DEVICE)
    gold = torch.tensor(labels, device=DEVICE)
    torch.manual_seed(SEED)
    mean = feats.mean(0, keepdim=True)
    std = feats.std(0, keepdim=True).clamp_min(1e-6)
    allFeats = (feats - mean) / std
    probs = torch.zeros(len(labels), N_CLASSES, device=DEVICE)
    for cls in range(N_CLASSES):
        probs[:, cls] = binaryProba(allFeats, (gold == cls).long(), allFeats)
    pred = probs.argmax(1)
    return {
        "acc": (pred == gold).float().mean().item(),
        "f1": macroF1(pred, gold),
        "confusion_matrix": confusionMatrix(pred, gold),
        "labels": ["negative", "neutral", "positive"],
    }


def scoreWithGenerate(generate, texts: list, labels: list) -> dict:
    total = len(texts)
    correct = 0
    preds = []
    unparsed = 0
    durs = []
    for idx, (text, gold) in enumerate(zip(texts, labels)):
        start = time.perf_counter()
        completion = generate(ZS_PROMPT.format(text=text))
        durs.append((time.perf_counter() - start) * 1000)
        hit = ZS_PATTERN.search(completion)
        if hit:
            pred = ZS_LABEL_MAP[hit.group(0).lower()]
        else:
            pred = -1
            unparsed += 1
        preds.append(pred if pred >= 0 else (1 - gold if gold != 1 else 0))
        if pred == gold:
            correct += 1
        done = idx + 1
        if done % 500 == 0 or done == total:
            print(f"zs {done}/{total}")
    predTensor = torch.tensor(preds, device=DEVICE)
    goldTensor = torch.tensor(labels, device=DEVICE)
    genMs = sum(durs) / max(len(durs), 1)
    # preds holds substituted values actually scored (unparsed -> 1-gold, or 0 if gold==1)
    return {
        "acc": correct / total if total else 0.0,
        "f1": macroF1(predTensor, goldTensor),
        "unparsed": unparsed,
        "latencyMs": {"genPerText": round(genMs, 2),},
        "confusion_matrix": confusionMatrix(predTensor, goldTensor),
        "labels": ["negative", "neutral", "positive"],
    }


def scoreModel(model, csvPath: str = None, mode: str = "frozen", configOverrides: dict | None = None) -> dict:
    path = csvPath or DEFAULT_CSV
    texts, labels = loadDataset(path)
    print(f"Loaded {len(texts)} labeled sentences from {path}")
    if mode == "zero-shot":
        result = scoreWithGenerate(model, texts, labels)
        return {"model": getattr(model, "__name__", "callable"), **result,}
    embs = encodeTexts(model, texts, configOverrides)
    probe = scoreEmbeddings(embs, labels)
    probe["latencyMs"] = {"classifyPerText": measureClassifyMs(model, texts, configOverrides=configOverrides),}
    return {"model": model, **probe,}
