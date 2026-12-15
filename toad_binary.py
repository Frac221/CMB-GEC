"""Бинарная адаптация TOAD: реестр, признаки, обучение и проверка по пациентам."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import openslide
import torch
from PIL import Image
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.transforms import ToTensor, Normalize, Compose

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESNET = ROOT / "weights" / "resnet50-0676ba61.pth"
SITES = {"LIVER", "CERVICAL LYMPH NODE", "LUNG", "PANCREAS", "THYROID GLAND"}
LABEL = {"Esophageal Carcinoma": 1, "Gastric Carcinoma": 0,
         "Adenocarcinoma of the Gastroesophageal Junction": 0}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def registry(a):
    # В реестре остаются все образцы: эксперт может подтвердить и нетипичную локализацию.
    rows = []
    for r in read_csv(a.csv):
        if r["TCIA_Collection"] != "CMB-GEC":
            raise ValueError("Ожидалась коллекция CMB-GEC")
        rows.append(dict(slide_id=r["pub_subspec_id"], patient_id=r["pub_id"],
                         source_site=r["Source_Site"], primary=r["Primary_Diagnosis"],
                         pathology=r["Pathology_Diagnosis"], acceptable=r["Tumor_Segment_Acceptable"],
                         candidate=int(r["Source_Site"] in SITES and r["Tumor_Segment_Acceptable"]=="Y"),
                         label=LABEL.get(r["Primary_Diagnosis"], ""), confirmed="pending"))
    with a.manifest.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} строк, кандидатов: {sum(r['candidate'] for r in rows)}")


def selected(a):
    source = {r["pub_subspec_id"]:r for r in read_csv(a.csv) if r["TCIA_Collection"]=="CMB-GEC"}
    rows = []
    seen = set()
    for r in read_csv(a.manifest):
        sid = r["slide_id"]
        if sid in seen or sid not in source or Path(sid).name != sid or r["patient_id"] != source[sid]["pub_id"]:
            raise ValueError(f"Ошибка идентификаторов: {sid}")
        seen.add(sid)
        if r["confirmed"].strip().lower() == "yes":
            if r["label"] not in ("0","1"):
                raise ValueError(f"Проверьте метку {sid}")
            rows.append(r)
    if not rows:
        raise ValueError("В реестре пока нет подтверждённых строк (confirmed=yes)")
    return rows


def extract(a, rows):
    # Слой layer3 даёт 1024 признака. Комплект весов загружается один раз.
    base = resnet50(weights=None if a.encoder else ResNet50_Weights.IMAGENET1K_V1)
    if a.encoder:
        base.load_state_dict(torch.load(a.encoder, weights_only=True,map_location="cpu"))
    net = nn.Sequential(*list(base.children())[:-3], nn.AdaptiveAvgPool2d(1)).to(a.device).eval()
    transform = Compose([ToTensor(),Normalize([.485,.456,.406],[.229,.224,.225])])
    encoder_id = hashlib.sha256(b"".join(v.cpu().numpy().tobytes() for v in net.state_dict().values())).hexdigest()
    a.features.mkdir(exist_ok=True,parents=True)
    for r in rows:
        sid = r["slide_id"]
        dest = a.features / (sid+".pt")
        with openslide.OpenSlide(str(a.slides/(sid+".svs"))) as slide, torch.inference_mode():
            # Сетка в физических единицах: 256 пикселей при 0.5 мкм/пиксель.
            w,h = slide.dimensions
            dx,dy = [max(1,round(128/float(slide.properties["openslide.mpp-"+k]))) for k in ("x","y")]
            thumb = np.asarray(slide.get_thumbnail((1024,1024)).convert("RGB"), dtype=int)
            mask = (np.ptp(thumb,axis=2)>18) & (thumb.mean(2)<225)
            coords = [(x,y) for y in range(0,h-dy+1,dy) for x in range(0,w-dx+1,dx)
                      if mask[int((y+dy/2)*mask.shape[0]/h), int((x+dx/2)*mask.shape[1]/w)]]
            if not coords:
                raise ValueError(f"Нет ткани: {sid}")
            # Сохраняем координаты для воспроизведения и сравнения моделей.
            coords = [coords[i] for i in np.linspace(0,len(coords)-1,min(len(coords),a.tiles),dtype=int)]
            parts = []
            for start in range(0,len(coords),16):
                batch = []
                for xy in coords[start:start+16]:
                    tile = slide.read_region(xy,0,(dx,dy)).convert("RGB")
                    batch.append(transform(tile.resize((256,256),Image.Resampling.BILINEAR)))
                parts.append(net(torch.stack(batch).to(a.device)).flatten(1).cpu())
            tmp = dest.with_suffix(".partial")
            torch.save(dict(slide=sid,features=torch.cat(parts),coords=coords,patch_level0=(dx,dy),
                            encoder=encoder_id,tile_limit=a.tiles),tmp)
            tmp.replace(dest)
            print(sid,len(coords),flush=True)


class BinaryTOAD(nn.Module):
    """Однозадачная версия: внимание к фрагментам и один логит для стекла."""
    def __init__(self, feature_dim=1024):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(feature_dim,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU())
        self.tanh = nn.Linear(128,64)
        self.gate = nn.Linear(128,64)
        self.score = nn.Linear(64,1)
        self.output = nn.Linear(128,1)

    def forward(self,bag):
        h = self.project(bag)
        attention = self.score(self.tanh(h).tanh()*self.gate(h).sigmoid()).softmax(dim=0)
        return self.output((attention*h).sum(dim=0)).squeeze()


def fit(rows,bags,a):
    # Каждый запуск, в том числе каждый блок проверки, получает новые веса.
    torch.manual_seed(a.seed)
    model = BinaryTOAD(bags[rows[0]["slide_id"]].shape[1]).to(a.device)
    opt = torch.optim.AdamW(model.parameters(),lr=a.lr)
    counts = Counter(r["patient_id"] for r in rows)
    # Усредняем вклад внутри пациента, чтобы повторные слайды не повышали его вес.
    for epoch in range(a.epochs):
        opt.zero_grad()
        for r in rows:
            logit = model(bags[r["slide_id"]].to(a.device))
            target = logit.new_tensor(float(r["label"]))
            loss = nn.functional.binary_cross_entropy_with_logits(logit,target)
            (loss/(len(counts)*counts[r["patient_id"]])).backward()
        opt.step()
    return model.eval()


def run(a):
    if a.mode=="registry":
        return registry(a)
    rows = selected(a)
    if a.mode=="extract":
        return extract(a,rows)
    bags, settings, patients = {},set(),{}
    for r in rows:
        sid,pid = r["slide_id"],r["patient_id"]
        data = torch.load(a.features/(sid+".pt"),weights_only=True,map_location="cpu")
        bag = data["features"]
        if data["slide"]!=sid or bag.ndim!=2 or bag.shape[1]!=1024 or not len(bag) or not bag.isfinite().all():
            raise ValueError(f"Некорректные признаки {sid}")
        settings.add((data["encoder"],data["tile_limit"]))
        bags[sid] = bag
        if patients.setdefault(pid,r["label"])!=r["label"]:
            raise ValueError(f"Разные метки пациента {pid}")
    counts = Counter(patients.values())
    minimum = 2 if a.mode=="validate" else 1
    if len(settings)!=1 or min(counts["0"],counts["1"])<minimum:
        raise ValueError(f"Проверьте единообразие признаков и число пациентов по классам: {counts}")
    config = dict(epochs=a.epochs,lr=a.lr,seed=a.seed,encoder_and_tile_limit=settings.pop())
    if a.mode=="train":
        model = fit(rows,bags,a)
        with a.checkpoint.open("xb") as stream:
            torch.save(dict(model="BinaryTOAD-v1",state_dict=model.state_dict(),config=config,
                            training_rows=[(r["patient_id"],r["slide_id"],r["label"]) for r in rows]),stream)
        return
    # Пациент целиком исключается до обучения. Итоговый чекпойнт здесь не используется.
    from sklearn.metrics import roc_auc_score, confusion_matrix
    predictions = []
    for pid,label in sorted(patients.items()):
        train = [r for r in rows if r["patient_id"]!=pid]
        model = fit(train,bags,a)
        with torch.inference_mode():
            scores = {r["slide_id"]:model(bags[r["slide_id"]].to(a.device)).sigmoid().item()
                      for r in rows if r["patient_id"]==pid}
        predictions.append(dict(patient=pid,label=int(label),score=mean(scores.values()),
                                slides=scores,train_patients=sorted({r["patient_id"] for r in train})))
    y = [r["label"] for r in predictions]
    p = [r["score"] for r in predictions]
    report = dict(config=config,folds=predictions,patient_auc=roc_auc_score(y,p),
                  threshold=.5, confusion_true_by_predicted_0_1=confusion_matrix(y,np.array(p)>=.5,labels=[0,1]).tolist())
    with a.report.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=["registry","extract","train","validate"])
    for name,default in dict(csv=DATA/"TCIA Biobank Pathology Portal.csv",
                             slides=DATA/"PKG - Biobank_CMB-GEC_v7"/"CMB-GEC",
                             manifest="review.csv",features="features",checkpoint="toad_binary.pt",
                             report="patient_validation.json",encoder=RESNET).items():
        cli.add_argument("--"+name,type=Path,default=Path(default) if default else None)
    cli.add_argument("--device",default="cpu")
    cli.add_argument("--epochs",type=int,default=20)
    cli.add_argument("--lr",type=float,default=.0003)
    cli.add_argument("--tiles",type=int,default=256)
    cli.add_argument("--seed",type=int,default=42)
    args = cli.parse_args()
    if min(args.epochs,args.lr,args.tiles)<=0:
        cli.error("epochs, lr и tiles должны быть положительными")
    run(args)

