"""Общий парный бенчмарк на координатах исходного прогона A."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import openslide
import timm
import torch
from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url
from huggingface_hub.errors import GatedRepoError
from toad_binary import DATA, selected
from toad_patch_benchmark import evaluate, load_bags

MODELS = {"UNI2-h":"MahmoodLab/UNI2-h", "Virchow2":"paige-ai/Virchow2"}


def transformer(name, revision):
    options = dict(mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
    if name == "UNI2-h":
        options.update(img_size=224, patch_size=14, depth=24, num_heads=24,
                       init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667*2,
                       num_classes=0, no_embed_class=True, reg_tokens=8, dynamic_img_size=True)
    net = timm.create_model(f"hf-hub:{MODELS[name]}@{revision}", pretrained=True, **options)
    cfg = timm.data.resolve_model_data_config(net)
    return net.eval(), timm.data.create_transform(**cfg, is_training=False)


def extract(name, revision, refs, args):
    net, transform = transformer(name, revision)
    net.to(args.device)
    bags = {}
    with torch.inference_mode():
        for sid, ref in refs.items():
            chunks = []
            with openslide.OpenSlide(str(args.slides/(sid+".svs"))) as slide:
                for start in range(0,len(ref["coords"]),args.batch):
                    coords = ref["coords"][start:start+args.batch]
                    # Все энкодеры получают участки одной ткани в одной системе координат.
                    images = [transform(slide.read_region(xy,0,ref["patch_level0"]).convert("RGB"))
                              for xy in coords]
                    out = net(torch.stack(images).to(args.device))
                    if name == "Virchow2":
                        # Пропускаем четыре регистровых токена после CLS.
                        out = torch.cat((out[:,0],out[:,5:].mean(dim=1)),dim=1)
                    chunks.append(out.cpu())
            bag = torch.cat(chunks)
            if bag.shape != (len(ref["coords"]),{"Virchow2":2560,"UNI2-h":1536}[name]) or not bag.isfinite().all():
                raise ValueError(f"Ошибка признаков: {name}, {sid}")
            bags[sid] = bag
    return bags


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--device",default="cpu")
    cli.add_argument("--batch",type=int,default=4)
    args = cli.parse_args()
    args.manifest = Path("review.csv")
    args.csv = DATA/"TCIA Biobank Pathology Portal.csv"
    args.slides = DATA/"PKG - Biobank_CMB-GEC_v7"/"CMB-GEC"
    args.seed, args.epochs, args.lr = 42,20,.0003
    if args.batch < 1:
        cli.error("--batch должен быть положительным")
    args.out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(4)
    rows = selected(args)
    bags, refs, encoder = load_bags(Path("features"),rows,256)
    pairs = list(product(*[sorted({r["patient_id"] for r in rows if r["label"]==label})
                           for label in ("1","0")]))
    if set(pid for pid,_ in pairs) & set(pid for _,pid in pairs):
        raise ValueError("Разные метки одного пациента")
    if min(len({p[i] for p in pairs}) for i in (0,1))<2:
        raise ValueError("Недостаточно пациентов")
    reference = json.loads(Path("patch_benchmark/paired_comparison.json").read_text())
    records = []
    for name in ["ResNet-50",*MODELS]:
        row = dict(model=name,status="completed",pairs=len(pairs),credits=None,pairwise_auc=None,
                   patches=sum(len(v["coords"]) for v in refs.values()),seconds=None,revision=encoder)
        start = perf_counter()
        try:
            if name in MODELS:
                repo = MODELS[name]
                revision = HfApi().model_info(repo).sha
                row["revision"] = revision
                filename = "pytorch_model.bin" if name=="UNI2-h" else "model.safetensors"
                get_hf_file_metadata(hf_hub_url(repo,filename,revision=revision))
                bags = extract(name,revision,refs,args)
            result = evaluate(rows,bags,pairs,args)
            if name=="ResNet-50":
                old = {(p["positive"],p["negative"]):p["credit"] for p in reference["A"]["pairs"]}
                assert old == {(p["positive"],p["negative"]):p["credit"] for p in result["pairs"]}
            (args.out/(name+".json")).write_text(json.dumps(result,indent=2,allow_nan=False))
            row.update(credits=result["credits"],pairwise_auc=result["pairwise_auc"],
                       seconds=round(perf_counter()-start,1))
        except GatedRepoError:
            row.update(status="gated_access_required",pairs=0,patches=0)
        records.append(row)
        with (args.out/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=row)
            writer.writeheader()
            writer.writerows(records)
        print(name,row["status"],row["credits"],flush=True)


if __name__=="__main__":
    main()
