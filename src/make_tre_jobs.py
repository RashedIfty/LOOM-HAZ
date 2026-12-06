"""Job lists for the BADAS-Open reproduction and time-rescaling (TRE) runs on Nexar (official test protocol)."""
import json

COMMON = dict(data="/kaggle/input", protocol="nexar_full", head="badas", pool="full", train_blocks=24,
              lr_bb=1e-5, lr_head=1e-4, wd=1e-4, cosine=True, clip_norm=5.0, aug=True, no_ckpt=True, td=0,
              epochs=2, per_epoch=8000, bs=8, h_b=1.5, tta_speeds="1,1.5,2")
CFG = {
    "badas":     dict(method="b1_probe"),                                         # A: BADAS-Open reproduction
    "bhaz":      dict(method="loomhaz"),                                          # B: + survival head
    "bhaz_spd":  dict(method="loomhaz", speeds="1,1.5,2", speed_p=0.5),           # C: + speed-transported labels
    "tre":       dict(method="loomhaz", speeds="1,1.5,2", eqv=1.0),               # D: + scale-invariance pairs
    "tre_w5":    dict(method="loomhaz", speeds="1,1.5,2", eqv=5.0),               # D, stronger consistency
    "badas_spd": dict(method="b1_probe", speeds="1,1.5,2", speed_p=0.5),          # E: BCE + speed-transported labels
}


def job(cfg, seed, hours=4.0):
    run = f"ft_nexar_full_{cfg}_s{seed}"
    return {"name": run, "script": "finetune.py", "hours": hours, "args": COMMON | CFG[cfg] | {"seed": seed, "run": run}}


PLAN = {
    "tre_a1": {"gpu0": [("badas", 0), ("badas", 1)], "gpu1": [("tre", 0), ("tre", 1)]},
    "tre_a3": {"gpu0": [("bhaz", 0), ("bhaz_spd", 0)], "gpu1": [("tre_w5", 0), ("badas_spd", 0)]},
    "tre_a4": {"gpu0": [("badas", 2), ("bhaz", 1)], "gpu1": [("tre", 2), ("bhaz_spd", 1)]},
}
for name, lanes in (PLAN.items() if len(__import__("sys").argv) < 2 else []):
    js = {"session_hours": 8.6, "resume_glob": "runs/**", "pip": ["av"]}
    js |= {lane: [job(c, s) for c, s in runs] for lane, runs in lanes.items()}
    json.dump(js, open(f"jobs/{name}.json", "w"), indent=1)
    print(name, {k: [j["name"] for j in v] for k, v in js.items() if k.startswith("gpu")})
# additional seeds: jobs/tre_a3b.json = badas s3 | tre s3

# ---- round 2: additional seeds and the multi-horizon BCE head.
# E = BCE with playback-speed augmentation and time-rescaled labels.
CFG |= {
    "badas_spd12": dict(method="b1_probe", speeds="1,2", speed_p=0.5),          # ablation: speeds {1, 2} only
    "top":         dict(method="b3_top"),                                       # second head: TOP multi-horizon BCE
    "top_spd":     dict(method="b3_top", speeds="1,1.5,2", speed_p=0.5),        # + speed labels (equivariant averaging)
}
DAD = dict(protocol="dad", epochs=2, per_epoch=8000)


def dad_job(cfg, seed, set_name, hours=5.0):
    run = f"ft_dad_{cfg}_s{seed}"
    return {"name": run, "script": "finetune.py", "hours": hours,
            "args": COMMON | DAD | CFG[cfg] | {"set_name": set_name, "seed": seed, "run": run}}


PLAN2 = {
    "tre_a2a": (4.7, {"gpu0": [job("badas_spd", 1)], "gpu1": [job("badas_spd", 2)]}),
    "tre_a2b": (4.7, {"gpu0": [job("top", 0)], "gpu1": [job("top_spd", 0)]}),
    "tre_a1b": (4.7, {"gpu0": [job("badas_spd", 3)], "gpu1": [job("badas_spd12", 0)]}),
    "tre_a4b": (5.7, {"gpu0": [dad_job("badas", 0, "dad")], "gpu1": [dad_job("badas_spd", 0, "dad")]}),
    "tre_a3c": (5.7, {"gpu0": [dad_job("badas", 1, "dad_f")], "gpu1": [dad_job("badas_spd", 1, "dad_f")]}),
}
if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "round2":
    for name, (sh, lanes) in PLAN2.items():
        js = {"session_hours": sh, "resume_glob": "runs/**", "pip": ["av"]} | lanes
        json.dump(js, open(f"jobs/{name}.json", "w"), indent=1)
        print(name, {k: [j["name"] for j in v] for k, v in lanes.items()})

# ---- round 3: control experiments for playback-speed augmentation.
# Controls for time-rescaled labels:
CFG |= {
    "badas_notr": dict(method="b1_probe", speeds="1,1.5,2", speed_p=0.5, no_transport=True),  # speed augmentation, labels left at real time
    "badas_str2": dict(method="b1_probe", speeds="2", speed_p=1.0, no_transport=True),        # stride-2 baseline (3.1 s context), scored at s = 2
}
PLAN3 = {
    "tre_a1c": (4.7, {"gpu0": [job("badas_notr", 0)], "gpu1": [job("badas_str2", 0)]}),
    "tre_a1d": (4.7, {"gpu0": [job("badas_notr", 1)], "gpu1": [job("badas_spd12", 1)]}),
    "tre_a3d": (4.7, {"gpu0": [job("badas_spd12", 2)], "gpu1": [job("badas_str2", 1)]}),
    "tre_a4c": (4.7, {"gpu0": [job("badas_notr", 2)], "gpu1": [job("badas_spd12", 3)]}),
}
if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "round3":
    for name, (sh, lanes) in PLAN3.items():
        js = {"session_hours": sh, "resume_glob": "runs/**", "pip": ["av"]} | lanes
        json.dump(js, open(f"jobs/{name}.json", "w"), indent=1)
        print(name, {k: [j["name"] for j in v] for k, v in lanes.items()})

# horizon control: at s = 2 the transported model predicts "event within 3 s of real time"; is a 3 s BCE label enough?
CFG |= {"badas_h3": dict(method="b1_probe", h_b=3.0)}
PLAN3b = {"tre_a4d": (4.7, {"gpu0": [job("badas_h3", 0)], "gpu1": [job("badas_h3", 1)]})}
if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "round3b":
    for name, (sh, lanes) in PLAN3b.items():
        js = {"session_hours": sh, "resume_glob": "runs/**", "pip": ["av"]} | lanes
        json.dump(js, open(f"jobs/{name}.json", "w"), indent=1)
        print(name, {k: [j["name"] for j in v] for k, v in lanes.items()})

# ---- round 4: additional seeds of the multi-horizon BCE head.

PLAN4 = {"tre_a2c": (4.7, {"gpu0": [job("top", 1)], "gpu1": [job("top", 2)]})}
if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "round4":
    for name, (sh, lanes) in PLAN4.items():
        js = {"session_hours": sh, "resume_glob": "runs/**", "pip": ["av"]} | lanes
        json.dump(js, open(f"jobs/{name}.json", "w"), indent=1)
        print(name, {k: [j["name"] for j in v] for k, v in lanes.items()})
