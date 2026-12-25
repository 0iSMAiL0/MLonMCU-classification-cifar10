"""
campaign.py - the experiment campaign (single source of truth).

Each entry is a config consumed by run_experiment.run(). Phases:
  A  baselines & methodology
  B  technique ablations (change ONE thing vs the A1 reference) -> isolates effect
  C  capacity / architecture search within the MAX78000 weight budget
  E  Coral-only larger model (depthwise-separable; NOT MAX78000-legal)
Quantization (INT8 PTQ) is measured for every model by the runner.
Knowledge distillation and pruning have their own scripts (distill.py, prune.py).

Screening epochs are modest on purpose; finalists get re-run longer.
"""

SCREEN = 35          # epochs for screening runs
FINAL  = 200         # epochs for finalist re-runs (run 2)


def vgg(name, phase, *, epochs=SCREEN, notes="", augment=True,
        optimizer="adam", lr=1e-3, lr_schedule="cosine", weight_bits=8, **arch):
    arch.setdefault("name", name)
    arch.setdefault("widths", [32, 64, 128])
    arch.setdefault("blocks", 1)
    arch.setdefault("head", "gap")
    return {"name": name, "family": "vgg", "phase": phase, "epochs": epochs,
            "notes": notes, "augment": augment, "optimizer": optimizer,
            "lr": lr, "lr_schedule": lr_schedule, "weight_bits": weight_bits,
            "arch": arch}


EXPERIMENTS = [
    # ---------------- Phase A: baselines ----------------
    {"name": "A0_baseline_orig", "family": "baseline", "phase": "A", "epochs": SCREEN,
     "augment": True, "notes": "user's original arch (aug removed from graph); "
                               "Flatten->Dense(128) has 4096 inputs => FAILS MAX78000 FC<=1024"},
    vgg("A1_vgg_ref", "A", widths=[32, 64, 128], blocks=1, head="gap",
        use_bn=True, dropout=0.2,
        notes="REFERENCE common-model candidate: 3 VGG stages, BN, GAP head, light dropout, augmentation"),

    # ---------------- Phase B: ablations (one change vs A1) ----------------
    vgg("B1_no_bn", "B", widths=[32, 64, 128], use_bn=False, dropout=0.2,
        notes="ablate BatchNorm"),
    vgg("B2_no_aug", "B", widths=[32, 64, 128], use_bn=True, dropout=0.2, augment=False,
        notes="ablate data augmentation"),
    vgg("B3_no_dropout", "B", widths=[32, 64, 128], use_bn=True, dropout=0.0,
        notes="ablate dropout"),
    vgg("B4_l2", "B", widths=[32, 64, 128], use_bn=True, dropout=0.2, l2=1e-4,
        notes="+ L2 weight decay 1e-4"),
    vgg("B5_l1", "B", widths=[32, 64, 128], use_bn=True, dropout=0.2, l1=1e-5,
        notes="+ L1 sparsity 1e-5 (relates to pruning)"),
    vgg("B6_sgd", "B", widths=[32, 64, 128], use_bn=True, dropout=0.2,
        optimizer="sgd", lr=0.1, notes="SGD+momentum+cosine vs Adam"),
    vgg("B7_avgpool", "B", widths=[32, 64, 128], use_bn=True, dropout=0.2, pool="avg",
        notes="average pooling vs max pooling"),

    # ---------------- Phase C: capacity / architecture ----------------
    vgg("C1_wider", "C", widths=[64, 128, 256], blocks=1, use_bn=True, dropout=0.2,
        notes="wider stages"),
    vgg("C2_deeper", "C", widths=[32, 64, 128], blocks=2, use_bn=True, dropout=0.3,
        notes="2 conv layers per stage (deeper)"),
    vgg("C3_big", "C", widths=[64, 128, 256], blocks=2, use_bn=True, dropout=0.3,
        notes="wide+deep, approaches MAX78000 weight budget"),
    vgg("C4_flatten_ok", "C", widths=[32, 64, 64], head="flatten", use_bn=True, dropout=0.3,
        notes="flatten head: 4x4x64=1024 inputs => exactly MAX78000-legal"),
    vgg("C5_flatten_fail", "C", widths=[32, 64, 128], head="flatten", use_bn=True, dropout=0.3,
        notes="flatten head: 4x4x128=2048 inputs => DEMONSTRATES MAX78000 FC violation"),
    vgg("C6_4stage", "C", widths=[32, 64, 128, 128], blocks=1, use_bn=True, dropout=0.25,
        notes="4 stages -> 2x2 maps before GAP"),

    # ---------------- Phase E: Coral-only larger model ----------------
    {"name": "E0_coral_mobilenetish", "family": "mobilenetish", "phase": "E", "epochs": 60,
     "augment": True, "optimizer": "adam", "lr": 1e-3, "lr_schedule": "cosine",
     "weight_bits": 8, "notes": "Coral-only depthwise-separable net (NOT MAX78000-legal); "
                                "higher accuracy ceiling + KD teacher",
     "arch": {"name": "E0_coral_mobilenetish", "stem": 32, "widths": [64, 128, 256],
              "blocks": 2, "dropout": 0.1}},
]

# ---------------- Phase F (run 2): finalists ----------------
# Long SGD+momentum+cosine training, weight decay, proper 45k/5k/10k split
# (val_size=5000). Ordered MAX-first so the priority result is safe if cut short.
EXPERIMENTS += [
    {"name": "F1_vgg_deep", "family": "vgg", "phase": "F", "epochs": FINAL, "augment": True,
     "optimizer": "sgd", "lr": 0.1, "lr_schedule": "cosine", "weight_decay": 5e-4,
     "weight_bits": 8, "val_size": 5000,
     "notes": "MAX-legal: deeper VGG [32,64,128]x2 (run1 leader C2) retrained long with SGD",
     "arch": {"name": "F1_vgg_deep", "widths": [32, 64, 128], "blocks": 2, "head": "gap",
              "use_bn": True, "dropout": 0.3}},

    {"name": "F2_resnet20", "family": "resnet", "phase": "F", "epochs": FINAL, "augment": True,
     "optimizer": "sgd", "lr": 0.1, "lr_schedule": "cosine", "weight_decay": 5e-4,
     "weight_bits": 8, "val_size": 5000,
     "notes": "MAX-legal ResNet-20-style (pooling downsample + residual Add); 274K/264KB",
     "arch": {"name": "F2_resnet20", "stem": 16,
              "stages": [[16, 3], [32, 3], [64, 3]], "dropout": 0.1}},

    {"name": "F4_coral_mobilenet", "family": "mobilenetish", "phase": "F", "epochs": FINAL,
     "augment": True, "optimizer": "sgd", "lr": 0.1, "lr_schedule": "cosine",
     "weight_decay": 5e-4, "weight_bits": 8, "val_size": 5000,
     "notes": "Coral teacher: depthwise-separable [64,128,256]x2 trained long (cheap MACs)",
     "arch": {"name": "F4_coral_mobilenet", "stem": 32, "widths": [64, 128, 256],
              "blocks": 2, "dropout": 0.1}},

    {"name": "F6_coral_big", "family": "vgg", "phase": "F", "epochs": FINAL, "augment": True,
     "optimizer": "sgd", "lr": 0.1, "lr_schedule": "cosine", "weight_decay": 5e-4,
     "weight_bits": 8, "val_size": 5000,
     "notes": "Coral high-ceiling (C3_big arch, 1.15M); SLOW on CPU - run LAST/optional",
     "arch": {"name": "F6_coral_big", "widths": [64, 128, 256], "blocks": 2, "head": "gap",
              "use_bn": True, "dropout": 0.3}},
]


def by_phase(phases):
    return [e for e in EXPERIMENTS if e["phase"] in set(phases)]


def by_name(names):
    s = set(names)
    return [e for e in EXPERIMENTS if e["name"] in s]
