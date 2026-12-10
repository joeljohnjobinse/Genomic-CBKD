import torch, torch.nn.functional as F
from experiments.data_utils import GenomicDataset
from models.student import build_student
from evaluation.metrics import compute_metrics, rare_pathogenic_recall
from evaluation.rarity import stratified_metrics

ds = GenomicDataset("data/processed/dataset.parquet")
Xte, yte, af_te, rb_te = ds.get_split("test")

model = build_student(ds.n_features, preset="8x")
model.load_state_dict(torch.load("results/rarity_cbkd_8x_seed0.pt"))
model.eval()

with torch.no_grad():
    prob = F.softmax(model(Xte), dim=1)[:, 1].numpy()

print(compute_metrics(yte.numpy(), prob))
print(stratified_metrics(yte.numpy(), prob, rb_te))
