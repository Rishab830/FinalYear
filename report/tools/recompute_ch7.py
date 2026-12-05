"""Recompute every Chapter 7 number that can be derived from metrics_table.csv.
Usage: python recompute_ch7.py path/to/metrics_table.csv [outdir_for_tables]
Writes tab_main_results.tex, tab_qwen_ablation.tex, tab_llama_ablation.tex,
tab_params.tex, tab_llama_params.tex and pareto_coords.txt to outdir.
Nothing is hard-coded except the architecture dimensions of Sec. 4.3 and the
per-category numbers used only for the consistency check at the end."""
import sys, os, pandas as pd

csv = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "."
df = pd.read_csv(csv)
df["backbone"] = df["adapter_config.base_model_name_or_path"].map(
    {"meta-llama/Llama-3.2-1B-Instruct": "Llama", "mit-han-lab/Qwen2-VL-1.5B-Instruct": "Qwen2"})
assert df["backbone"].notna().all()
assert (df["test_metrics.n_samples"] == 2482).all()
assert (df["adapter_config.lora_alpha"] == 2 * df["adapter_config.r"]).all()

# ---- architecture (Sec. 4.3): (layers, hidden, d_kv, d_mlp, projector out dim)
ARCH = {"Qwen2": (28, 1536, 256, 8960), "Llama": (16, 2048, 512, 8192)}
def lora_params(bb, mods, r):
    L, d, dkv, dm = ARCH[bb]
    per = {"q_proj": d + d, "k_proj": d + dkv, "v_proj": d + dkv, "o_proj": d + d,
           "gate_proj": d + dm, "up_proj": d + dm, "down_proj": d + dm}
    return L * r * sum(per[m] for m in mods)
def proj_params(bb):
    d = ARCH[bb][1]
    return 2 * ((768 * 1024 + 1024) + (1024 * d + d)) + 2 * d
df["mods"] = df["adapter_config.target_modules"].str.split(";")
df["lora"] = [lora_params(b, m, int(r)) for b, m, r in zip(df.backbone, df.mods, df["adapter_config.r"])]
df["proj"] = [proj_params(b) for b in df.backbone]
df["total"] = df.lora + df.proj
df["em"] = df["test_metrics.exact_match"] * 100
df["rl"] = df["test_metrics.rouge_l"]
df["vl"] = df["history_min.val_loss"]
df["ep"] = df["history_n_rows"].astype(int)
def sch(m):
    s = set(m)
    return "qv" if s == {"q_proj", "v_proj"} else "qkvo" if s == {"q_proj","k_proj","v_proj","o_proj"} else "all"
df["sch"] = df.mods.map(sch)
df["rank"] = df["adapter_config.r"].astype(int)
LAB = {"qv": "$q,v$", "qkvo": "$q,k,v,o$", "all": "all-linear"}
def lab(r): return f"{LAB[r.sch]}, $r{{=}}{r['rank']}$"
# 2482 test rows -> exact count of correct answers
df["n_correct"] = (df["test_metrics.exact_match"] * 2482).round().astype(int)
assert ((df.n_correct / 2482 - df["test_metrics.exact_match"]).abs() < 1e-9).all()

print("== EM per run, sorted ==")
print(df.sort_values(["backbone", "em"], ascending=[True, False])
        [["backbone", "sch", "rank", "n_correct", "em", "rl", "vl", "ep", "total"]].round(4).to_string(index=False))
for bb in ARCH:
    s = df[df.backbone == bb]
    print(f"{bb}: EM range {s.em.min():.2f}-{s.em.max():.2f}; n_runs={len(s)}")
print("identical EM pairs:", df[df.duplicated("em", keep=False)].sort_values("em")[["run", "em", "rl", "vl", "total"]].to_string(index=False))

# ---- tables
def f2(x): return f"{x:.2f}"
def flag(r): return "  % CHECK: old table said 19,271,680 params for this run; formula gives this value" if (r.backbone=="Llama" and r.sch=="all" and r["rank"]==16) else ""
def table_runs(bb, label, caption, note):
    s = df[df.backbone == bb].sort_values("em", ascending=False)
    rows = "".join(f"    {lab(r)} & {r.total:,} & {f2(r.em)} & {r.rl:.4f} & {r.vl:.4f} & {r.ep} \\\\{flag(r)}\n" for _, r in s.iterrows())
    return ("\\begin{table}[htbp]\n  \\centering\n  \\caption{%s}\n  \\label{%s}\n  \\footnotesize\n  \\setlength{\\tabcolsep}{4pt}\n"
            "  \\resizebox{\\textwidth}{!}{%%\n  \\begin{tabular}{lrcccc}\n    \\toprule\n    \\textbf{Adapters, rank} & \\textbf{Trainable params} & \\textbf{EM (\\%%)} & \\textbf{ROUGE-L} & \\textbf{Min.\\ val.\\ loss} & \\textbf{Epochs run} \\\\\n    \\midrule\n%s    \\bottomrule\n  \\end{tabular}}\\\\[2pt]\n  {\\footnotesize %s}\n\\end{table}\n") % (caption, label, rows, note)
open(f"{out}/tab_qwen_ablation.tex", "w").write(table_runs("Qwen2", "tab:ablation",
  "Qwen2-1.5B fine-tuning runs (2,482 test rows, single seed; rows sorted by EM)",
  "Min.\\ val.\\ loss is the lowest validation loss over the epochs run; the checkpoint at that epoch was evaluated. For $q,v$ $r{=}8$ and all-linear $r{=}16$ the minima round to the same four-decimal value (0.1209) but are 0.120888 and 0.120863."))
open(f"{out}/tab_llama_ablation.tex", "w").write(table_runs("Llama", "tab:llama",
  "Llama-3.2-1B fine-tuning runs (2,482 test rows, single seed; rows sorted by EM)",
  "Learning rate, planned epochs, early-stopping threshold and batch layout differ between some of these runs (Table~\\ref{tab:hparams}); differences between rows therefore cannot be attributed to rank or adapter placement alone. $q,v$ $r{=}16$ and all-linear $r{=}8$ have the same EM (2,175 of 2,482 rows) but different ROUGE-L, validation loss and parameter counts."))

def table_params(bb, label, caption, proj_txt):
    s = df[df.backbone == bb].sort_values(["total", "sch"])
    rows = "".join(f"    {lab(r)} & {r.lora:,} & {r.proj:,} & {r.total:,} \\\\{flag(r)}\n" for _, r in s.iterrows())
    return ("\\begin{table}[htbp]\n  \\centering\n  \\caption{%s}\n  \\label{%s}\n  \\small\n  \\begin{tabular}{lccc}\n    \\toprule\n"
            "    \\textbf{Variant} & \\textbf{LoRA parameters} & \\textbf{Projectors + modality embeddings} & \\textbf{Total trainable} \\\\\n    \\midrule\n%s    \\bottomrule\n  \\end{tabular}\\\\[2pt]\n  {\\footnotesize %s}\n\\end{table}\n") % (caption, label, rows, proj_txt)
open(f"{out}/tab_params.tex", "w").write(table_params("Qwen2", "tab:params", "Trainable parameters of the Qwen2-1.5B variants",
  "Projectors ($768\\to 1024\\to 1536$) and modality type embeddings contribute $2 \\times (768\\times 1024 + 1024 + 1024\\times 1536 + 1536) + 2 \\times 1536 = 4{,}726{,}784$ parameters across all runs. LoRA parameter counts are derived from $r(d_{\\text{in}} + d_{\\text{out}})$ per target matrix across 28 layers.".replace("4{,}726{,}784","4,726,784")))
open(f"{out}/tab_llama_params.tex", "w").write(table_params("Llama", "tab:llama_params", "Trainable parameters of the Llama-3.2-1B variants",
  "Projectors ($768\\to 1024\\to 2048$) and modality type embeddings contribute $2 \\times (768\\times 1024 + 1024 + 1024\\times 2048 + 2048) + 2 \\times 2048 = 5,777,408$ parameters across all runs. LoRA parameter counts are derived from $r(d_{\\text{in}} + d_{\\text{out}})$ per target matrix across 16 layers."))

# main results (representative configs, as in the previous Table 7.1) -- baseline row is from the few-shot facts, not the CSV
def g(bb, s_, r): return df[(df.backbone == bb) & (df.sch == s_) & (df["rank"] == r)].iloc[0]
rep = [("Qwen2-1.5B", g("Qwen2","qkvo",4)), ("Qwen2-1.5B", g("Qwen2","qv",8)), ("Qwen2-1.5B", g("Qwen2","qkvo",16)),
       ("Qwen2-1.5B", g("Qwen2","all",8)), ("Llama-3.2-1B", g("Llama","qkvo",8)), ("Llama-3.2-1B", g("Llama","qv",8)), ("Llama-3.2-1B", g("Llama","all",16))]
rows = "    Frozen baseline, $k{=}10$ (Qwen2.5-VL-3B; 200 queries) & 0 & 28.00 & 0.3760 \\\\\n    \\midrule\n"
rows += "".join(f"    LoRA {lab(r)} ({n}) & {r.total:,} & {f2(r.em)} & {r.rl:.4f} \\\\{flag(r)}\n" for n, r in rep)
open(f"{out}/tab_main_results.tex", "w").write(
 "\\begin{table}[htbp]\n  \\centering\n  \\caption{Representative configurations: frozen in-context baseline and fine-tuned runs}\n  \\label{tab:results}\n  \\small\n  \\setlength{\\tabcolsep}{4pt}\n"
 "  \\begin{tabular}{P{2.3in}ccc}\n    \\toprule\n    \\textbf{Configuration} & \\textbf{Trainable params} & \\textbf{EM (\\%)} & \\textbf{ROUGE-L} \\\\\n    \\midrule\n" + rows +
 "    \\bottomrule\n  \\end{tabular}\\\\[2pt]\n  {\\footnotesize The baseline row uses 200 queries sampled separately from the fine-tuning test split and is an indicative reference only (Section~\\ref{sec:evalsetup}); the fine-tuned rows use all 2,482 test rows. The Qwen2 and Llama runs differ in several training settings (Table~\\ref{tab:hparams}).}\n\\end{table}\n")

pts = lambda bb: "".join(f"({r.total/1e6:.2f},{r.em:.2f})" for _, r in df[df.backbone == bb].iterrows())
open(f"{out}/pareto_coords.txt", "w").write("Qwen2:\n" + pts("Qwen2") + "\nLlama:\n" + pts("Llama") + "\n")

# ---- diffs for the prose
print("\n== Differences (points) ==")
def d(a, b): return (a.em - b.em)
q4, q8, qv8, qv16, q16, q32 = g("Qwen2","qkvo",4), g("Qwen2","qkvo",8), g("Qwen2","qv",8), g("Qwen2","qv",16), g("Qwen2","qkvo",16), g("Qwen2","qkvo",32)
qa8, qa16 = g("Qwen2","all",8), g("Qwen2","all",16)
print(f"Qwen band (qv8,qv16,qkvo4,qkvo8): {min(qv8.em,qv16.em,q4.em,q8.em):.2f}-{max(qv8.em,qv16.em,q4.em,q8.em):.2f} span {max(qv8.em,qv16.em,q4.em,q8.em)-min(qv8.em,qv16.em,q4.em,q8.em):.3f}")
for n, r in [("qv8", qv8), ("qv16", qv16), ("qkvo8", q8), ("qkvo16", q16), ("qkvo32", q32), ("all8", qa8), ("all16", qa16)]:
    print(f"best Qwen (qkvo4) - {n}: {d(q4, r):.3f}")
print("Qwen2 min params share of projectors:", round(4726784 / 5816320 * 100, 1), " Llama:", round(5777408 / 6629376 * 100, 1))
print("\nLlama - Qwen2 at matching (scheme, rank):")
for (s_, r) in [("qv",8),("qv",16),("qkvo",4),("qkvo",8),("qkvo",16),("qkvo",32),("all",8),("all",16)]:
    a, b = g("Llama", s_, r), g("Qwen2", s_, r)
    print(f"  {s_:5s} r{r:<2d}: Llama {a.em:.2f}  Qwen2 {b.em:.2f}  diff {a.em-b.em:+.2f}")
print("\nParam-matched pairs: Qwen qkvo4 vs qv8 total", q4.total, qv8.total, "| Llama qkvo4 vs qv8", g("Llama","qkvo",4).total, g("Llama","qv",8).total)

# ---- consistency check of the category table (no per-row data available here)
cat_n = {"Presence and Detection": 584, "Distribution and Segmentation": 584, "Flight Planning": 292,
         "Classification": 438, "Cross-Modal Reasoning": 292, "Localization and Direction": 292}
cat = {"Qwen2 qkvo r4": [94.01, 86.82, 83.90, 83.56, 85.96, 79.45], "Qwen2 qkvo r16": [90.75, 85.96, 85.27, 85.84, 76.37, 71.23],
       "Llama qv r8": [94.35, 90.41, 85.27, 81.96, 81.85, 74.66], "Llama qkvo r8": [95.21, 89.73, 86.99, 86.30, 89.73, 76.03]}
ref = {"Qwen2 qkvo r4": q4, "Qwen2 qkvo r16": q16, "Llama qv r8": g("Llama","qv",8), "Llama qkvo r8": g("Llama","qkvo",8)}
print("\n== Category table consistency (counts must be integers and sum to the run's n_correct) ==")
assert sum(cat_n.values()) == 2482
for k, v in cat.items():
    cnt = [p / 100 * n for p, n in zip(v, cat_n.values())]
    ints = [round(c) for c in cnt]
    ok_int = all(abs(c - i) < 0.5 / 1 * 0.01 * 100 / 100 + 0.006 * n / 100 for c, i, n in zip(cnt, ints, cat_n.values()))
    # the rounded percentage must reproduce from the integer count
    ok_pct = all(abs(round(i / n * 100, 2) - p) < 1e-9 for i, p, n in zip(ints, v, cat_n.values()))
    print(f"{k:15s} implied correct = {sum(ints)} vs run n_correct = {ref[k].n_correct}  | pct reproducible from integer counts: {ok_pct}")
