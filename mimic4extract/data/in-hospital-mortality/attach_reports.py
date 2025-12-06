#!/usr/bin/env python3
"""
attach_reports_simple.py
Simple script to attach latest CXR report text (per patient folder) to train/val/test listfiles.

Usage:
  python attach_reports_simple.py \
    --reports_root /path/to/reports_root \
    --lists_root /path/to/mortality \
    --out_dir /path/to/output_dir \
    [--embed]  # compute BERT embeddings for unique reports (requires transformers + torch)

Outputs:
  - train_with_report.csv, val_with_report.csv, test_with_report.csv in out_dir
  - reports_lookup.json (patient_id -> text)
  - unmatched.log (rows not matched to any patient folder)
  - if --embed: report_embeddings.npy & report_ids.json
"""

import argparse, os, json, csv, re, sys, time
from glob import glob
from pathlib import Path
from collections import defaultdict

def load_latest_report_per_patient(reports_root):
    # expects patient folders named like p10201643 or 10201643
    reports_root = Path(reports_root)
    patient_dirs = [p for p in reports_root.iterdir() if p.is_dir()]
    lookup = {}
    for pd in patient_dirs:
        txt_files = sorted(pd.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not txt_files:
            continue
        latest = txt_files[0]
        txt = latest.read_text(errors="ignore").strip()
        key = pd.name  # e.g., 'p10201643' or '10201643'
        lookup[key] = txt
    return lookup

def normalize_patient_keys(lookup):
    # make two maps: full folder name and numeric id-only (without leading 'p')
    map_full = {}
    map_numeric = {}
    for k,v in lookup.items():
        map_full[k] = v
        # extract digits
        numeric = ''.join(re.findall(r'\d+', k))
        if numeric:
            map_numeric[numeric] = v
    return map_full, map_numeric

def attach_reports_to_listfile(listfile_path, map_full, map_numeric, out_csv_path, unmatched_log):
    rows = []
    with open(listfile_path, newline='') as f:
        reader = csv.reader(f)
        for r in reader:
            if not r:
                continue
            rows.append(r)
    # preserve header? Many MedMod listfiles don't have header. We'll add a report_text col at end.
    out_rows = []
    n_total = 0
    n_matched = 0
    for r in rows:
        n_total += 1
        filename = r[0]  # e.g., '10005909_episode1_timeseries.csv'
        report_text = ""
        # Try exact folder-name substring match (full)
        matched = False
        for key in map_full:
            if key in filename:
                report_text = map_full[key]; matched = True; break
        # Try numeric id match
        if not matched:
            for num, txt in map_numeric.items():
                if num in filename:
                    report_text = txt; matched = True; break
        # If still not matched, try to search for patient id in filename pattern like 'p1020' or '1020'
        if not matched:
            # extract any 6-9 digit tokens from filename and try match
            digits = re.findall(r'\d{5,10}', filename)
            for d in digits:
                if d in map_numeric:
                    report_text = map_numeric[d]; matched = True; break
        if not matched:
            unmatched_log.write(f"{listfile_path.name},{filename}\n")
        else:
            n_matched += 1
        out_rows.append(r + [report_text])
    # write csv
    with open(out_csv_path, "w", newline='') as f:
        writer = csv.writer(f)
        for r in out_rows:
            writer.writerow(r)
    return n_total, n_matched

def compute_bert_embeddings(report_texts, model_name="emilyalsentzer/Bio_ClinicalBERT"):
    try:
        import torch
        from transformers import AutoTokenizer, AutoModel
    except Exception as e:
        print("BERT embedding requires 'transformers' and 'torch' installed.", e)
        return None, None
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    embeddings = []
    ids = []
    with torch.no_grad():
        for i, t in enumerate(report_texts):
            toks = tokenizer(t, truncation=True, padding='max_length', max_length=256, return_tensors="pt")
            out = model(**toks)
            vec = out.pooler_output.squeeze(0).numpy()
            embeddings.append(vec)
            ids.append(i)
    return ids, embeddings

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reports_root", required=True)
    p.add_argument("--lists_root", required=True, help="folder containing train_listfile.csv val_listfile.csv test_listfile.csv")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--embed", action="store_true", help="also compute BERT embeddings (requires transformers + torch)")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print("Scanning patient report folders...", flush=True)
    lookup = load_latest_report_per_patient(args.reports_root)
    print(f"Found {len(lookup)} patient folders with reports.")
    with open(os.path.join(args.out_dir, "reports_lookup.json"), "w") as fo:
        json.dump(lookup, fo)

    map_full, map_numeric = normalize_patient_keys(lookup)
    unmatched_log = open(os.path.join(args.out_dir, "unmatched.log"), "w")

    listfiles = {
        "train": os.path.join(args.lists_root, "train_listfile.csv"),
        "val": os.path.join(args.lists_root, "val_listfile.csv"),
        "test": os.path.join(args.lists_root, "test_listfile.csv"),
    }
    summary = {}
    for k, path in listfiles.items():
        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping.")
            continue
        out_csv = os.path.join(args.out_dir, f"{k}_with_report.csv")
        total, matched = attach_reports_to_listfile(Path(path), map_full, map_numeric, out_csv, unmatched_log)
        print(f"{k}: total rows={total}, matched={matched}, saved -> {out_csv}")
        summary[k] = {"total": total, "matched": matched, "out_csv": out_csv}

    unmatched_log.close()
    with open(os.path.join(args.out_dir, "attach_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    if args.embed:
        # gather only reports that matched any CSV row
        matched_reports = set()
        for k, v in summary.items():
            out_csv = v["out_csv"]
            if not os.path.exists(out_csv):
                continue
            with open(out_csv, newline='', encoding='utf-8') as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) > 1 and row[-1].strip():
                        matched_reports.add(row[-1].strip())

        matched_reports = list(matched_reports)
        print(f"Computing BERT embeddings for {len(matched_reports)} matched reports (much faster)...")
        ids, embs = compute_bert_embeddings(matched_reports)
        if ids is not None:
            import numpy as np
            np.save(os.path.join(args.out_dir, "report_embeddings.npy"), np.array(embs))
            with open(os.path.join(args.out_dir, "report_texts.json"), "w", encoding="utf-8") as f:
                json.dump(matched_reports, f)
            print("Saved embeddings and texts.")

    print("Done. Check unmatched.log for rows with no matched report.")

if __name__ == "__main__":
    main()
