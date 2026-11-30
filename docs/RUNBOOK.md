# RUNBOOK – from ZIP to submission

## ★ Your lab (SRH Data Lab, JupyterHub, no Docker) – use THIS path
Server: image **PyTorch (LLM Focus)**, machine **ROME (A6000 48 GB)**. Stop the server whenever you
are not working (Hub Control Panel → Stop My Server) – files in `~/vault` are kept.

```bash
cd ~/vault/AI_Vision
unzip -o denselabel.zip && cd denselabel
bash scripts/setup_lab.sh                 # once, 5-15 min: .venv, PyTorch for the GPU, tests
cp .env.example .env && nano .env         # HF_TOKEN=hf_...   (Ctrl+O Enter, Ctrl+X)
source scripts/lab_env.sh                 # in EVERY new terminal
python backend/download_models.py         # once: SAM 2.1, Mask R-CNN, SAM 3
mkdir -p data/raw/minneapple && tar -xzf ../detection.tar.gz -C data/raw/minneapple
git clone https://github.com/thsant/wgisd data/raw/wgisd
python eval/prepare_minneapple.py --src data/raw/minneapple/detection --out data/minneapple
python eval/prepare_wgisd.py --src data/raw/wgisd --out data/wgisd
```
**Start the app** (terminal 1, keep it open): `bash scripts/run_local.sh`
→ open `https://compute.data-lab.site/user/<your-user>/proxy/8000/` (the setup script prints the exact path).

**Run all evaluations** (terminal 2, runs for hours; survives closing the browser tab):
```bash
source scripts/lab_env.sh
python eval/prepare_minneapple.py --src data/raw/minneapple/detection --report-groups   # 1) check the video groups
mkdir -p data/results_grouped
SPLIT=group nohup bash eval/reproduce.sh > data/results_grouped/reproduce.log 2>&1 &
tail -f data/results_grouped/reproduce.log          # Ctrl+C stops only the viewing, not the job
```
First check the printed video count of `--report-groups` (it reads the real file names and writes
nothing; it stops with `PROBLEM:` if the names do not form video groups). Optionally pin it:
`EXPECT_VIDEOS=<count> SPLIT=group nohup bash ...`.
`SPLIT=group` (the default) splits MinneApple by **video**, so frames of one video are never in
both training and test. `eval/verify_split.py` runs automatically before any step: the script STOPS
if the grouped folder has no valid split manifest, if a video is in two splits, or if the results
folder was computed on a different split. Results go to `data/results_grouped/`; the validation-selected thresholds
are in `data/results_grouped/thresholds.env` – copy them into `.env` (THRESHOLD_SAM3,
THRESHOLD_PROJECT) and restart the app. The user study protocol is `docs/USER_STUDY.md`.
In every command of the sections below replace `docker compose exec backend python /eval/...` by
`python eval/...`, `/scripts/` by `scripts/` and `/workspace/data` by `data`.

---

# Docker path (for the examiner / machines with Docker)

Follow the steps in order. Commands assume you are in the repository folder. If anything fails,
copy the **full error message** and ask for help – do not skip steps.

Deadline: **Sunday 29 Nov 2026, 23:59** (check on Moodle whether this is German time).
Plan to submit by Sunday 21:00.

---

## 0. Before you start (Friday)
1. Request SAM 3 access: <https://huggingface.co/facebook/sam3> → *Request access*.
   Create a token: Hugging Face → Settings → Access Tokens → *Read*.
2. Download **MinneApple** `detection.tar.gz` and `MinneApple Data README.txt` from
   <https://conservancy.umn.edu/handle/11299/206575> and clone **WGISD**: `git clone https://github.com/thsant/wgisd`.
3. On the lab machine check: `nvidia-smi` (GPU + memory), `docker compose version`,
   `docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi` (GPU in Docker).

## 1. Set up (Friday, ~30 min)
```bash
unzip denselabel.zip && cd denselabel
git init && git add . && git commit -m "DenseLabel initial version"
# create an EMPTY repository on GitHub, then:
git remote add origin https://github.com/<your-user>/denselabel.git && git push -u origin main

cp .env.example .env          # put your token: HF_TOKEN=hf_...
mkdir -p data/raw/minneapple && tar -xzf detection.tar.gz -C data/raw/minneapple
mv wgisd data/raw/wgisd
```
Check the layout: `ls data/raw/minneapple/detection/train` must show `images` and `masks`.
(If the archive unpacks to a different folder name, pass that folder to `--src` in step 3.)

## 2. Start the app (GPU)
```bash
make up-gpu                       # = docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
make models                       # downloads SAM 2.1, Mask R-CNN and SAM 3 into the volume
make test && make selftest        # all tests must pass
```
Open **http://localhost:8080** (on a remote lab machine: `ssh -L 8080:localhost:8080 user@lab`).
The badge top right must say `Compute: CUDA · Models: sam3, sam2, maskrcnn_coco`.
No Docker? Use `bash scripts/run_local.sh` and open http://localhost:8000 instead; in the commands
below replace `docker compose exec backend python /eval/...` by `python eval/...` and
`/workspace/data` by `data`.

## 3. Prepare data (5 min)
```bash
make prepare
docker compose exec backend python /eval/prepare_wgisd.py --src /workspace/data/raw/wgisd --out /workspace/data/wgisd
```
Note the numbers printed (images and apples per split) – they go into the report.

## 4. Run all evaluations (Friday night / Saturday morning, runs unattended)
```bash
docker compose exec -d backend bash -c "bash /eval/reproduce.sh > /workspace/data/results/reproduce.log 2>&1"
tail -f data/results/reproduce.log
```
Training 20 epochs on ~470 images takes roughly 1–2 h on a modern GPU; the learning curve trains
4 more models. If time is short: `EPOCHS=10` and `SIM_LIMIT=40` before the command
(`docker compose exec -e EPOCHS=10 -e SIM_LIMIT=40 -d backend ...`).
Results appear in `data/results/`:

| File | Use in the report |
|---|---|
| `threshold_*/threshold_sweep.png/.md` | Tier 1: data-driven default threshold |
| `eval_*_test/report.md`, `failures/*.png` | model quality, difficulty table, failure categories + images |
| `eval_sam3_wgisd/report.md` | generalisation to grapes |
| `simulation_*/summary.md`, `effort_per_object.png` | Tier 2: simulated effort (NoC@90) |
| `learning_curve/learning_curve.png/.md` | Tier 2: labels needed to beat SAM 3 |
| `latency.json` | Tier 1: latency (run again with `-e CUDA_VISIBLE_DEVICES=` for CPU) |

Then set the recommended threshold in `.env` (`DEFAULT_THRESHOLD=...`) and `make up-gpu` again.

## 5. User study (Saturday, ~2 h with 2–3 classmates) – see `docs/USER_STUDY.md`
```bash
docker compose exec backend python /scripts/make_study_set.py --gt /workspace/data/minneapple/test.json --n 12 --out /workspace/data/study_images
```
1. In the app create project **Study – base** (label `apple`), upload `data/study_images/`.
2. *Export* tab → *Copy project* once per participant: `Study – P1`, `Study – P2`, `Study – P3`.
3. Each participant uses **their** project, types the participant id in the editor, and
   annotates images 1–6 in one mode and 7–12 in the other (P1: manual first, P2: AI first, …).
   Mode is switched top right. Label **every apple**, then press **Done**.
4. For each participant project: *Statistics* → download `sessions.csv` → save as
   `data/study/P1_sessions.csv`; *Export* → *Download ZIP* (untick “only done” if needed) → save as
   `data/study/P1_export.zip`.
5. `docker compose exec backend python /eval/analyze_study.py --gt /workspace/data/minneapple/test.json --sessions /workspace/data/study/*_sessions.csv --exports /workspace/data/study/*_export.zip --out-dir /workspace/data/results/study`

## 6. Exported dataset (Saturday/Sunday, ~1–2 h)
```bash
docker compose exec backend python /scripts/make_study_set.py --list /workspace/data/minneapple/unlabeled_test_images.txt --n 30 --out /workspace/data/export_images
```
These images come **without labels** in `detection.tar.gz` (official labels exist separately in
`test_data.zip`, which you must NOT import – you annotate from scratch). Create project **MinneApple – DenseLabel annotations**,
upload `data/export_images/`, annotate all 30 with AI assistance (review every proposal!), press
Done on each. *Export* → Download ZIP. The unzipped export is in the repository under
`dataset/denselabel_minneapple30/` (with `LICENSE_DATA.txt`). Optionally train a model on them (*Models* tab)
to show the in-app training.

## 7. Demo video (Sunday morning) – script in `docs/DEMO_SCRIPT.md`
Record 3–5 minutes: upload → AI suggest → review/correct → export, then one results chart.

## 8. Report
The report quotes the numbers in `docs/RESULTS.md`; `bash scripts/snapshot_results.sh` copies the
key result files from `data/results_grouped/` into `docs/results/` so they are in the repository.

## 9. Final checks before submitting
- `git add -A && git commit -m "final" && git push` (code + docs; `data/` is not committed)
- Clone the repo into a new folder and run `docker compose up --build` once (CPU) – it must start.
- Report PDF + video on Moodle; repository link + dataset link in the report.

## Troubleshooting
| Symptom | Fix |
|---|---|
| Badge shows no `sam3` | `HF_TOKEN` missing / access not approved yet / no GPU visible. The app still works with SAM 2.1 + Mask R-CNN. `docker compose logs backend` shows the reason. |
| `could not select device driver "nvidia"` | NVIDIA Container Toolkit missing → use `make up` (CPU) or `scripts/run_local.sh` |
| CUDA error / driver too old | in `.env`: `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118`, then `make up-gpu` |
| Out of GPU memory during training | lower batch size: `docker compose exec backend python /eval/train.py ... --batch-size 2` |
| Training job stays “queued” in the app | `docker compose logs trainer` |
