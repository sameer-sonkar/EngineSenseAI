# EngineSense AI
Local multi-model acoustic engine diagnostics, with portable TinyML inference.

**Status:** executable research prototype; no real trained weights or dataset included. No fault predictions until you train on labeled data. The original SDP paper's dataset is not available in the article as raw files. GEFC27 archive URL is published but download was not verified. This project uses an adapted mirrored SDP, not an exact reproduction of the paper.

## 1. Obtain data
- GEFC27 (8,614 observations, 27 classes): http://web.firat.edu.tr/turkertuncer/gasoline_engine_fault_dataset.rar — paper https://doi.org/10.1111/exsy.13312
- IEEE acoustic fault dataset: https://ieee-dataport.org/documents/acoustic-fault-dataset-internal-combustion-engine-under-controlled-conditions-ignition — code https://github.com/conect2ai/acoustic_fault. Account/authorization may be needed.
Extract the archive using 7-Zip or another RAR extractor. Inspect the actual labels and license; do not infer fault classes from file names without documentation. The trainer accepts WAV, FLAC, OGG class folders. If the data are not delivered in this format, reorganize/convert using the documentation. Example:
```
data/
  healthy/
    recording01.wav
  documented_fault_A/
    recording02.wav
  documented_fault_B/
    recording03.wav
```
Use only one dataset initially; do not merge differing class definitions. For datasets segmented from longer recordings, create `metadata.csv` with columns `path,label,group`, where group is original recording/session ID. All related clips must share the group, even across labels if from the same session. See `data/metadata.example.csv`. If only class folders are used, file-level split protects windows within each file but cannot prevent leakage across presegmented files. At least several independent groups per class needed for 3-way split. The code uses group-disjoint random splits with class coverage, approximate 64/16/20 window proportions; all metrics are per window. For final validation test on completely unseen engines and recording sessions. SVM internal probability fitting is not group aware; scores are not calibrated.

## 2. Windows installation
Use Python 3.11 or 3.12 (64-bit). Open PowerShell in this extracted folder.
```
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py --data data --epochs 20
```
If PowerShell blocks activation, use `.venv\Scripts\python.exe` in place of `python`, and `.venv\Scripts\python.exe -m pip` instead of `pip`. For a manifest: `python train.py --data data --manifest data/metadata.csv --epochs 20`. On Linux/macOS use `python3 -m venv .venv` and `source .venv/bin/activate`. GPU not required; training can be slow with thousands of files (especially SVM). Use `--max-windows 5` to limit long audio files during initial development; default 20. Dataset and weights stay local. Use a separate output directory for experiments (`--out`) and move a complete trusted trained model set to `models/` when ready. Do not load untrusted joblib or model files.

## 3. Website
```
python server.py
```
Visit http://localhost:8000 (or `python server.py --port 8080`). Upload WAV/FLAC/OGG or record a microphone (browser permission needed; recording may use a browser codec before WAV conversion). WAV recommended for scientific comparison. 0.5–120 s, max 32 MB, analysis averages up to 60 non-overlapping 0.5 s windows. The app displays waveform, SDP, log-Mel, per-model top candidates, ensemble class scores and test metrics. An untrained model is never substituted with fabricated output. Ensemble = equal average of five model scores, not a calibrated probability. Score <0.65 or fewer than 3/5 agreeing marks result inconclusive. These are heuristic thresholds; tune and validate for your application. This is not a public production server. Runs only on localhost. To change dataset labels, retrain all models.

## 4. Models and feature details
- FFT SVM: 64 features, mean and population standard deviation of log-band power across 14 frames. StandardScaler + RBF SVC.
- MFCC Random Forest: 20 MFCC means + 20 std. 180 trees.
- SDP CNN: 48×48 log dot-density image, six axes, mirrored offset, 4-bin lag at 2 Hz spacing (=8 Hz). Adapted from Sensors DOI 10.3390/s26154873; not original printed Eq. 4. The paper used 10 seconds at 48 kHz, 224 px, and a much larger CNN.
- Log-Mel CNN: 32 mel bands ×14 frames. Both CNNs share the compact architecture definition but are trained separately.
- TinyML MLP: standardized 64 band features → 32 ReLU → 16 ReLU → class logits. Portable C++ inference uses the trained float32 weights.
- Common preprocessing: 16 kHz mono; 8000 sample windows; mean removal; peak normalization; 1024-point Hann FFT with 512 hop. 32 uneven frequency bands (edges in features.py), log power with epsilon 1e-10. Tiny model has 2,608 + 17C trainable weights and biases (C classes); ~12.0 KB for 27 classes in float32 (plus scaler, labels, DSP workspace). Measured target memory and latency depend on board/toolchain.
- Test metrics are real only after training on real data. All models use identical train/validation/test indices; CNN best epoch selected using validation accuracy. No hyperparameter search beyond this; avoid selecting on test metrics.

## 5. Hardware
Read `HARDWARE.md` for ESP32-S3 fully offline and UNO Q split execution, wiring, validation, and optional INT8 path. The web ensemble is for model comparison; the MCU runs the compact MLP, not the full ensemble. Export after training:
```
python export_tiny.py
```
This generates `firmware/esp32_engine/model_data.h` from your actual trained model. No fake header ships with this project. The sketch intentionally cannot compile until you export weights. No board or real engine validation has been performed here.
