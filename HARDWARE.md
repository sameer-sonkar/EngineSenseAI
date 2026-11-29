# Hardware deployment: from web ML to real engine monitoring

## Architecture A: fully offline MCU (recommended final device)
I2S microphone → ESP32-S3 → 16 kHz PCM → 0.5 s buffer → Hann FFT and 64 features → trained MLP → serial/LED/display alert. No laptop, browser, Wi-Fi or cloud required after flashing. Use Arduino-ESP32 core 3.x. The supplied sketch uses the current ESP_I2S API: https://github.com/espressif/arduino-esp32/blob/master/docs/en/api/i2s.rst

### Parts and example wiring
ESP32-S3 development board; INMP441 or compatible 3.3 V I2S microphone module; stable 5 V USB bench supply; enclosure and microphone mount. Verify actual module and board pinout. On an ESP32-S3 DevKit with available GPIO4/5/6:
| Mic | Board |
| --- | --- |
| VDD | 3.3 V |
| GND | GND |
| SCK / BCLK | GPIO4 |
| WS / LRCLK | GPIO5 |
| SD | GPIO6 |
| L/R | GND (left slot) |
Do not use 5 V on a 3.3 V microphone. Pins are examples, not universal. Use short wires and verify bit alignment and sample amplitude with a known tone before engine recordings. The firmware captures 32-bit I2S slots (typical 24-bit left-aligned mic) and converts to float PCM. Different modules may require a different slot/bit alignment.

### Steps
1. Train models on real labeled audio as in README. Ideally record additional training and independent test clips using the exact deployed microphone and mount; train a new model. Evaluate all conditions including noise, unknown sounds and idle/off.
2. `python export_tiny.py` generates model_data.h. Open `firmware/esp32_engine/esp32_engine.ino` in Arduino IDE; keep engine_core.h and model_data.h in same sketch folder. Choose correct ESP32-S3 board and port. Upload. Serial Monitor 115200 baud.
3. Play or capture known test samples. Check stable classifications, unknown behavior and timing. Compare against Python TinyML MLP scores (not ensemble). Three consecutive predictions above .65 required before printing a class; threshold is an unvalidated starting point.
4. Use a logic analyzer or timing logs to measure inference latency; sketch reports DSP+ML time, not capture time. Capture currently blocks for 0.5 s and may have gaps during computation; continuous production acquisition requires DMA double buffering or a dedicated capture task, plus overflow monitoring. Measure peak stack/SRAM/flash; the static FFT workspace ~44 KB, audio buffers ~64 KB; feature scratch ~1.8 KB; additional runtime overhead. No dynamic allocation in inference. Benchmark power and temperature. No automatic engine actuation.
5. For a standalone prototype use a display/buzzer/LED driven by confirmed alerts, and store timestamp, score and RPM if available. Add a separate unknown/out-of-distribution rejection strategy; confidence alone cannot reliably detect unknown conditions.

## Architecture B: Arduino UNO Q (if already available)
UNO Q has Linux Qualcomm QRB2210 MPU and STM32U585 MCU (2 MB flash, ~786 KB SRAM according to Arduino). Official: https://docs.arduino.cc/tutorials/uno-q/user-manual
Use USB mic connected to Linux side. Linux captures and computes DSP; STM32 runs the trained MLP on 64 features. This is embedded, local and browser-free, but not an MCU-only capture pipeline. For all-MCU audio on UNO Q, first confirm a supported microphone interface and Zephyr/Arduino driver; do not assume ESP32 pin wiring applies.
1. On PC: `python export_tiny.py --out firmware/uno_q`. Copy root `features.py` to App Lab Python folder, plus `firmware/uno_q/main.py`. Create `labels.json` by copying the labels array from `models/manifest.json` (or `python -c "import json; from pathlib import Path; Path('firmware/uno_q/labels.json').write_text(json.dumps(json.load(open('models/manifest.json'))['labels']))"`).
2. Create an Arduino App Lab app with sketch and Python. Put sketch.ino, model_data.h, engine_core.h in its sketch folder. Add numpy/scipy/soundfile to Python dependencies. Linux environment must have ALSA `arecord` and access to the USB audio device; check `arecord -l`, set DEVICE in main.py, and confirm audio capture in the app/container. If audio device is not exposed, configure the supported audio input or run capture on the Linux host. No App Lab project manifest is supplied because versions differ.
3. Start the app with matching sketch. `acoustic_status` is a readiness handshake, then `acoustic_reset`, 64 calls to `acoustic_feature`, then `acoustic_predict`. If RPC fails, check sketch is running and names match. This intentionally uses primitive RPC arguments for portability, not high-throughput streaming. Optimize batching after verifying correct behavior using the official Bridge API: https://docs.arduino.cc/software/app-lab/bridge/bridge-api
4. UNO Q example is uncompiled on actual board; confirm Bridge support for std::string return in your installed core, or replace with separate integer class and score RPCs. Linux recording uses repeated one-second clips and can leave gaps. For continuous monitoring use an audio stream and feature buffering.

## Optional full INT8 quantization
Supplied firmware uses float32 C++ inference, which is still TinyML; it is not an INT8 TFLite model. `export_int8.py` optionally converts trained sklearn MLP to Keras and then full-integer LiteRT using representative training features. Requires TensorFlow installed separately in a supported Python environment. It exports `tiny_int8.tflite` and `tiny_int8_model.h`. Replace the C++ classify function with LiteRT Micro interpreter input/output quantization, allocate tensor arena, register fully-connected, ReLU/Softmax as model requires, compare with float baseline. The optional exporter requires an actual calibration `.npy` array of unstandardized training-only features, shape [n,64]. Trainer can save `--calibration` features. Do not calibrate using test data. INT8 model and MCU interpreter have not been tested here because TensorFlow and hardware are unavailable. Official guide: https://developers.google.com/edge/litert/microcontrollers/get_started

## Real engine installation (safety / robustness)
Use an externally mounted microphone and keep enclosure, wires and mounts away from hot surfaces, moving belts/fans, fuel lines and ignition wiring. Use supervised stationary tests with exhaust extraction; do not deliberately create faults on a road vehicle. Development boards are not automotive-qualified. For a vehicle-powered prototype use an automotive-qualified protected DC-DC supply (fuse, reverse polarity protection, load dump/transient suppression, EMI/ESD protection) designed by qualified personnel. Do not attach raw 12 V to the board. No ECU writes, no fuel/ignition controls, and no safety-critical decisions. Validate on different engines, RPM, temperatures, load, background noise and microphone placements; record OBD read-only ground truth if appropriate. Train with healthy/off/background/unknown examples as supported by labeling. A positive prediction is a candidate fault, not a definitive diagnosis.
