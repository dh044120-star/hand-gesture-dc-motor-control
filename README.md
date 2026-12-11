# Touchless DC Motor Control with Hand Gestures (Classical Image Processing)

Control the direction and speed of a DC motor with bare hands in front of a webcam. No deep learning and no GPU: the core vision algorithms (color conversion, filtering, thresholding, morphology, geometry) are implemented **from scratch in NumPy**, and the commands are sent to an Arduino that drives the motor.

> Final project, *Digital Image Processing* course, HCMC University of Technology and Education (HCMUTE), 2026.
> Author: **Hoang Anh Dung** (24151117). Advisor: Dr. Nguyen Van Thai. Course team of 2.

![Live demo: one finger = forward](images/demo_forward.jpg)

## Highlights

- **Hand-written vision pipeline**: BGR→HSV, 5×5 Gaussian convolution, skin thresholding, erosion/dilation, opening/closing, Shoelace area, centroid, law-of-cosines angles. OpenCV is used only for camera I/O, drawing and contour extraction.
- **Finger counting** with convexity defects (depth and angle < 90° tests): **100 % accuracy on 120 synthetic test images** (0–5 fingers, random rotation, scale and noise).
- **Two control modes**
  - One hand: 1 finger = forward, 2 = reverse, 3 = stop. A 12-frame majority vote plus hold and lock timers prevent accidental switching.
  - Two hands: the distance between the two hand centroids maps continuously to PWM 0–255.
- **Real-time**: about 5–6 ms of processing per 320×240 frame on a laptop CPU.
- **Closed hardware loop**: Arduino Mega + L298N + geared motor with encoder; the measured RPM is streamed back and plotted live in the Tkinter GUI.

## System overview

![Block diagram](images/block_diagram.jpg)

| Stage | What it does |
|---|---|
| Acquisition | Webcam frame, mirrored and resized to 320×240 |
| Pre-processing | Gaussian blur (5×5, σ = 1), BGR → HSV |
| Segmentation | Skin mask by H/S/V thresholds (one-click calibration), opening then closing |
| Features | Contours, keep up to 2 largest hands, centroid, convex hull, convexity defects |
| Decision | Finger count → direction command; hand distance → PWM |
| Actuation | Text protocol over USB serial → Arduino → L298N → motor |

![Processing steps](images/pipeline_steps.jpg)
*(a) input, (b) Gaussian, (c) hue channel, (d) skin mask, (e) opening removes noise, (f) closing fills holes, (g) contour, hull, finger gaps and centroid. Figure labels are in Vietnamese.*

## Results

| Gesture | Expected command | Trials | Correct | Rate |
|---|---|---|---|---|
| 1 finger | Forward | 20 | 19 | 95 % |
| 2 fingers | Reverse | 20 | 18 | 90 % |
| 3 fingers | Stop | 20 | 20 | 100 % |
| Fist / 4–5 fingers | Keep command | 20 | 17 | 85 % |
| Two hands apart / together | Speed up / down | 20 | 18 | 90 % |

PWM vs measured speed (encoder): 50 → 45 RPM, 100 → 93, 150 → 143, 200 → 192, 255 → 240.

| Stop (3 fingers) | Speed mode (two hands) |
|---|---|
| ![Stop](images/demo_stop.jpg) | ![Speed](images/demo_speed.jpg) |

**Known limitations**: skin thresholding is sensitive to lighting and skin-colored backgrounds; tightly closed fingers can be under-counted; speed is open-loop (the encoder is used for display only).
**Next steps**: PID speed loop using the encoder, HSV + YCrCb segmentation, separable Gaussian filter, firmware watchdog.

## Hardware

![Hardware](images/hardware.jpg)

| Arduino Mega pin | Connected to | Purpose |
|---|---|---|
| D9 (PWM) | L298N ENA | Speed |
| D7, D8 | L298N IN1, IN2 | Direction |
| D2 (interrupt) | Encoder A | Pulse counting |
| D3 | Encoder B | Rotation direction |
| USB | PC | Commands and RPM at 9600 baud |

Motor: JGA25-370, 12 V, with gearbox and 2-channel encoder. Power: 12 V DC supply.

## Repository structure

```
src/gesture_motor_control.py   # vision pipeline + gesture logic + Tkinter GUI (single file)
firmware/motor_mega/           # Arduino sketch: serial protocol, PWM, encoder RPM
images/                        # figures and screenshots
```

## How to run

```bash
pip install -r requirements.txt
python src/gesture_motor_control.py
```

1. Upload `firmware/motor_mega/motor_mega.ino` to an Arduino Mega 2560.
2. Choose the serial port in the GUI (default `COM14`) and press *Connect*. The vision part also runs without the Arduino.
3. Put your hand in the small box and press *Calibrate skin color*.
4. Show 1, 2 or 3 fingers to switch direction, or two hands to set speed.

## My role

I carried out the whole project end to end:

- designed and implemented the image processing pipeline in NumPy (HSV conversion, Gaussian filter, morphology, contour features, finger counting);
- designed the gesture logic (majority vote, hold and lock timers, two-hand speed mapping) and the Tkinter GUI;
- built the hardware (Arduino Mega, L298N, encoder motor), wrote the firmware and the serial protocol;
- ran the experiments and wrote the report.

## License

MIT
