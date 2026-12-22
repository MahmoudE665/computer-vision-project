# Project overview — MasryCoin Vision

## Problem
Counting scattered Egyptian coins manually can take time and errors can occur when many coins are mixed together. The project uses computer vision to automatically locate circular coins in a photograph, identify likely denominations, and calculate the total amount.

## Main objectives
1. Detect multiple coins from one photograph.
2. Estimate each coin's center and radius.
3. Calibrate image measurements using a known reference.
4. Classify coins into configured denominations.
5. Count each denomination and calculate the total EGP value.
6. Flag uncertain cases for user review.

## Scope
The first version is a software-only prototype using Python, OpenCV, and Streamlit. A physical sorting machine is not required.

## Algorithms
- Grayscale conversion and CLAHE for contrast enhancement.
- Median blur for noise reduction.
- Hough Circle Transform for circular coin detection.
- Radius-based denomination classification after pixel-to-millimeter calibration.
- LAB color-distance analysis between the center and outer rim as an additional cue for bimetallic one-pound coins.

## Outputs
- Detected circles and denomination labels drawn on the input photograph.
- Per-denomination coin counts.
- Total estimated value in EGP.
- CSV report and annotated image download.

## Known constraints
The classifier is a prototype and must be calibrated against the physical coin versions used in the experiment. Some coin sizes may be similar, and an image can contain glare, overlap, perspective distortion, or partial coins. Ambiguous detections are sent for manual review rather than silently assigned.
