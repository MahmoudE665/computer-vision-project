# MasryCoin Vision 🇪🇬

**Egyptian Currency Coin Counter & Sorter Using Computer Vision**  
Course: CSE381 / CSE5635 Computer Vision  
Catalog topic: Project 4 — Egyptian Currency Coin Counter & Sorter (Tier 1)

MasryCoin Vision is a Python + OpenCV application that detects circular coins in a photograph, estimates their diameters, classifies them using calibrated size ranges and a simple bimetallic appearance cue, counts each denomination, and calculates the total value in Egyptian pounds (EGP).

## Features

- Upload JPG, JPEG, or PNG photographs.
- Grayscale conversion, CLAHE, and median-blur preprocessing.
- Coin detection using OpenCV `HoughCircles`.
- Pixel-to-millimeter size calibration.
- Size-based denomination classification for 25 piastres and 50 piastres.
- Center-versus-rim color analysis as an additional cue for the bimetallic one-pound coin.
- Manual correction for uncertain or incorrectly classified coins.
- Annotated image export and CSV counting report.
- A real Egyptian coin photograph is available from Wikimedia Commons through the included downloader.

## Requirements

- Windows 10/11, macOS, or Linux
- Python 3.10 or newer
- Internet access for the first-time photo download and package installation

## Quick start (Windows)

1. Extract the ZIP file.
2. Open the extracted `masrycoin_project` folder.
3. Double-click `run_windows.bat`.
4. Wait for the dependencies to install. The script downloads the real sample coin photo and opens the Streamlit application in your browser.

## Manual installation

Open a terminal inside this project folder and run:

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

Install the packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download the real sample photo:

```bash
python download_demo_photo.py
```

Run the application:

```bash
streamlit run app.py
```

## How to use the application

1. Upload a clear, top-down photograph of Egyptian coins, or use the demo-photo button.
2. Adjust the minimum and maximum circle radius if the coins are not detected.
3. Set **pixels per millimeter**. Measure one known coin's diameter in the image (in pixels), then divide by its real diameter in millimeters.
4. Adjust the reference diameters in the sidebar to match the exact coin versions used in your experiment.
5. Click **Analyze coins**.
6. Review the circle overlays and correct any denomination using the dropdowns.
7. Read the total EGP value and denomination breakdown.
8. Download the annotated image and CSV report.

## Computer-vision pipeline

```text
Input photograph
      |
      v
Grayscale conversion + CLAHE + median blur
      |
      v
Hough Circle Transform (coin localization)
      |
      v
Circle radius measurement
      |
      v
Pixel-to-mm calibration
      |
      +-----------------------------+
      |                             |
      v                             v
Diameter comparison          Center/rim color comparison
      |                             |
      +--------------+--------------+
                     |
                     v
            Denomination decision
                     |
                     v
       Manual review / correction
                     |
                     v
        Count + total EGP value
                     |
                     v
         Annotated image + CSV
```

## Project structure

```text
masrycoin_project/
├── app.py                      # Streamlit user interface
├── coin_vision.py               # OpenCV detection and classification logic
├── download_demo_photo.py       # Downloads the real Wikimedia coin photo
├── requirements.txt             # Python dependencies
├── run_windows.bat              # One-click Windows setup and launch
├── README.md                    # This guide
├── ASSET_ATTRIBUTION.md         # Photo sources and license details
├── assets/
│   ├── real_egyptian_coins_photo.html # Opens the real photo online
│   ├── README.txt               # Demo-photo download note
│   └── .gitkeep                 # Downloaded photo is stored here
└── tests/
    └── test_coin_vision.py      # Basic unit tests
```

## Accuracy notes and limitations

- The catalog's baseline method is Gaussian blur, `HoughCircles`, radius-based denomination binning, reference-object calibration, and total-value computation. This project implements that baseline.
- Coin diameter alone is not always enough to distinguish denominations or coin versions. The app therefore uses a bimetallic center/rim appearance cue for one-pound coins and asks for manual review when a match is uncertain.
- The default reference diameters (21 mm and 25 mm) are starting values only. Verify the exact coins used in your experiment and update the sidebar before evaluating results.
- Hough circle detection works best with coins that are separated, fully visible, photographed from above, and placed on a contrasting surface. Overlapping coins, strong glare, shadows, and perspective distortion can reduce accuracy.
- The bimetallic check is a simple visual feature, not a bank-grade authentication method.
- The included Wikimedia photograph is a real photograph for reference/demo purposes; it is not a controlled benchmark dataset. For project evaluation, capture your own images across multiple lighting conditions and arrangements, then label the ground truth.

## Suggested evaluation

Create a labeled test set with:

- Different denominations and coin versions.
- Different coin counts and arrangements.
- Different distances and lighting conditions.
- Separated and partially overlapping coins.

Report:

- Coin detection precision/recall.
- Denomination classification accuracy.
- Counting error per denomination.
- Absolute error in the final EGP total.

## Based on the course catalog

Project 4 in the CSE381/CSE5635 Computer Vision Capstone & Portfolio Project Catalog proposes Gaussian blur → HoughCircles → radius-based denomination binning (calibrated against a known reference object) → total value computation. Its suggested stretch goal is a color/texture check for similarly sized denominations.
