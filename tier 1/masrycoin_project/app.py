from __future__ import annotations

from pathlib import Path
from urllib.request import Request, urlopen
import cv2
import pandas as pd
import streamlit as st
from coin_vision import DENOMINATIONS, analyze_image, decode_image, encode_png, summarize_detections

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
DEMO_IMAGE = ASSETS / "egyptian_coins_demo.jpg"
DEMO_URL = "https://upload.wikimedia.org/wikipedia/commons/b/b1/1EGP.jpg"

st.set_page_config(
    page_title="MasryCoin Vision | Egyptian Coin Counter",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: linear-gradient(180deg, #f7f8fb 0%, #eef2f6 100%); }
      .block-container { padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1400px; }
      .hero { background: linear-gradient(120deg, #102b3f 0%, #176b62 100%); padding: 1.5rem 1.8rem; border-radius: 20px; color: white; margin-bottom: 1.2rem; }
      .hero h1 { color: white; margin: 0; font-size: 2.35rem; }
      .hero p { color: #d8e8e7; margin: .45rem 0 0 0; font-size: 1.02rem; }
      .metric-card { background: white; border: 1px solid #e5eaf0; padding: 1rem 1.1rem; border-radius: 16px; box-shadow: 0 4px 16px rgba(16,43,63,.05); }
      .metric-label { color: #64748b; font-size: .82rem; margin-bottom: .3rem; }
      .metric-value { color: #102b3f; font-size: 1.65rem; font-weight: 750; }
      .small-note { color: #64748b; font-size: .86rem; }
      div[data-testid="stMetric"] { background: white; border: 1px solid #e5eaf0; padding: .75rem 1rem; border-radius: 14px; }
      .stButton button { border-radius: 10px; font-weight: 650; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🪙 MasryCoin Vision</h1>
      <p>Smart Egyptian currency coin counter & sorter — detect, classify, count, and calculate in EGP.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write(
    "Upload a clear top-down photo of Egyptian coins. The app uses **Gaussian blur, Hough Circle Transform, "
    "size calibration, and a color-based bimetallic check** to identify coins and calculate their total value."
)

with st.sidebar:
    st.header("⚙️ Detection settings")
    st.caption("Tune these settings to match the camera distance, coin size, and lighting in your photograph.")

    st.subheader("Circle detection")
    min_radius = st.slider("Minimum coin radius (pixels)", 8, 180, 22, 1)
    max_radius_default = max(180, min_radius + 5)
    max_radius_default = min(350, max_radius_default)
    max_radius = st.slider("Maximum coin radius (pixels)", max(30, min_radius + 5), 350, max_radius_default, 1)
    min_distance = st.slider("Minimum distance between coin centers", 10, 300, 65, 5)
    hough_param1 = st.slider("Hough edge threshold", 40, 220, 115, 5)
    hough_param2 = st.slider("Hough detection sensitivity", 10, 80, 32, 1)

    st.divider()
    st.subheader("📏 Size calibration")
    pixels_per_mm = st.slider(
        "Pixels per millimeter",
        min_value=0.5,
        max_value=20.0,
        value=4.0,
        step=0.1,
        help="Measure a known coin's diameter in the image. Divide its pixel diameter by its real diameter in mm.",
    )
    diameter_25p = st.number_input("25-piastre reference diameter (mm)", 10.0, 35.0, 21.0, 0.5)
    diameter_50p = st.number_input("50-piastre reference diameter (mm)", 10.0, 35.0, 25.0, 0.5)
    tolerance = st.slider("Diameter tolerance (mm)", 0.5, 5.0, 2.2, 0.1)

    st.divider()
    st.caption("Tip: keep coins separated, place the camera parallel to the table, and avoid strong reflections.")

source_col1, source_col2 = st.columns([1.5, 1])
with source_col1:
    uploaded = st.file_uploader("Upload a coin photo", type=["jpg", "jpeg", "png"], help="Use JPG or PNG. A clear overhead photo works best.")
with source_col2:
    st.markdown("**Need a real sample photo?**")
    st.markdown("The project includes a Wikimedia Commons photo source. Use the button below to fetch it when you are online.")
    if st.button("Load real Egyptian coin demo photo", use_container_width=True):
        try:
            ASSETS.mkdir(parents=True, exist_ok=True)
            req = Request(DEMO_URL, headers={"User-Agent": "MasryCoinVision/1.0 (educational project)"})
            with urlopen(req, timeout=20) as response:
                photo_bytes = response.read()
            DEMO_IMAGE.write_bytes(photo_bytes)
            st.session_state["demo_image_bytes"] = photo_bytes
            st.success("Real sample photo loaded. Click Analyze coins below.")
        except Exception as exc:
            st.error(f"Could not download the demo photo. Check your internet connection. Details: {exc}")

image_bytes = None
image_name = ""
if uploaded is not None:
    image_bytes = uploaded.getvalue()
    image_name = uploaded.name
elif "demo_image_bytes" in st.session_state:
    image_bytes = st.session_state["demo_image_bytes"]
    image_name = "egyptian_coins_demo.jpg"
elif DEMO_IMAGE.exists():
    image_bytes = DEMO_IMAGE.read_bytes()
    image_name = DEMO_IMAGE.name

if image_bytes:
    try:
        original = decode_image(image_bytes)
        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("Original photograph")
            st.image(cv2.cvtColor(original, cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(image_name)
        with right:
            st.subheader("Detection preview")
            st.info("Run the detector to draw circles and denomination labels around detected coins.")

        analyze_clicked = st.button("🔍 Analyze coins", type="primary", use_container_width=True)
        if analyze_clicked:
            with st.spinner("Detecting and classifying coins..."):
                detections, annotated = analyze_image(
                    original,
                    pixels_per_mm=pixels_per_mm,
                    min_radius=min_radius,
                    max_radius=max_radius,
                    min_distance=min_distance,
                    param1=hough_param1,
                    param2=hough_param2,
                    diameter_25p_mm=float(diameter_25p),
                    diameter_50p_mm=float(diameter_50p),
                    tolerance_mm=float(tolerance),
                )
                st.session_state["detections"] = [d.to_dict() for d in detections]
                st.session_state["annotated_png"] = encode_png(annotated)
                st.session_state["active_image_name"] = image_name
                st.session_state["active_source_bytes"] = image_bytes

        if st.session_state.get("active_image_name") == image_name and "detections" in st.session_state:
            detection_rows = st.session_state["detections"]
            annotated_bytes = st.session_state["annotated_png"]
            with right:
                st.image(annotated_bytes, use_container_width=True)
                st.download_button(
                    "⬇️ Download annotated image",
                    data=annotated_bytes,
                    file_name="masrycoin_annotated.png",
                    mime="image/png",
                    use_container_width=True,
                )

            st.divider()
            st.subheader("Recognition results")
            if not detection_rows:
                st.warning("No coin circles were detected. Try lowering the Hough sensitivity, adjusting the radius range, or uploading a brighter top-down image.")
            else:
                st.write("Review the detected coins below. You can correct any denomination before calculating the final total.")
                options = list(DENOMINATIONS.keys())
                overrides = {}
                cols = st.columns(3)
                for i, row in enumerate(detection_rows):
                    default = row["denomination"] if row["denomination"] in options else "Needs Review"
                    with cols[i % 3]:
                        st.markdown(f"**Coin #{row['coin_id']}**")
                        st.caption(f"Diameter: {row['diameter_mm'] or '—'} mm · confidence: {row['confidence']:.0%}")
                        current = st.selectbox(
                            "Correct denomination",
                            options,
                            index=options.index(default),
                            key=f"coin_override_{image_name}_{row['coin_id']}",
                            label_visibility="collapsed",
                        )
                        overrides[row["coin_id"]] = current

                from coin_vision import CoinDetection
                detections = [CoinDetection(**row) for row in detection_rows]
                summary = summarize_detections(detections, overrides=overrides)

                metric_cols = st.columns(3)
                metric_cols[0].metric("Coins detected", summary["coin_count"])
                metric_cols[1].metric("Total value", f"EGP {summary['total']:.2f}")
                metric_cols[2].metric("Needs review", summary["review_count"])

                st.subheader("Denomination breakdown")
                count_df = pd.DataFrame(
                    [{"Denomination": name, "Number of coins": count} for name, count in summary["counts"].items()]
                )
                st.bar_chart(count_df.set_index("Denomination"), use_container_width=True)
                result_df = pd.DataFrame(summary["rows"])
                st.dataframe(result_df, use_container_width=True, hide_index=True)

                csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "⬇️ Download counting report (CSV)",
                    data=csv_bytes,
                    file_name="masrycoin_counting_report.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                st.caption("The one-pound visual check is a simple bimetallic appearance cue, not a counterfeit detector. Always review uncertain results.")
    except Exception as exc:
        st.error(f"Could not process this image: {exc}")
else:
    st.info("Upload a photo above or load the real Egyptian coin demo photo. The app is ready to analyze it.")
    st.markdown("**Photo tips:** use a plain contrasting surface, keep all coins fully visible, leave a little space between coins, and photograph from directly above.")

with st.expander("ℹ️ How the project works"):
    st.markdown(
        """
        1. **Preprocessing:** convert the image to grayscale, apply CLAHE, and reduce noise with median blur.
        2. **Coin detection:** use OpenCV `HoughCircles` to find circular boundaries.
        3. **Calibration:** convert detected pixel diameters into millimeters using the pixels-per-mm setting.
        4. **Classification:** compare calibrated size against configured coin references; inspect center-versus-rim color difference as a bimetallic cue.
        5. **Counting and sorting:** group coins by denomination and calculate the total in Egyptian pounds.
        6. **Human review:** let the user correct ambiguous detections and export a CSV report.

        **Important:** Egyptian coin designs and physical sizes can vary. Size values in the sidebar are editable starting references, not universal measurements. Measure the exact coins used in your experiment and calibrate the app before reporting accuracy.
        """
    )
