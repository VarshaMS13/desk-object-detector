import streamlit as st
import requests
from PIL import Image
import numpy as np
import cv2

API_URL = "http://127.0.0.1:8000/predict"

st.title("Object Detection System")
st.write("Upload an image to detect objects")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    # Load image
    image = Image.open(uploaded_file)
    image_np = np.array(image)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("Detect Objects"):

        files = {
            "file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)
        }

        try:
            response = requests.post(API_URL, files=files)

            if response.status_code == 200:

                result = response.json()

                st.subheader("JSON Output")
                st.json(result)

                # Draw bounding boxes
                if "detections" in result:

                    for detection in result["detections"]:

                        label = detection["class"]
                        confidence = detection["confidence"]

                        x1 = int(detection["bbox"]["x1"])
                        y1 = int(detection["bbox"]["y1"])
                        x2 = int(detection["bbox"]["x2"])
                        y2 = int(detection["bbox"]["y2"])

                        text = f"{label} {confidence:.2f}"

                        cv2.rectangle(image_np, (x1, y1), (x2, y2), (0,255,0), 2)

                        cv2.putText(
                            image_np,
                            text,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0,255,0),
                            2
                        )

                    st.subheader("Detection Result")
                    st.image(image_np, use_column_width=True)

            else:
                st.error(f"API Error: {response.status_code}")
                st.text(response.text)

        except Exception as e:
            st.error("Could not connect to the API server")
            st.text(str(e))