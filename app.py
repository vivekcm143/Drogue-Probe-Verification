import streamlit as st
import cv2
import tempfile
import numpy as np
from ultralytics import YOLO  # For YOLOv11 inference
import os
import gdown

# Google Drive shared link (must use gdown format)
model_url = "https://drive.google.com/uc?id=1NX6bGbMqXnbc93eyax1XxxNwlOWGChDQ"
model_path = "weights/best.pt"

if not os.path.exists(model_path):
    os.makedirs("weights", exist_ok=True)
    print("Downloading model weights...")
    gdown.download(model_url, model_path, quiet=False)

# Initialize the YOLO model
@st.cache_resource  # Cache the model for faster inference
def load_model(weights_path: str):
    weights_path = model_path
    model = load_model(weights_path)

    """
    Load the YOLO model from the given weights path.
    """
    return YOLO(weights_path)

# Function to perform object detection
def detect_objects(model, frame: np.ndarray, conf_threshold=0.5):
    """
    Perform object detection using the YOLO model.
    Args:
        model: Loaded YOLO model.
        frame: A single video frame in NumPy array format.
        conf_threshold: Confidence threshold for filtering detections.
    Returns:
        List of detections in the format [(class_name, bbox), ...].
    """
    results = model.predict(frame, conf=conf_threshold)  # Perform inference
    detections = []
    for result in results[0].boxes:
        class_id = int(result.cls)
        bbox = result.xyxy[0].tolist()  # Bounding box [x1, y1, x2, y2]
        detections.append((model.names[class_id], bbox))
    return detections

# Function to calculate IoU
def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    """
    x1, y1, x2, y2 = box1
    x1_p, y1_p, x2_p, y2_p = box2

    xi1, yi1 = max(x1, x1_p), max(y1, y1_p)
    xi2, yi2 = min(x2, x2_p), min(y2, y2_p)

    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    inter_area = inter_width * inter_height

    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x2_p - x1_p) * (y2_p - y1_p)

    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0

# Function to detect movement based on bounding box displacement
def is_moving(prev_box, curr_box, movement_threshold=0.3, iou_threshold=0.7):
    """
    Determine whether the object is moving based on bounding box displacement.
    """
    iou = calculate_iou(prev_box, curr_box)
    if iou < iou_threshold:
        return False

    # Calculate movement threshold
    x1, y1, x2, y2 = prev_box
    x1_p, y1_p, x2_p, y2_p = curr_box

    dx = abs(x1_p - x1) / (x2 - x1)
    dy = abs(y1_p - y1) / (y2 - y1)

    return dx > movement_threshold or dy > movement_threshold

# Streamlit frontend
st.title("YOLOv11 Object Detection and Movement Tracking")
st.write("Upload a video to detect objects and monitor the movement of specified object classes.")

# Path to the trained model weights
weights_path = "/content/drive/MyDrive/DrougenprobeTrained/runs/detect/train/weights/best.pt"
model = load_model(weights_path)

# Video uploader
uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

if uploaded_video is not None:
    # Save the uploaded file to a temporary file
    temp_video_file = tempfile.NamedTemporaryFile(delete=False)
    temp_video_file.write(uploaded_video.read())
    temp_video_file.close()

    # Video capture
    cap = cv2.VideoCapture(temp_video_file.name)

    # Video writer to save processed output
    temp_output_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(temp_output_file.name, fourcc, fps, (frame_width, frame_height))

    stframe = st.empty()  # For displaying video frames in Streamlit

    detect_button = st.button("Start Detection")
    if detect_button:
        prev_bounding_boxes = {}  # Store previous bounding boxes

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Perform object detection
            detections = detect_objects(model, frame)

            for obj_class, bbox in detections:
                x1, y1, x2, y2 = map(int, bbox)
                if obj_class == "drouge":  # Change to your target class name
                    # Check movement if we have a previous bounding box for "drouge"
                    if obj_class in prev_bounding_boxes:
                        prev_bbox = prev_bounding_boxes[obj_class]
                        if is_moving(prev_bbox, bbox):
                            cv2.putText(frame, "MOVING", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                    # Update the previous bounding box for this class
                    prev_bounding_boxes[obj_class] = bbox

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, obj_class, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            # Write frame to output video
            out.write(frame)

            # Display frame in Streamlit
            stframe.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

        cap.release()
        out.release()

        # Display processed video
        st.video(temp_output_file.name)