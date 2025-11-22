# YOLOv11 Drogue and Probe Connection Verification

A Streamlit-based application for detecting and tracking drogue and probe connections in aerial refueling videos using YOLOv11 object detection.

## Features

- Real-time object detection using YOLOv11
- Movement tracking of drogue objects
- Video processing with annotated output
- Interactive web interface using Streamlit
- IoU-based object tracking across frames

## Project Structure

Drogue-Probe-Verification/
├── app.py # Main Streamlit application
├── requirements.txt # Python dependencies
├── weights/
│ └── best.pt # Trained YOLOv11 model weights
└── README.md # Project documentation


## Installation

1. **Clone the repository**
git clone https://github.com/vivekcm143/Drogue-Probe-Verification.git
cd Drogue-Probe-Verification

2. **Install dependencies**
pip install -r requirements.txt
## Download model weights

The YOLOv11 model weights (`best.pt`) will be automatically downloaded from Google Drive when you run the application for the first time.

Alternatively, you can manually download the model here:

[Download best.pt from Google Drive](https://drive.google.com/file/d/1NX6bGbMqXnbc93eyax1XxxNwlOWGChDQ/view?usp=sharing)

Place the file in the `weights/` directory:



## Usage

1. **Run the Streamlit app**
   ```
   streamlit run app.py
   ```

2. **Upload a video**
   - Click "Browse files" to upload a video file (mp4, avi, or mov)
   - Supported formats: MP4, AVI, MOV

3. **Start detection**
   - Click "Start Detection" button
   - View real-time processed frames
   - Download the annotated output video

## Model Details

- **Architecture**: YOLOv11
- **Task**: Object detection and tracking
- **Classes**: Drogue, Probe
- **Training**: Custom dataset of aerial refueling videos
- **Framework**: Ultralytics YOLO

## Configuration

You can adjust detection parameters in `app.py`:

```
conf_threshold = 0.5        # Confidence threshold for detections
movement_threshold = 0.3    # Threshold for movement detection
iou_threshold = 0.7         # IoU threshold for object matching
```

## Algorithm

1. **Object Detection**: YOLOv11 detects drogue and probe objects in each frame
2. **Bounding Box Tracking**: Tracks objects across frames using IoU matching
3. **Movement Detection**: Calculates displacement between consecutive frames
4. **Annotation**: Marks moving objects with "MOVING" label

## Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended for faster inference)
- 4GB+ RAM

## Internship Context

This project was developed during an internship at **Aeronautical Development Establishment (DRDO), Bengaluru** under the guidance of **Thogaivani**.

## Technical Implementation

### IoU Calculation
Calculates Intersection over Union to match objects across frames:
```
IoU = Intersection Area / Union Area
```

### Movement Detection
Tracks displacement as percentage of bounding box dimensions:
```
dx = |x1' - x1| / (x2 - x1)
dy = |y1' - y1| / (y2 - y1)
```

## Future Enhancements

- [ ] Real-time webcam support
- [ ] Multi-object tracking
- [ ] Connection verification logic
- [ ] Performance metrics dashboard
- [ ] Export detection logs

## Troubleshooting

**Issue**: Model not found error
- **Solution**: Ensure `best.pt` is in the correct path or update `weights_path` in `app.py`

**Issue**: Slow inference
- **Solution**: Use GPU acceleration or reduce video resolution

**Issue**: Out of memory
- **Solution**: Process smaller video segments or reduce batch size

## License

MIT License

## Author

**Vivek C M**
- GitHub: [@vivekcm143](https://github.com/vivekcm143)
- Education: BE in Artificial Intelligence and Machine Learning, VTU

## Acknowledgments

- Aeronautical Development Establishment (DRDO), Bengaluru
- Mentor: Thogaivani
- Ultralytics YOLOv11 framework

## Contact

For questions or collaboration opportunities, please open an issue or reach out via GitHub.

---

⭐ Star this repository if you find it helpful!
```

## Updated app.py (Model Path Fix)

Update the model path in your `app.py`:

```python
# Change this line:
weights_path = "/content/drive/MyDrive/DrougenprobeTrained/runs/detect/train/weights/best.pt"

# To this (relative path):
weights_path = "weights/best.pt"
```

## Folder Structure for GitHub

```
Drogue-Probe-Verification/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── weights/
    └── best.pt  (your model file)
```

## Create .gitignore

Create a `.gitignore` file to exclude unnecessary files:

```
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/

# Streamlit
.streamlit/

# Temporary files
*.tmp
temp*.mp4
temp*.avi

# Model weights (if too large)
# weights/best.pt

# IDE
.vscode/
.idea/
*.swp
```

## Next Steps

1. Create a `weights/` folder in your project
2. Copy `best.pt` to the `weights/` folder (or set up external hosting)
3. Create `requirements.txt` with the content above
4. Create `README.md` with the content above
5. Create `.gitignore` with the content above
6. Update the model path in `app.py` to `"weights/best.pt"`
7. Follow the Git commands from earlier to push to GitHub

Would you like me to help you modify the README further or assist with uploading the model?