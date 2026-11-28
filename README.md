# Waste Detection and Classification

Real-time waste detection with YOLOv8. A YOLOv8s model, fine-tuned on a garbage dataset
from Kaggle, finds items of waste in images, videos or a live webcam feed and labels each
one with its material type.

## What it detects

44 classes of household and industrial waste, for example:

| Plastics | Paper | Metal | Other |
| --- | --- | --- | --- |
| Plastic bottle, bag, cup, caps, toys | Cardboard, paper cups, paper bag | Aluminum can, tin, scrap metal | Glass bottle, ceramic, textile |
| Stretch film, zip plastic bag | Tetra pack, postal packaging | Foil, iron utensils | Organic, wood, electronics |

The full list is stored in the model weights (`model.names`).

## Repository

| File | What it is |
| --- | --- |
| `trash-detection.ipynb` | Inference code: the `Classification` helper class and a demo |
| `best.pt` | Fine-tuned weights, best checkpoint |
| `last.pt` | Fine-tuned weights, last epoch |

## Quick start

```bash
pip install ultralytics opencv-python matplotlib
```

```python
from ultralytics import YOLO

model = YOLO("best.pt")
results = model.predict("your_image.jpg")
results[0].show()
```

The notebook wraps this in a `Classification` class:

| Method | Input | Output |
| --- | --- | --- |
| `predict_image(image)` | Image path or array | Image with labelled boxes, inference time |
| `predict_multiple(path)` | Folder of images | Grid of results, saved as `output.png` |
| `predict_video(video_path, output_path)` | Video file | Annotated `.mp4` |
| `process_stream(input_stream=0)` | Webcam index or stream URL | Live window. Press `q` to stop. |

## Built with

[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) · PyTorch · OpenCV
