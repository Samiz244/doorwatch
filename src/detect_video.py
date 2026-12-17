"""DoorWatch: detect activity in a video and save an annotated copy."""

# Import tools for CLI arguments, counting detections, file paths, OpenCV video I/O, and YOLO
import argparse
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

# Set the YOLO model file, target COCO class IDs (person, car, cat, dog), and minimum confidence
MODEL_NAME = "yolo26n.pt"
TARGET_CLASSES = [0, 2, 15, 16]  # person, car, cat, dog (COCO class ids)
CONFIDENCE = 0.40
CAMERA_INDEX= 0

def detect_video(input_path: Path, output_path: Path) -> Counter:
    # Stop early if the input video file does not exist
    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")

    # Create the output directory if needed and load the YOLO model into memory
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(MODEL_NAME)

    # Open the input video briefly to verify it is readable and grab its FPS and dimensions
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()

    # Set up the output video writer using the original video's FPS and dimensions
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")

    # Stream frames through YOLO, tally detected classes, and write each annotated frame to the new video
    counts = Counter()
    frames = 0
    try:
        results = model.predict(
            source=str(input_path),
            classes=TARGET_CLASSES,
            conf=CONFIDENCE,
            stream=True,
            verbose=False,
        )
        for result in results:
            frames += 1
            for class_id in result.boxes.cls.tolist():
                counts[result.names[int(class_id)]] += 1
            writer.write(result.plot())
    finally:
        # Always close and finalize the output video file, even if an error occurs
        writer.release()

    # Ensure at least one frame was processed, then print and return the summary
    if frames == 0:
        raise RuntimeError(f"No frames were read from: {input_path}")

    print(f"Frames processed: {frames}")
    print(f"Detections by class: {dict(counts)}")
    print(f"Annotated video saved to: {output_path}")
    return counts


def main() -> None:
    # Read the input and output video paths from the terminal command and run detection
    parser = argparse.ArgumentParser(description="Run DoorWatch detection on a video.")
    parser.add_argument("input", type=Path, help="Input video path")
    parser.add_argument("output", type=Path, help="Annotated output video path")
    args = parser.parse_args()
    detect_video(args.input, args.output)


# Run main() only when this file is executed directly from the terminal
if __name__ == "__main__":
    main()