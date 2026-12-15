import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18

import cv2
from PIL import Image
from pathlib import Path
from collections import deque, Counter
import pandas as pd
import time

# Device configuration
device = torch.device("cpu")

# Directory configuration
PROJECT_PATH = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_PATH / "checkpoints"
DEMO_PATH = PROJECT_PATH / "demo"

# File configuration
MODEL_PATH = CHECKPOINT_PATH / "resnet18_best.pth"
VIDEO_PATH = DEMO_PATH / "demo_input.mp4"

# Model configuration
IMAGE_SIZE = 224
NUM_CLASSES = 11
PREDICTION_FPS = 5

CLASS_NAMES = [
    "P1_win_screen",
    "P2_win_screen",
    "character_select",
    "controller_setup",
    "gameplay",
    "main_menu",
    "other",
    "rule_selection",
    "smash_menu",
    "stage_selection",
    "vs_screen"
]

# Same transformations done during training
image_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Loading the model
# In this case, we are using a ResNet18 model because it yielded better results.

# Load model architecture
model = resnet18(weights=None)

# Replace classification layer
model.fc = nn.Linear(
    model.fc.in_features,
    NUM_CLASSES
)

# Load trained weights
model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

model = model.to(device)
model.eval()

print("ResNet18 loaded successfully.")
print(f"Device: {device}")
print(f"Number of classes: {NUM_CLASSES}")

# Video

# Open input video
cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Could not open input video.")

# Get video properties
video_fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if video_fps <= 0:
    cap.release()
    raise RuntimeError("Invalid video FPS.")

video_duration = frame_count / video_fps

print("\nVideo information:")
print(f"FPS: {video_fps:.2f}")
print(f"Total frames: {frame_count}")
print(f"Resolution: {frame_width} x {frame_height}")
print(f"Duration: {video_duration:.2f} seconds")

cap.release()


# Classify an individual video frame
def classify_frame(frame):

    # Convert OpenCV BGR image to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Convert NumPy array to PIL image
    image = Image.fromarray(rgb_frame)

    # Apply image preprocessing
    image = image_transforms(image)

    # Add batch dimension
    image = image.unsqueeze(0).to(device)

    # Perform inference
    with torch.inference_mode():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_class = torch.max(
            probabilities, dim=1
        )

    class_name = CLASS_NAMES[predicted_class.item()]
    confidence = confidence.item()

    return class_name, confidence

# Reopen input video
cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Could not reopen input video.")

# Calculate frame sampling interval
frame_interval = max(1, round(video_fps / PREDICTION_FPS))

frame_index = 0
prediction_count = 0

# Temporal smoothing configuration
CONFIDENCE_THRESHOLD = 0.80

# Class name: (buffer size, required votes)
SMOOTHING_CONFIG = {
    "P1_win_screen":    (10, 9),
    "P2_win_screen":    (10, 9),
    "character_select": (5, 3),
    "controller_setup": (5, 3),
    "gameplay":         (5, 4),
    "main_menu":        (5, 3),
    "other":            (3, 2),
    "rule_selection":   (5, 3),
    "smash_menu":       (5, 3),
    "stage_selection":  (5, 3),
    "vs_screen":       (3, 2)
}

MAX_BUFFER_SIZE = max(
    config[0] for config in SMOOTHING_CONFIG.values()
)

# Apply class-specific temporal smoothing
def smooth_prediction(class_name, confidence,
                      prediction_buffer, confirmed_state):

    # Add prediction to buffer
    if confidence >= CONFIDENCE_THRESHOLD:
        prediction_buffer.append(class_name)
    else:
        prediction_buffer.append(None)
        return confirmed_state

    # Get smoothing requirements for predicted class
    buffer_size, required_votes = SMOOTHING_CONFIG[class_name]

    # Wait until enough predictions are available
    if len(prediction_buffer) < buffer_size:
        return confirmed_state

    # Select the most recent predictions
    recent_predictions = list(prediction_buffer)[-buffer_size:]

    # Count votes for each class
    votes = Counter(recent_predictions)

    # Confirm state if enough votes are available
    if votes[class_name] >= required_votes:
        return class_name

    # Otherwise, maintain previous confirmed state
    return confirmed_state

# Draw prediction information on video frame
def draw_overlay(frame, class_name, confidence,
                 confirmed_state, timestamp,
                 recording, event_message):

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Create transparent background
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (20, 20),
        (1000, 350),
        (0, 0, 0),
        -1
    )

    cv2.addWeighted(
        overlay, 0.75,
        frame, 0.25,
        0, frame
    )

    # Project title
    cv2.putText(
        frame,
        "SmashML | ResNet18",
        (45, 65),
        font, 1.1,
        (255, 255, 255), 2
    )

    # Raw prediction
    cv2.putText(
        frame,
        f"Raw prediction: {class_name}",
        (45, 125),
        font, 1.0,
        (255, 255, 255), 2
    )

    # Confidence color
    if confidence >= CONFIDENCE_THRESHOLD:
        confidence_color = (0, 255, 0)
    else:
        confidence_color = (0, 165, 255)

    cv2.putText(
        frame,
        f"Confidence: {confidence:.2%}",
        (45, 180),
        font, 1.0,
        confidence_color, 2
    )

    # Confirmed state
    cv2.putText(
        frame,
        f"Confirmed state: {confirmed_state}",
        (45, 240),
        font, 1.0,
        (0, 255, 0), 2
    )

    # Video timestamp
    cv2.putText(
        frame,
        f"Timestamp: {timestamp:.2f}s",
        (45, 305),
        font, 0.9,
        (255, 255, 255), 2
    )

    # Simulated recording indicator
    if recording:

        cv2.circle(
            frame,
            (frame.shape[1] - 410, 60),
            12,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            frame,
            "REC (SIMULATED)",
            (frame.shape[1] - 380, 70),
            font, 0.9,
            (0, 0, 255), 2
        )

    # Display latest automation event
    if event_message:

        cv2.rectangle(
            frame,
            (20, frame.shape[0] - 100),
            (frame.shape[1] - 20, frame.shape[0] - 20),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            event_message,
            (45, frame.shape[0] - 50),
            font, 0.9,
            (0, 255, 255), 2
        )

    return frame

# Generate simulated automation events
def handle_state_change(previous_state,
                        confirmed_state,
                        recording):

    events = []

    # Start recording when gameplay is confirmed
    if confirmed_state == "gameplay" and not recording:

        recording = True

        events.append(
            "START_RECORDING"
        )

    # Detect winner only during an active recording
    elif recording:

        if confirmed_state == "P1_win_screen":

            events.append(
                "PLAYER_1_WIN_DETECTED"
            )

            events.append(
                "STOP_RECORDING"
            )

            recording = False

        elif confirmed_state == "P2_win_screen":

            events.append(
                "PLAYER_2_WIN_DETECTED"
            )

            events.append(
                "STOP_RECORDING"
            )

            recording = False

    return recording, events

# Initialize temporal smoothing
prediction_buffer = deque(maxlen=MAX_BUFFER_SIZE)
confirmed_state = "unknown"

# Store predictions for later analysis
prediction_records = []

# Initialize automation state
recording = False
event_message = ""
event_records = []

# Initialize latest raw prediction
class_name = "unknown"
confidence = 0.0

# Configure output video
OUTPUT_VIDEO_PATH = DEMO_PATH / "demo_output.mp4"

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO_PATH),
    fourcc,
    video_fps,
    (frame_width, frame_height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")

# Count confirmed state changes
state_change_count = 0

start_time = time.perf_counter()

print("\nProcessing video...")
print(f"Frame interval: {frame_interval}\n")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    timestamp = frame_index / video_fps

    # Classify selected frames
    if frame_index % frame_interval == 0:

        class_name, confidence = classify_frame(frame)

        prediction_count += 1

        # Store previous confirmed state
        previous_state = confirmed_state

        # Apply temporal smoothing
        confirmed_state = smooth_prediction(
            class_name,
            confidence,
            prediction_buffer,
            confirmed_state
        )

        # Detect confirmed state changes
        state_changed = confirmed_state != previous_state

        if state_changed:

            state_change_count += 1

            print(
                f"[{timestamp:7.2f}s] "
                f"{previous_state} --> {confirmed_state}"
            )

            # Generate simulated automation events
            recording, events = handle_state_change(
                previous_state,
                confirmed_state,
                recording
            )

            for event in events:

                print(f"    [EVENT] {event}")

                event_records.append({
                    "timestamp": timestamp,
                    "event": event
                })

            # Update displayed event message
            if events:
                event_message = (
                    "SIMULATED: " + " | ".join(events)
                )

        # Store raw and confirmed predictions
        prediction_records.append({
            "frame_index": frame_index,
            "timestamp": timestamp,
            "raw_prediction": class_name,
            "confidence": confidence,
            "confirmed_state": confirmed_state,
            "state_changed": state_changed,
            "recording": recording
        })

    # Draw overlay on every video frame
    frame = draw_overlay(
        frame,
        class_name,
        confidence,
        confirmed_state,
        timestamp,
        recording,
        event_message
    )

    # Write annotated frame to output video
    writer.write(frame)

    frame_index += 1

cap.release()
writer.release()

elapsed_time = time.perf_counter() - start_time

print("\nVideo processing completed.")
print(f"Total predictions: {prediction_count}")
print(f"Processing time: {elapsed_time:.2f} seconds")
print(f"Video duration: {video_duration:.2f} seconds")
print(f"Processing speed: {video_duration / elapsed_time:.2f}x")


# Export prediction records
predictions_df = pd.DataFrame(prediction_records)

predictions_df.to_csv(
    DEMO_PATH / "predictions.csv",
    index=False
)

print(f"Confirmed state changes: {state_change_count}")
print("Predictions saved successfully.")

# Export simulated automation events
events_df = pd.DataFrame(
    event_records,
    columns=["timestamp", "event"]
)

events_df.to_csv(
    DEMO_PATH / "events.csv",
    index=False
)

print(f"Total automation events: {len(event_records)}")
print(f"Annotated video saved to: {OUTPUT_VIDEO_PATH}")
print("Automation events saved successfully.")