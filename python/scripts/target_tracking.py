import cv2
import numpy as np
import torch
from PIL import Image
from scripts.utils import CNN, get_iou_score, get_prediction


def predict_entity_position(num_tick, current_pos, velocity):
    return current_pos + num_tick * velocity


def track_target(model, current_target, new_image):
    possible_targets = get_prediction(model, image)
    bounding_box1 = [
        (
            current_target[2][1] - current_target[2][3] / 2,
            current_target[2][2] - current_target[2][4] / 2,
        ),
        (
            current_target[2][1] + current_target[2][3] / 2,
            current_target[2][2] + current_target[2][4] / 2,
        ),
    ]

    best_score = -1
    best_target = possible_targets[0]

    for target in possible_targets:
        bounding_box2 = [
            (
                target[2][1] - target[2][3] / 2,
                target[2][2] - target[2][4] / 2,
            ),
            (
                target[2][1] + target[2][3] / 2,
                target[2][2] + target[2][4] / 2,
            ),
        ]
        current_score = get_iou_score(bounding_box1, bounding_box2)

        if current_score > best_score:
            best_score = current_score
            best_target = target

    return best_target

if __name__ == "__main__":
    model = CNN()
    model.load_state_dict(torch.load("models/target_detector.pt", weights_only=True))
    model.eval()

    current_image_path = "frames/tests/tracking/0.png"
    current_image = np.array(Image.open(current_image_path))

    # Sort by detection probability
    possible_targets = get_prediction(model, current_image)

    # Sort by distance
    best_score = possible_targets[0][2][0]
    best_targets = []

    for target in possible_targets:
        if target[2][0] == best_score:
            best_targets.append(target)

    best_targets = sorted(best_targets, key=lambda x: x[2][5])

    # Select the best target
    best_target = best_targets[0]

    annoted_image = cv2.rectangle(
        current_image,
        [
            int(best_target[2][1] - best_target[2][3] / 2),
            int(best_target[2][2] - best_target[2][4] / 2),
        ],
        [
            int(best_target[2][1] + best_target[2][3] / 2),
            int(best_target[2][2] + best_target[2][4] / 2),
        ],
        (255, 0, 0),
        1,
    )
    cv2.imwrite(
        "frames/tests/tracking/annoted_0.png",
        cv2.cvtColor(annoted_image, cv2.COLOR_BGR2RGB),
    )

    for i in range(1, 60):
        image = np.array(Image.open(f"frames/tests/tracking/{i}.png"))
        best_target = track_target(model, best_target, image)
        annoted_image = cv2.rectangle(
                image,
                [
                    int(best_target[2][1] - best_target[2][3] / 2),
                    int(best_target[2][2] - best_target[2][4] / 2),
                ],
                [
                    int(best_target[2][1] + best_target[2][3] / 2),
                    int(best_target[2][2] + best_target[2][4] / 2),
                ],
                (255, 0, 0),
                1,
            )
        cv2.imwrite(
            f"frames/tests/tracking/annoted_{i}.png",
            cv2.cvtColor(annoted_image, cv2.COLOR_BGR2RGB),
        )
