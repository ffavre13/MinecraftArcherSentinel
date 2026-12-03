import cv2
import numpy as np
import torch
from PIL import Image
from scripts.points_2d_to_3d import transform_2d_to_3d
from scripts.utils import CNN, get_best_prediction, get_iou_score, get_prediction


def get_entity_next_position(num_tick, current_pos, velocity):
    return current_pos + num_tick * velocity


def predict_entity_position(
    entity_before, entity_now, yaw_before, yaw_now, pitch_before, pitch_now, tick
):
    entity_pos_before = transform_2d_to_3d(
        [entity_before[1], entity_before[2]], entity_before[5], yaw_before, pitch_before
    )
    entity_pos_now = transform_2d_to_3d(
        [entity_now[1], entity_now[2]], entity_now[5], yaw_now, pitch_now
    )
    velocity = entity_pos_now - entity_pos_before

    predicted_position = get_entity_next_position(tick, entity_pos_now, velocity)
    return predicted_position


def track_target(model, current_target, new_image):
    possible_targets = get_prediction(model, new_image)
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

    # Select the best target
    best_target = get_best_prediction(possible_targets)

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

    yaw = -60
    pitch = 3.2
    last_target = best_target

    for i in range(1, 60):
        # Write tracking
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

        # Predicte next position
        current_position = transform_2d_to_3d(
            [best_target[2][1], best_target[2][2]], best_target[2][5], yaw, pitch
        )
        print(i)
        print("current_position:", current_position)
        predicted_position = predict_entity_position(last_target[2], best_target[2], yaw, yaw, pitch, pitch, 1)
        print("predicted_position:", predicted_position)
        last_target = best_target