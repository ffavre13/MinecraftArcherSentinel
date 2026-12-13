import cv2
import numpy as np
import torch
from PIL import Image
from scripts.points_2d_to_3d import transform_2d_to_3d
from scripts.utils import (
    CNN,
    get_best_prediction,
    get_bounding_box,
    get_dist_score,
    get_prediction,
)


def get_entity_next_position(num_tick, current_pos, velocity):
    """
    Get the entity new position in n ticks using current position and velocity
    """
    return current_pos + num_tick * velocity


def track_target(
    model, current_3d_pos, new_image, max_dist, yaw, pitch, player_pos=None
):
    """
    Track the target on a new frame. Return the target and the best 3d position if the target is detected else None
    """
    # Detect possible target on the new image
    possible_targets = get_prediction(model, new_image)

    # Compute 3D position relative to player position
    if player_pos is None:
        player_pos = np.array([0, 0, 0])

    best_score = max_dist
    best_target = None
    best_3d_pos = None

    # Find the tracked target among possible target
    for target in possible_targets:
        # Get target 3d pos
        target_3d_pos = transform_2d_to_3d(
            [target[2][1], target[2][2]], target[2][5], yaw, pitch, player_pos
        )

        # Get distance between current 3d pos and detected target 3d pos
        current_score = get_dist_score(
            current_3d_pos,
            target_3d_pos,
        )

        # Update best target
        if current_score < best_score:
            best_score = current_score
            best_target = target[2]
            best_3d_pos = target_3d_pos

    return best_target, best_3d_pos


if __name__ == "__main__":
    # Load the model
    model = CNN()
    model.load_state_dict(torch.load("models/target_detector.pt", weights_only=True))
    model.eval()

    current_image_path = "frames/tests/tracking/0.png"
    current_image = np.array(Image.open(current_image_path))

    # Sort by detection probability
    possible_targets = get_prediction(model, current_image)

    # Select the best target
    best_target = get_best_prediction(possible_targets)

    # Draw the selected target
    p1, p2 = get_bounding_box(best_target[2])
    annoted_image = cv2.rectangle(
        current_image,
        [
            int(p1[0]),
            int(p1[1]),
        ],
        [
            int(p2[0]),
            int(p2[1]),
        ],
        (255, 0, 0),
        1,
    )
    cv2.imwrite(
        "frames/tests/tracking/annoted_0.png",
        cv2.cvtColor(annoted_image, cv2.COLOR_BGR2RGB),
    )

    yaw = -60.4
    pitch = -1.8
    max_dist = 2

    target = best_target[2]
    target_3d_pos = transform_2d_to_3d(
        [target[1], target[2]], target[5], yaw, pitch, np.array([0, 0, 0])
    )
    velocity = np.array([0, 0, 0])

    for i in range(1, 10):
        # Write tracking
        image = np.array(Image.open(f"frames/tests/tracking/{i}.png"))

        # Predict new position
        predicted_3d_pos = get_entity_next_position(1, target_3d_pos, velocity)

        # Mesure the next position
        best_target, best_3d_pos = track_target(
            model, predicted_3d_pos, image, max_dist, yaw, pitch
        )

        # Predicte next position
        if best_target is not None:
            target = best_target
            velocity = best_3d_pos - target_3d_pos
            target_3d_pos = best_3d_pos

            # Display
            p1, p2 = get_bounding_box(target)
            annoted_image = cv2.rectangle(
                image,
                [
                    int(p1[0]),
                    int(p1[1]),
                ],
                [
                    int(p2[0]),
                    int(p2[1]),
                ],
                (255, 0, 0),
                1,
            )
            cv2.imwrite(
                f"frames/tests/tracking/annoted_{i}.png",
                cv2.cvtColor(annoted_image, cv2.COLOR_BGR2RGB),
            )

        else:
            velocity = predicted_3d_pos - target_3d_pos
            target_3d_pos = predicted_3d_pos
