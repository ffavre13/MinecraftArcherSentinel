import cv2
import numpy as np
import torch
from mcbot import MinecraftClient
from scripts.arrow import angle_to_velocity, calculate_angle, get_tick
from scripts.constantes import (
    HEIGHT,
    WIDTH,
)
from scripts.points_2d_to_3d import transform_2d_to_3d
from scripts.target_tracking import get_entity_next_position, track_target
from scripts.utils import CNN, get_best_prediction, get_prediction


def main():
    with MinecraftClient() as mc:
        _ = mc.wait_for_world()
        mc.config(width=WIDTH, height=HEIGHT)
        model = CNN()
        model.load_state_dict(
            torch.load("models/target_detector.pt", weights_only=True)
        )
        model.eval()

        current_target = None
        current_shooting_pos = None
        current_target_velocity = np.array([0, 0, 0])
        state = "detection"
        while True:
            match state:
                case "detection":
                    image, _ = mc.step(ticks=1, frame=True)
                    possible_targets = get_prediction(model, image)

                    if len(possible_targets) == 0:
                        mc.step(20, yaw=45)
                    else:
                        current_target = get_best_prediction(possible_targets)[2]

                        annoted_image = cv2.circle(
                            image.copy(),
                            [int(current_target[1]), int(current_target[2])],
                            3,
                            (255, 0, 0),
                            -1,
                        )
                        cv2.imwrite(
                            "frames/tests/target_annoted.png",
                            cv2.cvtColor(annoted_image, cv2.COLOR_BGR2RGB),
                        )

                        info = mc.ping()
                        current_shooting_pos = transform_2d_to_3d(
                            [current_target[1], current_target[2]],
                            current_target[5],
                            info["yaw"],
                            info["pitch"],
                            info["pos"]
                        )
                        state = "tracking"
                case "tracking":
                    image, info = mc.step(ticks=1, frame=True)
                    best_target, best_3d_pos = track_target(
                        model,
                        current_shooting_pos,
                        image,
                        2,
                        info["yaw"],
                        info["pitch"],
                        info["pos"]
                    )
                    if best_3d_pos is not None:
                        current_target_velocity = best_3d_pos - current_shooting_pos
                        current_shooting_pos = best_3d_pos
                        current_target = best_target
                    else:
                        state="detection"
                        continue

                    # The sentinel move towards the entity
                    if np.sqrt(np.sum((current_shooting_pos - info["pos"])**2)) > 25:
                        state = "mooving"
                    else:
                        state = "shooting"
                case "mooving":
                    shooting_yaw, shooting_pitch = calculate_angle(current_shooting_pos, info["pos"])
                    mc.turn(shooting_yaw - info["yaw"], 1)
                    _, info = mc.step(ticks=20, forward=True)
                    mc.stop()
                    current_shooting_pos = get_entity_next_position(
                        20, current_shooting_pos, current_target_velocity
                    )
                    state = "tracking"
                case "shooting":
                    _, info = mc.step(ticks=20, use=True)
                    shooting_yaw, shooting_pitch = calculate_angle(current_shooting_pos, info["pos"])

                    velocity_0 = angle_to_velocity(shooting_yaw, shooting_pitch, 3)
                    ticks = get_tick(
                        velocity_0,
                        np.sqrt(
                            (current_shooting_pos[0]-info["pos"][0]) ** 2 + (current_shooting_pos[2]-info["pos"][2]) ** 2
                        ),
                    )

                    shooting_yaw, shooting_pitch = calculate_angle(
                        get_entity_next_position(
                            ticks, current_shooting_pos, current_target_velocity
                        ), info["pos"]
                    )

                    mc.step(
                        ticks=1,
                        yaw=shooting_yaw - info["yaw"],
                        pitch=shooting_pitch - info["pitch"],
                        use=True,
                    )
                    mc.step(ticks=20)
                    mc.turn(45, 10)
                    state = "detection"


if __name__ == "__main__":
    main()
