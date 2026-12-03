import cv2
import torch
from mcbot import MinecraftClient
from scripts.arrow import calculate_angle
from scripts.constantes import (
    HEIGHT,
    WIDTH,
)
from scripts.points_2d_to_3d import transform_2d_to_3d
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
        state = "detection"
        while True:
            match state:
                case "detection":
                    image, _ = mc.step(ticks=20, use=True, frame=True)

                    possible_targets = get_prediction(model, image)

                    if len(possible_targets) == 0:
                        mc.step(10, yaw=15, use=True)
                    else:
                        current_target = get_best_prediction(possible_targets)

                        annoted_image = cv2.circle(
                            image.copy(),
                            [int(current_target[2][1]), int(current_target[2][2])],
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
                            [current_target[2][1], current_target[2][2]],
                            current_target[2][5],
                            info["yaw"],
                            info["pitch"],
                        )
                        state = "shooting"
                case "shooting":
                    info = mc.ping()
                    shooting_yaw, shooting_pitch = calculate_angle(current_shooting_pos)
                    mc.step(
                        ticks=1,
                        yaw=shooting_yaw - info["yaw"],
                        pitch=shooting_pitch - info["pitch"],
                        use=True,
                    )
                    mc.step(ticks=20)
                    mc.turn(15, 10)
                    state = "detection"


if __name__ == "__main__":
    main()
