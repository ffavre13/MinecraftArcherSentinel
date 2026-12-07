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
from scripts.target_tracking import track_target
from scripts.utils import CNN, get_best_prediction, get_prediction


# https://www.luisllamas.es/en/kalman-filter-tracking-opencv/
# https://docs.opencv.org/3.4.4/dd/d6a/classcv_1_1KalmanFilter.html
def init_kalman(x, y, z):
    kalman = cv2.KalmanFilter(6, 3)
    kalman.statePost = np.array([[x], [y], [z], [0], [0], [0]], dtype=np.float32)
    kalman.transitionMatrix = np.array(
        [
            np.array([1, 0, 0, 1, 0, 0]),
            np.array([0, 1, 0, 0, 1, 0]),
            np.array([0, 0, 1, 0, 0, 1]),
            np.array([0, 0, 0, 1, 0, 0]),
            np.array([0, 0, 0, 0, 1, 0]),
            np.array([0, 0, 0, 0, 0, 1]),
        ],
        dtype=np.float32,
    )
    kalman.measurementMatrix = np.array(
        [
            np.array([1, 0, 0, 0, 0, 0]),
            np.array([0, 1, 0, 0, 0, 0]),
            np.array([0, 0, 1, 0, 0, 0]),
        ],
        dtype=np.float32,
    )
    kalman.processNoiseCov = np.array(
        [
            np.array([0.001, 0, 0, 0, 0, 0]),
            np.array([0, 0.001, 0, 0, 0, 0]),
            np.array([0, 0, 0.001, 0, 0, 0]),
            np.array([0, 0, 0, 0.001, 0, 0]),
            np.array([0, 0, 0, 0, 0.01, 0]),
            np.array([0, 0, 0, 0, 0, 0.001]),
        ],
        dtype=np.float32,
    )
    kalman.measurementNoiseCov = np.array(
        [
            np.array([25, 0, 0]),
            np.array([0, 25, 0]),
            np.array([0, 0, 25]),
        ],
        dtype=np.float32,
    )
    kalman.errorCovPost = np.array(
        [
            np.array([25, 0, 0, 0, 0, 0]),
            np.array([0, 25, 0, 0, 0, 0]),
            np.array([0, 0, 25, 0, 0, 0]),
            np.array([0, 0, 0, 1, 0, 0]),
            np.array([0, 0, 0, 0, 1, 0]),
            np.array([0, 0, 0, 0, 0, 1]),
        ],
        dtype=np.float32,
    )
    return kalman


def main():
    with MinecraftClient() as mc:
        _ = mc.wait_for_world()
        mc.config(width=WIDTH, height=HEIGHT)
        model = CNN()
        model.load_state_dict(
            torch.load("models/target_detector.pt", weights_only=True)
        )
        model.eval()

        current_shooting_pos = None
        kalman = None
        state = "detection"
        while True:
            print("State:", state)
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
                            info["pos"],
                        )

                        kalman = init_kalman(
                            current_shooting_pos[0],
                            current_shooting_pos[1],
                            current_shooting_pos[2],
                        )

                        state = "tracking"
                case "tracking":
                    number_frames_without_detection = 0

                    for _ in range(10):
                        image, info = mc.step(ticks=1, frame=True)
                        prediction = kalman.predict()
                        current_shooting_pos = np.array(
                            [prediction[0][0], prediction[1][0], prediction[2][0]]
                        )

                        best_target, best_3d_pos = track_target(
                            model,
                            current_shooting_pos,
                            image,
                            7,
                            info["yaw"],
                            info["pitch"],
                            info["pos"],
                        )

                        if best_3d_pos is not None:
                            kalman.correct(
                                np.array(
                                    [
                                        [best_3d_pos[0]],
                                        [best_3d_pos[1]],
                                        [best_3d_pos[2]],
                                    ],
                                    dtype=np.float32,
                                )
                            )
                            current_target = best_target
                            number_frames_without_detection = 0
                        else:
                            number_frames_without_detection += 1

                    prediction = kalman.statePost
                    current_shooting_pos = np.array(
                        [prediction[0][0], prediction[1][0], prediction[2][0]]
                    )

                    if number_frames_without_detection > 5:
                        state = "detection"
                    else:
                        # The sentinel move towards the entity
                        if (
                            np.sqrt(np.sum((current_shooting_pos - info["pos"]) ** 2))
                            > 25
                        ):
                            state = "shooting"
                        else:
                            state = "shooting"
                case "mooving":
                    shooting_yaw, shooting_pitch = calculate_angle(
                        current_shooting_pos, info["pos"]
                    )
                    mc.turn(shooting_yaw - info["yaw"], 1)
                    _, info = mc.step(ticks=20, forward=True)
                    mc.stop()

                    for _ in range(20):
                        prediction = kalman.predict()
                        current_shooting_pos = np.array(
                            [prediction[0][0], prediction[1][0], prediction[2][0]]
                        )

                    state = "tracking"
                case "shooting":
                    _, info = mc.step(ticks=20, use=True)
                    shooting_yaw, shooting_pitch = calculate_angle(
                        current_shooting_pos, info["pos"]
                    )

                    velocity_0 = angle_to_velocity(shooting_yaw, shooting_pitch, 3)
                    ticks = (
                        get_tick(
                            velocity_0,
                            np.sqrt(
                                (current_shooting_pos[0] - info["pos"][0]) ** 2
                                + (current_shooting_pos[2] - info["pos"][2]) ** 2
                            ),
                        )
                        + 20
                    )

                    for _ in range(int(ticks)):
                        prediction = kalman.predict()
                        current_shooting_pos = np.array(
                            [prediction[0][0], prediction[1][0], prediction[2][0]]
                        )

                    shooting_yaw, shooting_pitch = calculate_angle(
                        current_shooting_pos,
                        info["pos"],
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
