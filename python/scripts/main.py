import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from mcbot import MinecraftClient
from scripts.arrow import angle_to_velocity, calculate_angle, get_tick
from scripts.constantes import (
    CLASS_ENTITIES,
    ENTITIES_RADIUS,
    HEIGHT,
    MIN_SHOOT_DIST,
    NUM_BLOCK_PER_SEC,
    NUM_FRAMES_WITHOUT_DETECTION,
    TRACKING_TIME,
    WIDTH,
)
from scripts.points_2d_to_3d import transform_2d_to_3d
from scripts.target_tracking import track_target
from scripts.utils import (
    CNN,
    get_best_prediction_dist,
    get_prediction,
)


# https://www.luisllamas.es/en/kalman-filter-tracking-opencv/
# https://docs.opencv.org/3.4.4/dd/d6a/classcv_1_1KalmanFilter.html
# https://kalmanfilter.net
def init_kalman(x, y, z, pred_dist):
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
            np.array([1e-4, 0, 0, 0, 0, 0]),
            np.array([0, 1e-4, 0, 0, 0, 0]),
            np.array([0, 0, 1e-4, 0, 0, 0]),
            np.array([0, 0, 0, 5e-3, 0, 0]),
            np.array([0, 0, 0, 0, 1e-5, 0]),
            np.array([0, 0, 0, 0, 0, 5e-3]),
        ],
        dtype=np.float32,
    )
    kalman.measurementNoiseCov = np.array(
        [
            np.array([(1 / 4 * pred_dist) ** 2, 0, 0]),
            np.array([0, (1 / 4 * pred_dist) ** 2, 0]),
            np.array([0, 0, (1 / 4 * pred_dist) ** 2]),
        ],
        dtype=np.float32,
    )
    kalman.errorCovPost = np.array(
        [
            np.array([(1 / 4 * pred_dist) ** 2, 0, 0, 0, 0, 0]),
            np.array([0, (1 / 4 * pred_dist) ** 2, 0, 0, 0, 0]),
            np.array([0, 0, (1 / 4 * pred_dist) ** 2, 0, 0, 0]),
            np.array([0, 0, 0, 0.01, 0, 0]),
            np.array([0, 0, 0, 0, 0.01, 0]),
            np.array([0, 0, 0, 0, 0, 0.01]),
        ],
        dtype=np.float32,
    )
    return kalman


def main(evaluate=False):
    with MinecraftClient() as mc:
        _ = mc.wait_for_world()
        mc.config(width=WIDTH, height=HEIGHT)
        model = CNN()
        model.load_state_dict(
            torch.load(
                "models/target_detector_" + CLASS_ENTITIES[0] + ".pt", weights_only=True
            )
        )
        model.eval()

        current_shooting_pos = None
        kalman = None
        current_target = None
        state = "detection"

        times = {
            "detection": [],
            "tracking": [],
            "moving": [],
            "shooting": [],
            "looting": [],
        }
        positions = {"x": [], "y": [], "z": [], "vx": [], "vy": [], "vz": []}

        current_entites = mc.get_entities(radius=125, types=CLASS_ENTITIES)
        current_entity_id = None
        hit_rate = (0, 0)
        try:
            while True:
                print("[INFO] - State:", state)
                match state:
                    case "detection":
                        start_time = time.time()
                        mc.select_block("arrow", 1)
                        mc.select_block("bow", 0)
                        current_entity_id = None

                        image, info = mc.step(
                            ticks=1,
                            frame=True,
                            entities={
                                "types": CLASS_ENTITIES,
                                "visibility": True,
                                "radius": ENTITIES_RADIUS,
                            },
                        )
                        possible_targets = get_prediction(model, image)

                        if len(possible_targets) == 0:
                            mc.step(20, yaw=45, pitch=-info["pitch"])
                        else:
                            current_target = get_best_prediction_dist(possible_targets)[
                                2
                            ]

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

                            current_shooting_pos = transform_2d_to_3d(
                                [current_target[1], current_target[2]],
                                current_target[5],
                                info["yaw"],
                                info["pitch"],
                                info["pos"],
                            )

                            closest_entity_dist = 10
                            for e in info["entities"]:
                                if e.in_view and e.line_of_sight and not e.invisible:
                                    tmp_dist = np.sqrt(
                                        np.sum(
                                            (
                                                np.array(current_shooting_pos)
                                                - np.array(e.pos)
                                            )
                                            ** 2
                                        )
                                    )
                                    if tmp_dist < closest_entity_dist:
                                        closest_entity_dist = tmp_dist
                                        current_entity_id = e.id

                            for k in positions:
                                if len(positions[k]) == 0 or (
                                    not np.isnan(positions[k][-1][0])
                                    and not np.isnan(positions[k][-1][1])
                                ):
                                    positions[k].append((np.nan, np.nan))

                            kalman = init_kalman(
                                current_shooting_pos[0],
                                current_shooting_pos[1],
                                current_shooting_pos[2],
                                current_target[5],
                            )

                            state = "tracking"
                            times["detection"].append(time.time() - start_time)
                    case "tracking":
                        start_time = time.time()

                        number_frames_without_detection = 0

                        for _ in range(TRACKING_TIME):
                            shooting_yaw, shooting_pitch = calculate_angle(
                                current_shooting_pos, info["pos"]
                            )
                            image, info = mc.step(
                                ticks=1,
                                frame=True,
                                use=True,
                                entities={
                                    "types": CLASS_ENTITIES,
                                    "visibility": True,
                                    "radius": ENTITIES_RADIUS,
                                },
                                yaw=shooting_yaw - info["yaw"],
                                pitch=shooting_pitch - info["pitch"],
                            )
                            prediction = kalman.predict()
                            current_shooting_pos = np.array(
                                [prediction[0][0], prediction[1][0], prediction[2][0]]
                            )
                            print("[DEGUG] - shooting pos:", current_shooting_pos)
                            best_target, best_3d_pos = track_target(
                                model,
                                current_shooting_pos,
                                image,
                                max(
                                    3
                                    * np.sqrt(
                                        np.sum(
                                            (current_shooting_pos - info["pos"]) ** 2
                                        )
                                    )
                                    * 1
                                    / 4,
                                    3,
                                ),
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

                            if evaluate:
                                tmp_entity = None
                                for e in info["entities"]:
                                    if e.id == current_entity_id:
                                        tmp_entity = e
                                        break
                                if tmp_entity is not None:
                                    prediction = kalman.statePost
                                    positions["x"].append(
                                        (prediction[0][0], tmp_entity.pos[0])
                                    )
                                    positions["y"].append(
                                        (prediction[1][0], tmp_entity.pos[1])
                                    )
                                    positions["z"].append(
                                        (prediction[2][0], tmp_entity.pos[2])
                                    )
                                    positions["vx"].append(
                                        (prediction[3][0], tmp_entity.motion[0])
                                    )
                                    positions["vy"].append(
                                        (prediction[4][0], tmp_entity.motion[1])
                                    )
                                    positions["vz"].append(
                                        (prediction[5][0], tmp_entity.motion[2])
                                    )

                        prediction = kalman.statePost
                        current_shooting_pos = np.array(
                            [prediction[0][0], prediction[1][0], prediction[2][0]]
                        )

                        if (
                            number_frames_without_detection
                            > NUM_FRAMES_WITHOUT_DETECTION
                        ):
                            state = "detection"
                        else:
                            # The sentinel move towards the entity
                            if (
                                np.sqrt(
                                    np.sum((current_shooting_pos - info["pos"]) ** 2)
                                )
                                > MIN_SHOOT_DIST
                            ):
                                state = "moving"
                            else:
                                state = "shooting"

                        times["tracking"].append(time.time() - start_time)
                    case "moving":
                        start_time = time.time()

                        mc.select_block("arrow", 1)
                        mc.select_block("bow", 0)

                        shooting_yaw, shooting_pitch = calculate_angle(
                            current_shooting_pos, info["pos"]
                        )
                        mc.turn(shooting_yaw - info["yaw"], 1)

                        t = int(
                            (
                                np.sqrt(
                                    np.sum((current_shooting_pos - info["pos"]) ** 2)
                                )
                                - MIN_SHOOT_DIST
                            )
                            * 20
                            / NUM_BLOCK_PER_SEC
                        )
                        _, info = mc.step(
                            ticks=t // 2, forward=True, jump=True, sprint=True
                        )
                        _, info = mc.step(ticks=t - t // 2, forward=True)
                        mc.stop()

                        for _ in range(t):
                            prediction = kalman.predict()
                            current_shooting_pos = np.array(
                                [prediction[0][0], prediction[1][0], prediction[2][0]]
                            )

                        state = "tracking"
                        times["moving"].append(time.time() - start_time)
                    case "shooting":
                        start_time = time.time()
                        shooting_yaw, shooting_pitch = calculate_angle(
                            current_shooting_pos, info["pos"]
                        )

                        velocity_0 = angle_to_velocity(shooting_yaw, shooting_pitch, 3)
                        ticks = get_tick(
                            velocity_0,
                            np.sqrt(
                                (current_shooting_pos[0] - info["pos"][0]) ** 2
                                + (current_shooting_pos[2] - info["pos"][2]) ** 2
                            ),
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
                        times["shooting"].append(time.time() - start_time)

                        mc.step(ticks=40 + ticks)
                        # mc.step(20, yaw=45, pitch=-shooting_pitch)

                        if evaluate:
                            tmp_entites = mc.get_entities(
                                radius=125, types=CLASS_ENTITIES
                            )
                            if len(tmp_entites) != len(current_entites):
                                hit_rate = (hit_rate[0] + 1, hit_rate[1] + 1)
                            else:
                                hit = False

                                for e1 in current_entites:
                                    for e2 in tmp_entites:
                                        if e1.id == e2.id and e1.health != e2.health:
                                            hit = True

                                if hit:
                                    hit_rate = (hit_rate[0] + 1, hit_rate[1] + 1)
                                else:
                                    hit_rate = (hit_rate[0], hit_rate[1] + 1)

                            current_entites = tmp_entites
                        state = "looting"
                    case "looting":
                        tmp_entites = mc.get_entities(radius=125, types=CLASS_ENTITIES)
                        if not evaluate and len(current_entites) != len(tmp_entites):
                            current_dist = np.sqrt(
                                (current_shooting_pos[0] - info["pos"][0]) ** 2
                                + (current_shooting_pos[2] - info["pos"][2]) ** 2
                            )
                            last_dist = np.sqrt(
                                (current_shooting_pos[0] - info["pos"][0]) ** 2
                                + (current_shooting_pos[2] - info["pos"][2]) ** 2
                            )
                            current_pos = info["pos"]
                            last_pos = None

                            while last_dist >= current_dist and current_pos != last_pos:
                                last_dist = current_dist
                                last_pos = [current_pos[0], 0, current_pos[2]]
                                _, info = mc.step(
                                    ticks=1, forward=True, sprint=True, jump=True
                                )
                                current_dist = np.sqrt(
                                    (current_shooting_pos[0] - info["pos"][0]) ** 2
                                    + (current_shooting_pos[2] - info["pos"][2]) ** 2
                                )
                                current_pos = [info["pos"][0], 0, info["pos"][2]]
                            current_entites = tmp_entites

                        state = "detection"
        except KeyboardInterrupt:
            if evaluate:
                print("[INFO] - saving metrics ...")
                # Time
                labels = list(times.keys())
                data = [
                    np.median(times[key]) if len(times[key]) > 0 else 0
                    for key in labels
                ]
                plt.bar(labels, data)
                plt.title("Time taken by each state")
                plt.xlabel("State name")
                plt.ylabel("Time [s]")
                plt.savefig("frames/metrics/time.png")
                plt.clf()
                # hit rate
                labels = ["hit", "total"]
                plt.bar(labels, hit_rate)
                plt.title("Hit rate")
                plt.ylabel("Number of shot")
                plt.savefig("frames/metrics/hitrate.png")
                plt.clf()
                # Prediction
                plt.figure(figsize=(16, 8))
                for i, k in enumerate(positions.keys()):
                    if len(positions[k]) > 0:
                        plt.subplot(2, 3, i + 1)
                        plt.plot([p[0] for p in positions[k]], label="prediction")
                        plt.plot([p[1] for p in positions[k]], label="real")
                        change_idx = [
                            i
                            for i, p in enumerate(positions[k])
                            if np.isnan(p[0]) and np.isnan(p[1])
                        ]
                        for j, ci in enumerate(change_idx):
                            plt.axvline(
                                x=ci,
                                color="red",
                                linestyle="--",
                                label="change target" if j == 0 else None,
                            )
                        plt.title("prediction for " + k)
                        plt.xlabel("Ticks")
                        if i < 3:
                            plt.ylabel("Position [Blocks]")
                        else:
                            plt.ylabel("Velocity [Blocks/tick]")
                        plt.legend()
                plt.tight_layout()
                plt.savefig("frames/metrics/prediction_position.png")

            else:
                print("[INFO] - stopping the sentinel ...")


if __name__ == "__main__":
    evaluate = False
    main(evaluate)
