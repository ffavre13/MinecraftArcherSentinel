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
    PLAYER_CAM_HEIGHT,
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
    """
    Initialize kalman filter for tracking and prediction
    """
    kalman = cv2.KalmanFilter(6, 3)
    kalman.statePost = np.array([[x], [y], [z], [0], [0], [0]], dtype=np.float32)

    # Matrix to get next state pt+1 = pt * velocity, velocity = velocity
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

    # Matrix that tell witch field are measured
    kalman.measurementMatrix = np.array(
        [
            np.array([1, 0, 0, 0, 0, 0]),
            np.array([0, 1, 0, 0, 0, 0]),
            np.array([0, 0, 1, 0, 0, 0]),
        ],
        dtype=np.float32,
    )

    # Matrix that tell how much the prediction can go wrong
    kalman.processNoiseCov = np.array(
        [
            np.array([1e-4, 0, 0, 0, 0, 0]),
            np.array([0, 1e-4, 0, 0, 0, 0]),
            np.array([0, 0, 1e-4, 0, 0, 0]),
            np.array([0, 0, 0, 5e-2, 0, 0]),
            np.array([0, 0, 0, 0, 1e-5, 0]),
            np.array([0, 0, 0, 0, 0, 5e-2]),
        ],
        dtype=np.float32,
    )

    # Matrix that tell how much the CNN go wrong
    kalman.measurementNoiseCov = np.array(
        [
            np.array([(1 / 4 * pred_dist) ** 2, 0, 0]),
            np.array([0, (1 / 4 * pred_dist) ** 2, 0]),
            np.array([0, 0, (1 / 4 * pred_dist) ** 2]),
        ],
        dtype=np.float32,
    )

    # Matrix that tell the uncertainty of the initial position/velocity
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
        # Setup model and mcbot mod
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

        # Stats for metrics
        times = {
            "detection": [],
            "tracking": [],
            "moving": [],
            "shooting": [],
            "looting": [],
        }
        positions = {"x": [], "y": [], "z": [], "vx": [], "vy": [], "vz": []}
        errors = {"error_side": [], "error_depth": []}

        # Get current entites for compute hit rate
        current_entites = mc.get_entities(radius=125, types=CLASS_ENTITIES)
        current_entity_id = None
        hit_rate = []
        try:
            while True:
                print("[INFO] - State:", state)
                match state:
                    case "detection":
                        start_time = time.time()
                        # Swap arrow and bow to unstring the bow
                        mc.select_block("arrow", 1)
                        mc.select_block("bow", 0)
                        current_entity_id = None

                        # Get the image
                        image, info = mc.step(
                            ticks=1,
                            frame=True,
                            entities={
                                "types": CLASS_ENTITIES,
                                "visibility": True,
                                "radius": ENTITIES_RADIUS,
                            },
                        )

                        # Get the possibles targets
                        possible_targets = get_prediction(model, image)

                        if len(possible_targets) == 0:
                            mc.step(20, yaw=45, pitch=-info["pitch"])
                        else:
                            # Get the closest target
                            current_target = get_best_prediction_dist(possible_targets)[
                                2
                            ]

                            # Draw a circle on the target and save the image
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

                            # Compute the 3d position of the target
                            current_shooting_pos = transform_2d_to_3d(
                                [current_target[1], current_target[2]],
                                current_target[5],
                                info["yaw"],
                                info["pitch"],
                                info["pos"],
                            )

                            # Get the real entity using game data for metrics.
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

                            # Add nan in position metrics to know that the target have change
                            for k in positions:
                                if len(positions[k]) == 0 or (
                                    not np.isnan(positions[k][-1][0])
                                    and not np.isnan(positions[k][-1][1])
                                ):
                                    positions[k].append((np.nan, np.nan))

                            for k in errors:
                                if len(errors[k]) == 0 or not np.isnan(errors[k][-1]):
                                    errors[k].append(np.nan)

                            # Init kalman filter for tracking and prediciton
                            kalman = init_kalman(
                                current_shooting_pos[0],
                                current_shooting_pos[1],
                                current_shooting_pos[2],
                                current_target[5],
                            )

                            # Go to the tracking state
                            state = "tracking"
                            times["detection"].append(time.time() - start_time)
                    case "tracking":
                        start_time = time.time()

                        # Count the number of frame without having detected the target
                        number_frames_without_detection = 0

                        for _ in range(TRACKING_TIME):
                            # Get the yaw and pich to look the target
                            shooting_yaw, shooting_pitch = calculate_angle(
                                current_shooting_pos, info["pos"]
                            )

                            # Get a new image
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

                            # Predict the 3d position of the target
                            prediction = kalman.predict()
                            # Update the shooting position with the prediciton
                            current_shooting_pos = np.array(
                                [prediction[0][0], prediction[1][0], prediction[2][0]]
                            )

                            # print("[DEGUG] - shooting pos:", current_shooting_pos)

                            # Get the target position in the new image
                            best_target, best_3d_pos = track_target(
                                model,
                                current_shooting_pos,
                                image,
                                max(
                                    1
                                    * np.sqrt(
                                        np.sum(
                                            (current_shooting_pos - info["pos"]) ** 2
                                        )
                                    )
                                    * 1
                                    / 2,
                                    3,
                                ),
                                info["yaw"],
                                info["pitch"],
                                info["pos"],
                            )

                            # If the target is detected in the new image we correct the prediction using this measure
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

                            # Compute metrics
                            if evaluate:
                                tmp_entity = None
                                for e in info["entities"]:
                                    if e.id == current_entity_id:
                                        tmp_entity = e
                                        break

                                if tmp_entity is not None:
                                    # Take the center of the entity hitbox
                                    real_pos = np.array(tmp_entity.pos) + np.array(
                                        [0, tmp_entity.size[1] / 2, 0]
                                    )

                                    prediction = kalman.statePost
                                    positions["x"].append(
                                        (prediction[0][0], real_pos[0])
                                    )
                                    positions["y"].append(
                                        (prediction[1][0], real_pos[1])
                                    )
                                    positions["z"].append(
                                        (prediction[2][0], real_pos[2])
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

                                    cam_pos = np.array(info["pos"]) + np.array(
                                        [0, PLAYER_CAM_HEIGHT, 0]
                                    )
                                    cam_realentity = real_pos - cam_pos
                                    cam_realentity_normalize = (
                                        cam_realentity / np.linalg.norm(cam_realentity)
                                    )
                                    cam_predentity = (
                                        np.array(
                                            [
                                                prediction[0][0],
                                                prediction[1][0],
                                                prediction[2][0],
                                            ]
                                        )
                                        - cam_pos
                                    )
                                    depth_pred = np.dot(
                                        cam_realentity_normalize, cam_predentity
                                    )
                                    side_error = np.linalg.norm(
                                        cam_predentity
                                        - depth_pred * cam_realentity_normalize
                                    )
                                    depth_error = depth_pred - np.linalg.norm(
                                        cam_realentity
                                    )
                                    errors["error_depth"].append(depth_error)
                                    errors["error_side"].append(side_error)

                        # Update shooting position with the kalman prediction
                        prediction = kalman.statePost
                        current_shooting_pos = np.array(
                            [prediction[0][0], prediction[1][0], prediction[2][0]]
                        )

                        # Go back to the detection state if we lost the target
                        if (
                            number_frames_without_detection
                            > NUM_FRAMES_WITHOUT_DETECTION
                        ):
                            state = "detection"
                        else:
                            # The sentinel move towards the entity if he is too far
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

                        # Swap arrow and bow to unstring the bow
                        mc.select_block("arrow", 1)
                        mc.select_block("bow", 0)

                        shooting_yaw, shooting_pitch = calculate_angle(
                            current_shooting_pos, info["pos"]
                        )
                        mc.turn(shooting_yaw - info["yaw"], 1)

                        # Calculate the number of tick to walk to the target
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

                        # jump and sprint towards the target
                        _, info = mc.step(
                            ticks=t // 2, forward=True, jump=True, sprint=True
                        )

                        # At the half walk only to avoid capturing a frame while jumping
                        _, info = mc.step(ticks=t - t // 2, forward=True)
                        mc.stop()

                        # Update kalman prediction
                        for _ in range(t):
                            prediction = kalman.predict()
                            current_shooting_pos = np.array(
                                [prediction[0][0], prediction[1][0], prediction[2][0]]
                            )

                        state = "tracking"
                        times["moving"].append(time.time() - start_time)
                    case "shooting":
                        start_time = time.time()

                        # Calculate the yaw and pitch for shooting the arrow
                        shooting_yaw, shooting_pitch = calculate_angle(
                            current_shooting_pos, info["pos"]
                        )

                        # Get the number of tick to hit the target
                        velocity_0 = angle_to_velocity(shooting_yaw, shooting_pitch, 3)
                        ticks = get_tick(
                            velocity_0,
                            np.sqrt(
                                (current_shooting_pos[0] - info["pos"][0]) ** 2
                                + (current_shooting_pos[2] - info["pos"][2]) ** 2
                            ),
                        )

                        # Predict the target movement
                        for _ in range(int(ticks)):
                            prediction = kalman.predict()
                            current_shooting_pos = np.array(
                                [prediction[0][0], prediction[1][0], prediction[2][0]]
                            )

                        # Recalculate the angles
                        shooting_yaw, shooting_pitch = calculate_angle(
                            current_shooting_pos,
                            info["pos"],
                        )

                        # Shoot the arrow
                        mc.step(
                            ticks=1,
                            yaw=shooting_yaw - info["yaw"],
                            pitch=shooting_pitch - info["pitch"],
                            use=True,
                        )
                        times["shooting"].append(time.time() - start_time)

                        mc.step(ticks=40 + ticks)

                        # Compute metrics
                        if evaluate:
                            tmp_entites = mc.get_entities(
                                radius=125, types=CLASS_ENTITIES
                            )
                            # Check if an entity has died
                            if len(tmp_entites) != len(current_entites):
                                hit_rate.append(
                                    (
                                        True,
                                        np.sqrt(
                                            np.sum(
                                                (current_shooting_pos - info["pos"])
                                                ** 2
                                            )
                                        ),
                                    )
                                )
                            else:
                                hit = False

                                for e1 in current_entites:
                                    for e2 in tmp_entites:
                                        if e1.id == e2.id and e1.health != e2.health:
                                            hit = True

                                if hit:
                                    hit_rate.append(
                                        (
                                            True,
                                            np.sqrt(
                                                np.sum(
                                                    (current_shooting_pos - info["pos"])
                                                    ** 2
                                                )
                                            ),
                                        )
                                    )
                                else:
                                    hit_rate.append(
                                        (
                                            False,
                                            np.sqrt(
                                                np.sum(
                                                    (current_shooting_pos - info["pos"])
                                                    ** 2
                                                )
                                            ),
                                        )
                                    )

                            current_entites = tmp_entites
                        state = "looting"
                    case "looting":
                        tmp_entites = mc.get_entities(radius=125, types=CLASS_ENTITIES)
                        if not evaluate and len(current_entites) != len(tmp_entites):
                            # Compute the distance between the player and the loot
                            current_dist = np.sqrt(
                                (current_shooting_pos[0] - info["pos"][0]) ** 2
                                + (current_shooting_pos[2] - info["pos"][2]) ** 2
                            )
                            last_dist = current_dist
                            current_pos = info["pos"]
                            last_pos = None

                            # Walk to pick up the loot
                            while last_dist >= current_dist and current_pos != last_pos:
                                last_dist = current_dist
                                last_pos = [current_pos[0], 0, current_pos[2]]
                                # Walk until the distance stop decreasing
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
                hit_rate_value = (
                    (np.sum([1 for hit, _ in hit_rate if hit == True])) / len(hit_rate)
                ) * 100
                plt.bar(["Hit rate"], [hit_rate_value])
                plt.title(f"Hit rate for {len(hit_rate)} arrow shots")
                plt.ylabel("Hit rate [%]")
                plt.ylim((0, 100))
                plt.savefig("frames/metrics/hitrate_" + CLASS_ENTITIES[0] + ".png")
                plt.clf()

                # Hit rate distance
                min_dist = 0
                max_dist = 50
                bin_size = 5
                numbers_bin = (max_dist - min_dist) // bin_size
                bins = [[] for _ in range(numbers_bin)]
                dists = [
                    f"{i}-{i + bin_size}" for i in range(min_dist, max_dist, bin_size)
                ]

                for i in range(numbers_bin):
                    for hit, dist in hit_rate:
                        if dist >= i * bin_size and dist < i * bin_size + bin_size:
                            bins[i].append(1 if hit else 0)

                bins = [np.sum(b) / len(b) * 100 if len(b) > 0 else 0 for b in bins]

                plt.bar(dists, bins)
                plt.title("hit rate by distance")
                plt.xlabel("distance [blocks]")
                plt.ylabel("hit rate [%]")
                plt.tight_layout()
                plt.savefig(
                    "frames/metrics/hitrate_distance_" + CLASS_ENTITIES[0] + ".png"
                )

                # Prediction
                plt.figure(figsize=(16, 8))
                for i, k in enumerate(positions.keys()):
                    if len(positions[k]) > 0:
                        plt.subplot(2, 3, i + 1)
                        plt.plot([p[0] for p in positions[k]], label="prediction")
                        plt.plot([p[1] for p in positions[k]], label="real")
                        plt.title("prediction for " + k)
                        plt.xlabel("Ticks")
                        if i < 3:
                            plt.ylabel("Position [Blocks]")
                        else:
                            plt.ylabel("Velocity [Blocks/tick]")
                        plt.legend()
                plt.tight_layout()
                plt.savefig(
                    "frames/metrics/prediction_position_" + CLASS_ENTITIES[0] + ".png"
                )

                plt.figure(figsize=(16, 8))
                for i, k in enumerate(errors.keys()):
                    if len(errors[k]) > 0:
                        plt.subplot(1, 2, i + 1)
                        plt.plot(errors[k])
                        plt.title(k)
                        plt.xlabel("Ticks")
                        plt.ylim((-50, 50))
                        if i != 0:
                            plt.ylabel("Errors [Blocks] (pred - real)")
                        else:
                            plt.ylabel("Absolute errors [Blocks]")
                plt.tight_layout()
                plt.savefig(
                    "frames/metrics/prediction_position_depthVsSide"
                    + CLASS_ENTITIES[0]
                    + ".png"
                )

            else:
                print("[INFO] - stopping the sentinel ...")


if __name__ == "__main__":
    evaluate = False
    main(evaluate)
