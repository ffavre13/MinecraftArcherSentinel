import matplotlib.pyplot as plt
import numpy as np
import torch
import tqdm
from mcbot import MinecraftClient
from scripts.constantes import (
    CLASS_ENTITIES,
    DEFAULT_VY,
    ENTITIES_RADIUS,
    HEIGHT,
    MAX_TRESHOLD,
    MIN_TRESHOLD,
    NUM_ITERATION,
    NUM_WAIT_TICKS,
    PLAYER_CAM_HEIGHT,
    STEP_TRESHOLD,
    WIDTH,
)
from scripts.get_data import hitbox
from scripts.get_position import get_position
from scripts.utils import CNN, get_bounding_box, get_iou_score, get_prediction


def main():
    with MinecraftClient() as mc:
        # Setup model and mcbot mod
        info = mc.wait_for_world()
        mc.config(width=WIDTH, height=HEIGHT, hide_gui=True)
        model = CNN()
        model.load_state_dict(
            torch.load(
                "models/target_detector_" + CLASS_ENTITIES[0] + ".pt", weights_only=True
            )
        )
        model.eval()

        # Metrics
        dist_errors = []
        thresholds = [i / 100 for i in range(MIN_TRESHOLD, MAX_TRESHOLD, STEP_TRESHOLD)]
        true_positives = [0] * len(thresholds)
        false_positves = [0] * len(thresholds)
        false_negatives = [0] * len(thresholds)

        for _ in tqdm.tqdm(range(NUM_ITERATION)):
            # Get a random position
            get_position(mc)

            # Wait until the player doesn't move
            _, info = mc.step(10)
            vx, vy, vz = info["motion"]
            while vx != 0 or (vy != 0 and vy != DEFAULT_VY) or vz != 0:
                _, info = mc.step(NUM_WAIT_TICKS)
                vx, vy, vz = info["motion"]

            # Get a new image
            image, info = mc.step(
                ticks=1,
                entities={
                    "types": CLASS_ENTITIES,
                    "visibility": True,
                    "radius": ENTITIES_RADIUS,
                },
                frame=True,
            )

            # Get hitboxes
            entites = [
                e
                for e in info["entities"]
                if e.in_view and e.line_of_sight and not e.invisible
            ]

            C = np.array(info["pos"]) + np.array([0, PLAYER_CAM_HEIGHT, 0])
            yaw = info["yaw"]
            pitch = info["pitch"]
            hitboxes = []

            for e in entites:
                current_hitbox = hitbox(
                    np.array(e.pos), e.size[0], e.size[1], None, e.distance, e.type
                )
                current_hitbox(C, yaw, pitch)
                hitboxes.append((e, current_hitbox))

            # Remove entity if it is behind another entity
            real_hitboxes = hitboxes.copy()
            for e1, h1 in hitboxes:
                hb1 = h1.bounding_box
                hb1 = get_bounding_box(
                    np.array([0, hb1[0], hb1[1], hb1[2], hb1[3], 0, 0])
                )
                for e2, h2 in hitboxes:
                    if e1.id != e2.id:
                        hb2 = h2.bounding_box
                        hb2 = get_bounding_box(
                            np.array([0, hb2[0], hb2[1], hb2[2], hb2[3], 0, 0])
                        )
                        if (
                            hb1[0][0] <= hb2[0][0]
                            and hb1[1][0] >= hb2[1][0]
                            and hb1[0][1] <= hb2[0][1]
                            and hb1[1][1] >= hb2[1][1]
                        ):
                            for h in real_hitboxes:
                                if h[0].id == e2.id:
                                    real_hitboxes.remove(h)
                                    break

            # Evaluate thresholds
            hitboxes = real_hitboxes
            for i, threshold in enumerate(thresholds):
                possible_targets = get_prediction(model, image, threshold)

                # Match each detected bounding boxes to real bonding boxes
                for e, h in hitboxes:
                    hb = h.bounding_box
                    hb = get_bounding_box(
                        np.array([0, hb[0], hb[1], hb[2], hb[3], 0, 0])
                    )
                    dist = h.distance

                    # Compute IoU score between predicted and real hitboxes
                    match_target, best_iou_score = None, 0.1
                    for target in possible_targets:
                        pred_hb = get_bounding_box(target[2])
                        iou_score = get_iou_score(pred_hb, hb)
                        if iou_score >= best_iou_score:
                            match_target = target
                            best_iou_score = iou_score

                    # Update metrics
                    if match_target is not None:
                        possible_targets.remove(match_target)
                        if threshold == 0.95:
                            dist_error = (dist, dist - match_target[2][5])
                            dist_errors.append(dist_error)
                        true_positives[i] += 1
                    else:
                        false_negatives[i] += 1

                false_positves[i] += len(possible_targets)

        recalls = [
            true_positives[i] / (true_positives[i] + false_negatives[i])
            if true_positives[i] + false_negatives[i] != 0
            else 0
            for i in range(len(thresholds))
        ]
        precisions = [
            true_positives[i] / (true_positives[i] + false_positves[i])
            if true_positives[i] + false_positves[i] != 0
            else 0
            for i in range(len(thresholds))
        ]
        f1_scores = [
            (2 * precisions[i] * recalls[i]) / (precisions[i] + recalls[i])
            if precisions[i] + recalls[i] != 0
            else 0
            for i in range(len(thresholds))
        ]

        # Detection perf
        plt.plot(thresholds, recalls, label="recall")
        plt.plot(thresholds, precisions, label="precision")
        plt.title("Precision vs Recall")
        plt.xlabel("Threshold value")
        plt.ylabel("Score value")
        plt.legend()
        plt.tight_layout()
        plt.savefig("frames/metrics/precision_recall_" + CLASS_ENTITIES[0] + ".png")
        plt.clf()

        plt.plot(thresholds, f1_scores, label="f1 score")
        plt.title("f1 score")
        plt.xlabel("Threshold value")
        plt.ylabel("Score value")
        plt.savefig("frames/metrics/f1_score_" + CLASS_ENTITIES[0] + ".png")
        plt.clf()

        # Distance error [blocks]
        pred_dists = [real_dist - error for real_dist, error in dist_errors]
        real_dists = [real_dist for real_dist, error in dist_errors]
        plt.scatter(pred_dists, real_dists)
        plt.plot([0, 50], [0, 50], "r")
        plt.title("Pred distance vs real distance")
        plt.xlabel("pred distance [blocks]")
        plt.ylabel("real distance [blocks]")
        plt.tight_layout()
        plt.savefig("frames/metrics/distance_predvsreal_" + CLASS_ENTITIES[0] + ".png")
        plt.clf()

        min_dist = 0
        max_dist = 55
        bin_size = 5
        numbers_bin = (max_dist - min_dist) // bin_size

        bins = [[] for _ in range(numbers_bin)]
        dists = [f"{i}-{i + bin_size}" for i in range(min_dist, max_dist, bin_size)]

        for i in range(numbers_bin):
            for real_dist, error in dist_errors:
                if real_dist >= i * bin_size and real_dist < i * bin_size + bin_size:
                    bins[i].append(error)

        bins = [np.median(b) if len(b) > 0 else 0 for b in bins]

        plt.bar(dists, bins)
        plt.title("distance error vs real distance")
        plt.xlabel("real distance [blocks]")
        plt.ylabel("distance error [blocks] (real dist - pred dist)")
        plt.tight_layout()
        plt.savefig("frames/metrics/distance_error_" + CLASS_ENTITIES[0] + ".png")


if __name__ == "__main__":
    main()
