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
    NUM_WAIT_TICKS,
    PLAYER_CAM_HEIGHT,
    WIDTH,
)
from scripts.get_data import hitbox
from scripts.get_position import get_position
from scripts.utils import CNN, get_bounding_box, get_iou_score, get_prediction


def main():
    with MinecraftClient() as mc:
        info = mc.wait_for_world()
        mc.config(width=WIDTH, height=HEIGHT, hide_gui=True)
        model = CNN()
        model.load_state_dict(
            torch.load("models/target_detector.pt", weights_only=True)
        )
        model.eval()
        dist_errors = []
        tresholds = [i / 100 for i in range(10, 101, 10)]
        true_positives = [0] * len(tresholds)
        false_positves = [0] * len(tresholds)
        false_negatives = [0] * len(tresholds)

        for _ in tqdm.tqdm(range(100)):
            get_position(mc)

            _, info = mc.step(10)
            vx, vy, vz = info["motion"]
            while vx != 0 or (vy != 0 and vy != DEFAULT_VY) or vz != 0:
                _, info = mc.step(NUM_WAIT_TICKS)
                vx, vy, vz = info["motion"]

            image, info = mc.step(
                ticks=1,
                entities={
                    "types": CLASS_ENTITIES,
                    "visibility": True,
                    "radius": ENTITIES_RADIUS,
                },
                frame=True,
            )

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

            for i, treshold in tqdm.tqdm(enumerate(tresholds)):
                possible_targets = get_prediction(model, image, treshold)

                for e, h in hitboxes:
                    hb = h.bounding_box
                    hb = get_bounding_box(
                        np.array([0, hb[0], hb[1], hb[2], hb[3], 0, 0])
                    )
                    dist = h.distance
                    match_target = None

                    for target in possible_targets:
                        pred_hb = get_bounding_box(target[2])
                        iou_score = get_iou_score(pred_hb, hb)
                        if iou_score >= 0.5:
                            match_target = target
                            possible_targets.remove(target)
                            break

                    if match_target is not None:
                        if treshold == 0.9:
                            dist_error = (dist, np.abs(dist - match_target[2][5]))
                            dist_errors.append(dist_error)
                        true_positives[i] += 1
                    else:
                        false_negatives[i] += 1

                false_positves[i] += len(possible_targets)


        recalls = [true_positives[i] / (true_positives[i] + false_negatives[i]) if true_positives[i] + false_negatives[i] != 0 else 0 for i in range(len(tresholds))]
        precisions = [true_positives[i] / (true_positives[i] + false_positves[i]) if true_positives[i] + false_positves[i] != 0 else 0 for i in range(len(tresholds))]
        f1_scores = [(2 * precisions[i] * recalls[i]) / (precisions[i] + recalls[i]) if precisions[i] + recalls[i] != 0 else 0 for i in range(len(tresholds))]

        # Detection perf
        plt.plot(tresholds, recalls, label="recall")
        plt.plot(tresholds, precisions, label="precision")
        plt.title("Precision vs Recall")
        plt.xlabel("Treshold value")
        plt.ylabel("Score value")
        plt.legend()
        plt.tight_layout()
        plt.savefig("frames/metrics/precision_recall.png")
        plt.clf()

        plt.plot(tresholds, f1_scores, label="f1 score")
        plt.title("f1 score")
        plt.xlabel("Treshold value")
        plt.ylabel("Score value")
        plt.savefig("frames/metrics/f1_score.png")
        plt.clf()

        # Distance error [blocks]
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
        plt.title("absolute distance error vs real distance")
        plt.xlabel("real distance")
        plt.ylabel("Absolute distance error [blocks]")
        plt.tight_layout()
        plt.savefig("frames/metrics/distance_error.png")


if __name__ == "__main__":
    main()
