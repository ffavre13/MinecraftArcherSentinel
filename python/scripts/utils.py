import numpy as np
import torch
import torch.nn.functional as F
from scripts.constantes import (
    CLASS_ENTITIES,
    ENTITIES_RADIUS,
    GRID_HEIGHT,
    GRID_SIZE_PX,
    GRID_WIDTH,
    HEIGHT,
    MEAN_NUM_ENTITIES_PER_IMAGE,
    NUM_LABEL_FEATURE,
    WIDTH,
)
from torch import nn
from torchvision.ops import complete_box_iou_loss


# https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html
# https://www.youtube.com/watch?v=svn9-xV7wjk
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv1 = nn.Conv2d(
            in_channels=3, out_channels=16, kernel_size=5, stride=1, padding=2
        )
        self.conv2 = nn.Conv2d(
            in_channels=16, out_channels=32, kernel_size=5, stride=1, padding=2
        )
        self.conv3 = nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2
        )
        self.conv4 = nn.Conv2d(
            in_channels=64,
            out_channels=NUM_LABEL_FEATURE + len(CLASS_ENTITIES),
            kernel_size=1,
            stride=1,
            padding=0,
        )

    def forward(self, x):
        # [N_batch, line(144), columns(256), channles(3)]
        x = x.permute(0, 3, 2, 1)
        # [N_batch, channles(3), columns(256), line(144)]
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.conv4(x)
        x = x.permute(0, 3, 2, 1)
        x[:, :, :, 1:NUM_LABEL_FEATURE] = torch.sigmoid(x[:, :, :, 1:NUM_LABEL_FEATURE])
        # [N_batch, line(144), columns(256), channles(7)]
        return x


# https://medium.com/@mustafa.kamalzhd/writing-a-custom-loss-in-pytorch-part-1-7dd857934f48
# https://karam-nus.github.io/metrics/docs/metrics/object-detection/ciou
# https://www.youtube.com/watch?v=4wXXNQ4Ylrk
# https://docs.pytorch.org/docs/2.15/generated/torch.nonzero.html
# https://medium.com/@cshyo1004/iou-and-variants-overview-a328acf177cd
class CustomLoss(nn.Module):
    def __init__(
        self,
        pos_weight=(GRID_WIDTH * GRID_HEIGHT - MEAN_NUM_ENTITIES_PER_IMAGE)
        / MEAN_NUM_ENTITIES_PER_IMAGE,
    ):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        self.mse = nn.MSELoss()

    def forward(self, predictions, targets):
        # Apply bce on evry predictions but apply mse and iou only if the target grid have an entity
        haveAnEntity = targets[:, :, :, 0] == 1
        if not haveAnEntity.any():
            return self.bce(predictions[:, :, :, 0], targets[:, :, :, 0])

        # [num_detected, [image,line,column]]
        index = torch.nonzero(haveAnEntity)
        x_pos = index[:, 2]
        y_pos = index[:, 1]

        # [batch, line, column, label]
        pred_x = predictions[:, :, :, 1][haveAnEntity]
        pred_y = predictions[:, :, :, 2][haveAnEntity]
        pred_w = predictions[:, :, :, 3][haveAnEntity]
        pred_h = predictions[:, :, :, 4][haveAnEntity]

        pred_x1 = (pred_x + x_pos) * GRID_SIZE_PX - pred_w * WIDTH / 2
        pred_y1 = (pred_y + y_pos) * GRID_SIZE_PX - pred_h * HEIGHT / 2
        pred_x2 = (pred_x + x_pos) * GRID_SIZE_PX + pred_w * WIDTH / 2
        pred_y2 = (pred_y + y_pos) * GRID_SIZE_PX + pred_h * HEIGHT / 2

        target_x = targets[:, :, :, 1][haveAnEntity]
        target_y = targets[:, :, :, 2][haveAnEntity]
        target_w = targets[:, :, :, 3][haveAnEntity]
        target_h = targets[:, :, :, 4][haveAnEntity]

        target_x1 = (target_x + x_pos) * GRID_SIZE_PX - target_w * WIDTH / 2
        target_y1 = (target_y + y_pos) * GRID_SIZE_PX - target_h * HEIGHT / 2
        target_x2 = (target_x + x_pos) * GRID_SIZE_PX + target_w * WIDTH / 2
        target_y2 = (target_y + y_pos) * GRID_SIZE_PX + target_h * HEIGHT / 2

        prediction_boxes = torch.stack([pred_x1, pred_y1, pred_x2, pred_y2], dim=1)
        target_boxes = torch.stack([target_x1, target_y1, target_x2, target_y2], dim=1)

        bce = self.bce(predictions[:, :, :, 0], targets[:, :, :, 0])
        ciou = complete_box_iou_loss(prediction_boxes, target_boxes, reduction="mean")
        mse = self.mse(
            predictions[:, :, :, NUM_LABEL_FEATURE - 1][haveAnEntity],
            targets[:, :, :, NUM_LABEL_FEATURE - 1][haveAnEntity],
        )

        loss = bce + ciou + mse
        losses = {"bce": bce, "ciou": ciou, "mse": mse}

        return loss, losses


def non_max_suppression(possible_targets):
    """
    Keep only one bounding box for a target. The bounding box with the best score is kept
    """
    current_index = 0
    while current_index < len(possible_targets):
        current_p1, current_p2 = get_bounding_box(possible_targets[current_index][2])
        current_possible_targets = possible_targets[: current_index + 1]

        for target in possible_targets[current_index + 1 :]:
            p1, p2 = get_bounding_box(target[2])
            score = get_iou_score([p1, p2], [current_p1, current_p2])
            if score < 0.05:
                current_possible_targets.append(target)

        possible_targets = current_possible_targets
        current_index += 1

    return possible_targets


def get_prediction(model, image, threshold=0.95):
    """
    Get possible targets for a picture. Keep only the target that are above the threshold
    """
    input_tensor = torch.FloatTensor(image)
    input_tensor = input_tensor.unsqueeze(0)

    # Detect target using the CNN
    with torch.no_grad():
        output = model(input_tensor)
        output[:, :, :, 0] = torch.sigmoid(output[:, :, :, 0])
        output = output[0].numpy()

    # Select only the target that are above the threshold
    possible_targets = []
    for y in range(len(output)):
        for x in range(len(output[0])):
            output[y, x, 0] = round(output[y, x, 0], 3)
            if output[y, x, 0] >= threshold:
                output[y, x, 1] = (output[y, x, 1] + x) * GRID_SIZE_PX
                output[y, x, 2] = (output[y, x, 2] + y) * GRID_SIZE_PX
                output[y, x, 3] = output[y, x, 3] * WIDTH
                output[y, x, 4] = output[y, x, 4] * HEIGHT
                output[y, x, 5] = output[y, x, 5] * ENTITIES_RADIUS
                possible_targets.append([y, x, output[y, x, :]])

    # Sort by detection probability
    possible_targets = sorted(possible_targets, key=lambda x: x[2][0], reverse=True)
    # Apply nonmax suppression
    return non_max_suppression(possible_targets)


def get_best_prediction(possible_targets):
    """
    Get the best target (best score)
    """
    if len(possible_targets) == 0:
        return None

    best_score = possible_targets[0][2][0]
    best_targets = []

    # Keep all target that have the score equal to the best score
    for target in possible_targets:
        if target[2][0] == best_score:
            best_targets.append(target)

    # Sort by distance if we have multiple best target, take the closest one
    best_targets = sorted(best_targets, key=lambda x: x[2][5])

    # Return the best one
    return best_targets[0]


def get_best_prediction_dist(possible_targets):
    """
    Get the closest target
    """
    if len(possible_targets) == 0:
        return None

    # sort by distance
    possible_targets = sorted(possible_targets, key=lambda x: x[2][5])

    best_score = possible_targets[0][2][5]
    best_targets = []

    # Keep all target that have the score equal to the best score
    for target in possible_targets:
        if target[2][5] == best_score:
            best_targets.append(target)

    # Sort by prediction if we have multiple best target, take the one with the best score
    best_targets = sorted(best_targets, key=lambda x: x[2][0])

    return best_targets[0]


# bounding box = [p1 (top left), p2 (bot right)]
# https://www.v7darwin.com/blog/intersection-over-union-guide
def get_iou_score(b1, b2):
    """
    Compute IoU score between two bounding boxes
    """
    # Compute each bounding box area
    area_b1 = (b1[1][0] - b1[0][0]) * (b1[1][1] - b1[0][1])
    area_b2 = (b2[1][0] - b2[0][0]) * (b2[1][1] - b2[0][1])

    # Compute intersection area
    x1_intersection = max(b1[0][0], b2[0][0])
    y1_intersection = max(b1[0][1], b2[0][1])
    x2_intersection = min(b1[1][0], b2[1][0])
    y2_intersection = min(b1[1][1], b2[1][1])

    area_intersection = max(0, (x2_intersection - x1_intersection)) * max(
        0, (y2_intersection - y1_intersection)
    )

    return area_intersection / (area_b1 + area_b2 - area_intersection)


def get_dist_score(c1, c2):
    """
    Return the euclidean distance
    """
    return np.sqrt(np.sum((c1 - c2) ** 2))


def get_bounding_box(entity):
    """
    From [x,y,w,h] get the top left and bottom right points of the bounding box
    """
    return [entity[1] - entity[3] / 2, entity[2] - entity[4] / 2], [
        entity[1] + entity[3] / 2,
        entity[2] + entity[4] / 2,
    ]


def rotation_y(yaw):
    """
    Get rotaiton matrix around y axe
    """
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)

    return np.array([[cos_yaw, 0, sin_yaw], [0, 1, 0], [-sin_yaw, 0, cos_yaw]])


def rotation_x(pitch):
    """
    Get rotation matrix around x axe
    """
    cos_pitch = np.cos(pitch)
    sin_pitch = np.sin(pitch)

    return np.array([[1, 0, 0], [0, cos_pitch, -sin_pitch], [0, sin_pitch, cos_pitch]])
