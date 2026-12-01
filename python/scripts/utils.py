import numpy as np
import torch
import torch.nn.functional as F
from scripts.constantes import (
    CLASS_ENTITIES,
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
        self.ce = nn.CrossEntropyLoss()
        self.mse = nn.MSELoss()

    def forward(self, predictions, targets):
        # Apply bce on evry predictions but apply mse and ce only if the target grid have an entity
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
        # ce = self.ce(
        #     predictions[:, :, :, -len(CLASS_ENTITIES) :][haveAnEntity],
        #     targets[:, :, :, -len(CLASS_ENTITIES) :][haveAnEntity],
        # )

        loss = bce + ciou + mse
        losses = {"bce": bce, "ciou": ciou, "mse": mse}

        return loss, losses


def rotation_y(yaw):
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)

    return np.array([[cos_yaw, 0, sin_yaw], [0, 1, 0], [-sin_yaw, 0, cos_yaw]])


def rotation_x(pitch):
    cos_pitch = np.cos(pitch)
    sin_pitch = np.sin(pitch)

    return np.array([[1, 0, 0], [0, cos_pitch, -sin_pitch], [0, sin_pitch, cos_pitch]])
