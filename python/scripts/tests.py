from scripts.utils import get_iou_score

b1 = [[0, 0], [10, 10]]
b2 = [[20, 20], [30, 30]]
print(get_iou_score(b1, b2))