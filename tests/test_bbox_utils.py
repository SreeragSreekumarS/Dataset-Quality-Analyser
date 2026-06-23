from utils.bbox_utils import iou, yolo_to_xyxy


def test_yolo_to_xyxy_and_iou_match():
    box = yolo_to_xyxy(0.5, 0.5, 0.2, 0.2)

    assert box.x1 == 0.4
    assert box.y1 == 0.4
    assert box.x2 == 0.6
    assert box.y2 == 0.6
    assert iou(box, box) == 1.0
