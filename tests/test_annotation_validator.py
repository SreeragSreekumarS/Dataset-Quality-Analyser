from database.models import AnnotationRecord
from modules.annotation_validator import AnnotationValidator


def test_validator_flags_out_of_range_yolo_box():
    annotation = AnnotationRecord(
        dataset_id=1,
        image_path="image.jpg",
        annotation_path="labels/image.txt",
        class_id=0,
        x_center=1.2,
        y_center=0.5,
        width=0.2,
        height=0.2,
        line_number=1,
    )

    issues = AnnotationValidator().validate([annotation])

    assert len(issues) == 1
    assert issues[0].severity == "error"
