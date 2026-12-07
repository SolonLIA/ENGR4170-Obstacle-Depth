import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CameraCalibration:

    height_m: float
    pitch_deg: float
    fy_px: float
    cy_px: float

    def __post_init__(self):

        values = (
            self.height_m,
            self.pitch_deg,
            self.fy_px,
            self.cy_px
        )

        if not all(math.isfinite(v) for v in values):
            raise ValueError("Non-finite calibration value")

        if self.height_m <= 0:
            raise ValueError("Camera height must be positive")

        if not -89 < self.pitch_deg < 89:
            raise ValueError("Invalid camera pitch")

        if self.fy_px <= 0:
            raise ValueError("Focal length must be positive")

        if self.cy_px < 0:
            raise ValueError("Invalid principal point")


def estimate_distance(
    contact_y,
    calibration,
    max_distance_m=20.0
):

    if not math.isfinite(contact_y):
        return None

    if not math.isfinite(max_distance_m):
        raise ValueError("Invalid maximum distance")

    if max_distance_m <= 0:
        raise ValueError("Invalid maximum distance")

    theta = math.radians(calibration.pitch_deg)

    beta = math.atan(
        (contact_y - calibration.cy_px)
        / calibration.fy_px
    )

    alpha = theta + beta

    # Reject rays above the horizon or
    # pointing vertically down / behind the camera.
    if not 0 < alpha < math.pi / 2:
        return None

    distance = (
        calibration.height_m / math.tan(alpha)
    )

    if not math.isfinite(distance):
        return None

    if not 0 < distance <= max_distance_m:
        return None

    return distance


def estimate_bbox_distance(
    bbox,
    frame_width,
    frame_height,
    calibration,
    max_distance_m=20.0
):

    x1, y1, x2, y2 = map(float, bbox)

    if not all(
        math.isfinite(v)
        for v in (x1, y1, x2, y2)
    ):
        return None

    # Reject invalid or potentially truncated boxes.
    if not (
        0 < x1 < x2 < frame_width - 1
        and 0 < y1 < y2 < frame_height - 1
    ):
        return None

    if not 0 <= calibration.cy_px < frame_height:
        return None

    # Bottom-center is our estimated ground contact.
    return estimate_distance(
        y2,
        calibration,
        max_distance_m
    )


def run_self_test():

    print("=== DISTANCE ESTIMATION TEST ===")

    calibration = CameraCalibration(
        height_m=1.0,
        pitch_deg=30.0,
        fy_px=600.0,
        cy_px=360.0
    )

    print("\nSynthetic camera calibration:")
    print(calibration)

    print("\nReference     Estimated     Error")

    for reference in [1.0, 2.0, 3.0, 5.0, 10.0]:

        # Project a known ground-plane point
        # into the synthetic camera image.
        alpha = math.atan(
            calibration.height_m / reference
        )

        beta = (
            alpha
            - math.radians(calibration.pitch_deg)
        )

        pixel_y = (
            calibration.cy_px
            + calibration.fy_px * math.tan(beta)
        )

        estimated = estimate_distance(
            pixel_y,
            calibration
        )

        assert estimated is not None

        error = abs(estimated - reference)

        assert error < 1e-9

        print(
            f"{reference:8.2f} m "
            f"{estimated:10.4f} m "
            f"{error:10.6f} m"
        )

    print("\n=== INVALID GEOMETRY TESTS ===")

    assert estimate_distance(
        0, calibration
    ) is None

    assert estimate_bbox_distance(
        (100, 200, 300, 719),
        1280, 720, calibration
    ) is None

    assert estimate_bbox_distance(
        (300, 200, 100, 500),
        1280, 720, calibration
    ) is None

    assert estimate_distance(
        float("nan"), calibration
    ) is None

    valid = estimate_bbox_distance(
        (100, 200, 300, 500),
        1280, 720, calibration
    )

    assert valid is not None

    print("Above-horizon rejection: PASSED")
    print("Truncated bounding box rejection: PASSED")
    print("Invalid bounding box rejection: PASSED")
    print("Non-finite input rejection: PASSED")
    print("Valid bounding box calculation: PASSED")

    print("\nDISTANCE ESTIMATION SELF-TEST PASSED")


if __name__ == "__main__":
    run_self_test()
