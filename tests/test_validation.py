import numpy as np
import cv2
from PIL import Image
from backend.app.image_validation.validator import get_image_validator

def test_valid_image():
    validator = get_image_validator()
    arr = np.uint8(np.random.normal(128, 30, (512, 512)))
    img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB))
    res = validator.validate(img, filename="chest_xray.png")
    assert res["is_valid"] is True
    assert res["status"] in ["PASSED", "WARNING"]

def test_low_resolution_image():
    validator = get_image_validator()
    arr = np.uint8(np.random.normal(128, 30, (100, 100)))
    img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB))
    res = validator.validate(img, filename="small_xray.png")
    assert res["status"] == "FAILED"
    assert any("Low resolution" in issue for issue in res["issues"])

def test_vivid_color_non_xray():
    validator = get_image_validator()
    color_arr = np.zeros((512, 512, 3), dtype=np.uint8)
    color_arr[:, :, 0] = 255 # Pure Red
    img = Image.fromarray(color_arr)
    res = validator.validate(img, filename="photo.png")
    assert res["status"] == "FAILED"
    assert any("Vivid color" in issue for issue in res["issues"])
