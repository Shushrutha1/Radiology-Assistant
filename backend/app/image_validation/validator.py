import cv2
import numpy as np
from PIL import Image
from typing import Dict, Any, List, Tuple
from backend.app.utils.logger import logger

class ImageQualityValidator:
    """
    Comprehensive Image Quality & Format Validation Engine for Chest X-Rays.
    Detects blur, low resolution, wrong orientation, non-chest X-ray images,
    and unsupported file formats.
    """
    ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".dcm"}
    MIN_RESOLUTION = (256, 256)
    RECOMMENDED_RESOLUTION = (512, 512)
    BLUR_THRESHOLD = 80.0 # Laplacian variance threshold

    def __init__(self):
        pass

    def validate(self, image_input, filename: str = "") -> Dict[str, Any]:
        """
        Validates an uploaded image for chest X-ray processing.
        Returns:
            Dictionary containing is_valid, status, issues list, recommendation, and metrics.
        """
        issues: List[str] = []
        status = "PASSED"
        metrics: Dict[str, Any] = {}

        # 1. Format Check
        if filename:
            ext = "." + filename.split(".")[-1].lower() if "." in filename else ""
            if ext and ext not in self.ALLOWED_EXTENSIONS:
                issues.append(f"Unsupported file format: {ext}. Allowed formats: {', '.join(self.ALLOWED_EXTENSIONS)}")
                status = "FAILED"

        # Load PIL image and OpenCV numpy array
        try:
            if isinstance(image_input, str):
                pil_img = Image.open(image_input).convert("RGB")
            elif isinstance(image_input, Image.Image):
                pil_img = image_input.convert("RGB")
            else:
                return {
                    "is_valid": False,
                    "status": "FAILED",
                    "issues": ["Invalid image input format."],
                    "recommendation": "Please upload a valid image file.",
                    "metrics": {}
                }
        except Exception as e:
            return {
                "is_valid": False,
                "status": "FAILED",
                "issues": [f"Unable to decode image file: {str(e)}"],
                "recommendation": "Please re-upload a valid uncorrupted image file.",
                "metrics": {}
            }

        w, h = pil_img.size
        metrics["resolution"] = f"{w}x{h}"
        metrics["width"] = w
        metrics["height"] = h

        # 2. Resolution Check
        if w < self.MIN_RESOLUTION[0] or h < self.MIN_RESOLUTION[1]:
            issues.append(f"Low resolution ({w}x{h}). Minimum required resolution is 256x256.")
            status = "FAILED"
        elif w < self.RECOMMENDED_RESOLUTION[0] or h < self.RECOMMENDED_RESOLUTION[1]:
            issues.append(f"Sub-optimal resolution ({w}x{h}). Recommended resolution is 512x512 or higher.")
            if status != "FAILED":
                status = "WARNING"

        # 3. Orientation & Aspect Ratio Check
        aspect_ratio = round(w / float(h), 2)
        metrics["aspect_ratio"] = aspect_ratio
        if aspect_ratio < 0.4 or aspect_ratio > 2.5:
            issues.append(f"Abnormal image aspect ratio ({aspect_ratio}). Image may be wrongly oriented or cropped.")
            if status != "FAILED":
                status = "WARNING"

        # Convert to OpenCV numpy arrays for signal processing
        img_np = np.array(pil_img)
        gray_img = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

        # 4. Blur Detection via Laplacian Variance
        laplacian_var = round(float(cv2.Laplacian(gray_img, cv2.CV_64F).var()), 2)
        metrics["blur_variance"] = laplacian_var
        if laplacian_var < self.BLUR_THRESHOLD:
            issues.append(f"Image appears blurry (Blur Variance score: {laplacian_var} < threshold {self.BLUR_THRESHOLD}).")
            if status != "FAILED":
                status = "WARNING"

        # 5. Contrast and Brightness Check
        mean_intensity = round(float(np.mean(gray_img)), 2)
        std_intensity = round(float(np.std(gray_img)), 2)
        metrics["mean_intensity"] = mean_intensity
        metrics["std_intensity"] = std_intensity

        if std_intensity < 15.0:
            issues.append("Image has extremely low contrast (flat illumination).")
            if status != "FAILED":
                status = "WARNING"
        if mean_intensity < 10.0 or mean_intensity > 245.0:
            issues.append("Image is severely over-exposed or under-exposed.")
            status = "FAILED"

        # 6. Non Chest X-Ray / Color Distribution Check
        # Medical X-rays are grayscale. High variance across RGB channels indicates a non-medical color photograph.
        if len(img_np.shape) == 3 and img_np.shape[2] == 3:
            r, g, b = img_np[:, :, 0], img_np[:, :, 1], img_np[:, :, 2]
            color_variance = round(float(np.mean(np.abs(r.astype(np.float32) - g.astype(np.float32))) +
                                          np.mean(np.abs(g.astype(np.float32) - b.astype(np.float32)))), 2)
            metrics["color_channel_variance"] = color_variance
            if color_variance > 35.0:
                issues.append("Vivid color detected. This image does not appear to be a standard grayscale chest X-ray.")
                status = "FAILED"

        # Generate final verdict and clinical recommendation
        is_valid = status != "FAILED"
        if status == "PASSED":
            recommendation = "Image quality meets all radiological standards for automated diagnostic inference."
        elif status == "WARNING":
            recommendation = "Image quality is sub-optimal but acceptable. Diagnostics will proceed with a lower confidence caution."
        else:
            recommendation = "Image quality check failed. Please re-upload a clear, high-resolution chest radiograph in upright orientation."

        logger.info(f"Image validation completed for '{filename}': Status={status}, Issues={issues}")

        return {
            "is_valid": is_valid,
            "status": status,
            "issues": issues,
            "recommendation": recommendation,
            "metrics": metrics
        }

_validator_instance = None

def get_image_validator() -> ImageQualityValidator:
    global _validator_instance
    if _validator_instance is None:
        _validator_instance = ImageQualityValidator()
    return _validator_instance
