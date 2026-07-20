from typing import Dict, Any
from backend.app.agents.base_agent import BaseAgent
from backend.app.image_validation.validator import get_image_validator

class ValidationAgent(BaseAgent):
    """
    Agent 2: Validation Agent
    Validates image quality, resolution, blur, format, orientation, and non-chest X-ray anomalies.
    Also evaluates prediction confidence scores.
    """
    def __init__(self):
        super().__init__("Validation Agent")
        self.validator = get_image_validator()

    def execute(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Inputs:
            - image_input: PIL Image or file path
            - filename: string
            - confidence_score: optional float (for post-prediction validation)
        """
        self.log("Evaluating chest X-ray image quality and format...")
        image_input = inputs.get("image_input")
        filename = inputs.get("filename", "")
        
        validation_result = self.validator.validate(image_input, filename=filename)

        # Post-prediction confidence score evaluation
        confidence = inputs.get("confidence_score")
        if confidence is not None:
            if confidence < 0.60:
                validation_result["status"] = "WARNING" if validation_result["status"] != "FAILED" else "FAILED"
                validation_result["issues"].append(
                    f"Low model prediction confidence ({confidence * 100:.1f}%). Clinical review strongly recommended."
                )

        self.log(f"Validation finished. Verdict: {validation_result['status']}")
        return validation_result
