from typing import Dict, Any
from backend.app.agents.base_agent import BaseAgent
from backend.app.model.classifier import get_inference_engine
from backend.app.model.gradcam import generate_gradcam_visualization

class DiseaseDetectionAgent(BaseAgent):
    """
    Agent 1: Disease Detection Agent
    Accepts uploaded chest X-ray, preprocesses image, predicts top disease and multi-label probabilities,
    and generates Grad-CAM explainability heatmap.
    """
    def __init__(self):
        super().__init__("Disease Detection Agent")
        self.engine = get_inference_engine()

    def execute(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Inputs:
            - image_input: PIL Image or file path
            - patient_id: string
        """
        self.log("Preprocessing image and executing deep neural network inference...")
        image_input = inputs.get("image_input")
        patient_id = inputs.get("patient_id", "P-UNKNOWN")

        predicted_disease, confidence, all_probs, tensor_img, pil_img = self.engine.predict(image_input)
        self.log(f"Inference complete: Predicted {predicted_disease} with confidence {confidence*100:.1f}%")

        # Generate Grad-CAM visualization
        class_idx = self.engine.diseases.index(predicted_disease)
        backbone = self.engine.model.backbone if self.engine.model else None
        target_layer = self.engine.model.target_layer if self.engine.model else None
        
        gradcam_path = generate_gradcam_visualization(
            model=backbone,
            target_layer=target_layer,
            tensor_img=tensor_img,
            pil_img=pil_img,
            class_idx=class_idx,
            filename_prefix=f"gradcam_{patient_id}"
        )

        return {
            "predicted_disease": predicted_disease,
            "confidence_score": confidence,
            "all_probabilities": all_probs,
            "gradcam_path": gradcam_path,
            "pil_image": pil_img,
            "tensor_img": tensor_img
        }
