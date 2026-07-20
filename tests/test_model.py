import numpy as np
import os
from PIL import Image
from backend.app.model.classifier import get_inference_engine
from backend.app.model.gradcam import generate_gradcam_visualization
from backend.app.config import settings

def test_inference_engine():
    engine = get_inference_engine()
    dummy_arr = np.uint8(np.random.normal(120, 25, (224, 224, 3)))
    dummy_img = Image.fromarray(dummy_arr)
    
    disease, conf, probs, tensor_img, pil_img = engine.predict(dummy_img)
    
    assert disease in settings.DISEASES
    assert 0.0 <= conf <= 1.0
    assert len(probs) == 8
    assert all(d in probs for d in settings.DISEASES)

def test_gradcam_generator():
    engine = get_inference_engine()
    dummy_arr = np.uint8(np.random.normal(120, 25, (224, 224, 3)))
    dummy_img = Image.fromarray(dummy_arr)
    
    disease, conf, probs, tensor_img, pil_img = engine.predict(dummy_img)
    class_idx = engine.diseases.index(disease)
    
    backbone = engine.model.backbone if engine.model else None
    target_layer = engine.model.target_layer if engine.model else None
    
    gradcam_path = generate_gradcam_visualization(
        model=backbone,
        target_layer=target_layer,
        tensor_img=tensor_img,
        pil_img=pil_img,
        class_idx=class_idx,
        filename_prefix="test_gradcam"
    )
    
    assert os.path.exists(gradcam_path)
