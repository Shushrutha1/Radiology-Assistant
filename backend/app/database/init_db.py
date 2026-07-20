from backend.app.database.connection import SessionLocal, init_database
from backend.app.database.crud import create_user, get_user_by_username, create_medical_document, get_all_medical_documents
from backend.app.utils.logger import logger

SEED_MEDICAL_KNOWLEDGE = [
    # 1. PNEUMONIA
    {
        "disease_name": "Pneumonia",
        "title": "Clinical Overview & Pathophysiology of Pneumonia",
        "category": "Overview",
        "content": "Pneumonia is an inflammatory infection of the lung parenchyma causing alveolar sacs to fill with exudate, pus, and fluid. On chest radiographs, it typically presents as dense focal consolidation, air bronchograms, or patchy ground-glass opacities.",
        "source_reference": "Radiopaedia & WHO Global Health Guidelines 2024"
    },
    {
        "disease_name": "Pneumonia",
        "title": "Causes and Etiology of Pneumonia",
        "category": "Causes",
        "content": "Caused by bacterial pathogens (Streptococcus pneumoniae, Haemophilus influenzae), viral agents (Influenza, SARS-CoV-2, RSV), or atypical fungal organisms. Aspiration pneumonia occurs following inhalation of gastric contents.",
        "source_reference": "ATS/IDSA Infectious Diseases Practice Guidelines"
    },
    {
        "disease_name": "Pneumonia",
        "title": "Clinical Symptoms & Risk Factors of Pneumonia",
        "category": "Symptoms",
        "content": "Key symptoms include productive cough with purulent sputum, fever, pleuritic chest pain, dyspnea, and tachypnea. Risk factors include elderly age, immunocompromised status, chronic pulmonary disease, and mechanical ventilation.",
        "source_reference": "Harrison's Principles of Internal Medicine"
    },
    {
        "disease_name": "Pneumonia",
        "title": "Standard Medical Treatment and Antibiotic Therapy",
        "category": "Treatment",
        "content": "Empiric antibiotic therapy based on severity: Amoxicillin/Clavulanate, Azithromycin, or Levofloxacin for community-acquired pneumonia. Hospitalized severe cases require IV Ceftriaxone plus Macrolides and supplemental oxygen.",
        "source_reference": "Clinical Infectious Diseases Medical Journal"
    },

    # 2. TUBERCULOSIS
    {
        "disease_name": "Tuberculosis",
        "title": "Radiological Features of Pulmonary Tuberculosis",
        "category": "Overview",
        "content": "Pulmonary Tuberculosis (TB) is a contagious mycobacterial infection. Chest X-ray characteristics include apical/subapical cavitary lesions, tree-in-bud nodular infiltrates, mediastinal lymphadenopathy, and Ghon complexes.",
        "source_reference": "WHO Tuberculosis Treatment Guidelines"
    },
    {
        "disease_name": "Tuberculosis",
        "title": "Symptoms, Contagion and Transmission of TB",
        "category": "Symptoms",
        "content": "Symptoms comprise persistent cough lasting over 3 weeks, hemoptysis (coughing blood), night sweats, weight loss, low-grade fever, and fatigue. Transmission occurs via airborne droplets from active pulmonary disease.",
        "source_reference": "CDC National Tuberculosis Surveillance System"
    },
    {
        "disease_name": "Tuberculosis",
        "title": "Pharmacotherapy & Treatment Protocols for TB",
        "category": "Treatment",
        "content": "First-line quadruple regimen RIPE for 2 months (Rifampicin, Isoniazid, Pyrazinamide, Ethambutol), followed by Rifampicin and Isoniazid for 4 additional months. Directly Observed Therapy (DOTS) is recommended.",
        "source_reference": "WHO End TB Strategy Guidance"
    },

    # 3. PLEURAL EFFUSION
    {
        "disease_name": "Pleural Effusion",
        "title": "Pathology and X-Ray Presentation of Pleural Effusion",
        "category": "Overview",
        "content": "Pleural effusion is an abnormal accumulation of fluid within the pleural cavity. On erect frontal chest X-rays, it manifests as blunting of the costophrenic angle, meniscus sign, and homogenous basilar opacity obscuring the diaphragm.",
        "source_reference": "Radiology Diagnostic Imaging Reference"
    },
    {
        "disease_name": "Pleural Effusion",
        "title": "Exudative vs Transudative Causes of Pleural Effusion",
        "category": "Causes",
        "content": "Transudates stem from systemic imbalance: Congestive Heart Failure, Cirrhosis, Nephrotic Syndrome. Exudates stem from local pleural inflammation: Bacterial pneumonia (parapneumonic), Malignancy, Pulmonary Embolism, and TB.",
        "source_reference": "Light's Criteria Clinical Review"
    },
    {
        "disease_name": "Pleural Effusion",
        "title": "Clinical Management and Thoracentesis",
        "category": "Treatment",
        "content": "Therapeutic thoracentesis for symptomatic dyspnea relief and diagnostic fluid analysis. Large or loculated effusions require chest tube drainage (thoracostomy) and treatment of underlying pathology.",
        "source_reference": "British Thoracic Society Pleural Disease Guidelines"
    },

    # 4. PNEUMOTHORAX
    {
        "disease_name": "Pneumothorax",
        "title": "Radiographic Identification of Pneumothorax",
        "category": "Overview",
        "content": "Pneumothorax is the presence of air in the pleural space leading to partial or complete lung collapse. Radiographs demonstrate a visceral pleural line separated from the chest wall with absent lung markings peripherally.",
        "source_reference": "Emergency Radiology Society Guidelines"
    },
    {
        "disease_name": "Pneumothorax",
        "title": "Tension Pneumothorax Emergency Protocols",
        "category": "Severity",
        "content": "Tension pneumothorax is a life-threatening medical emergency where intrapleural pressure displaces mediastinal structures, causing contralateral tracheal deviation and hypotension. Immediate needle decompression is mandatory.",
        "source_reference": "Advanced Trauma Life Support (ATLS)"
    },

    # 5. CARDIOMEGALY
    {
        "disease_name": "Cardiomegaly",
        "title": "Radiological Evaluation of Cardiomegaly",
        "category": "Overview",
        "content": "Cardiomegaly is enlargement of the cardiac silhouette. On a standard PA erect chest radiograph, cardiomegaly is identified when the Cardiothoracic Ratio (CTR) exceeds 50% (0.50).",
        "source_reference": "American Heart Association Radiology Manual"
    },
    {
        "disease_name": "Cardiomegaly",
        "title": "Etiology and Heart Failure Associations",
        "category": "Causes",
        "content": "Causes include hypertensive heart disease, ischemic cardiomyopathy, dilated cardiomyopathy, valvular insufficiency, pericardial effusion, and chronic volume overload.",
        "source_reference": "ACC/AHA Heart Failure Guidelines"
    },

    # 6. PULMONARY EDEMA
    {
        "disease_name": "Pulmonary Edema",
        "title": "Chest X-Ray Signs of Pulmonary Edema",
        "category": "Overview",
        "content": "Pulmonary Edema is fluid accumulation in the lung interstitium and alveoli. X-ray indicators include bilateral perihilar opacity ('bat-wing' or 'butterfly' appearance), Kerley B lines, cephalization of pulmonary vessels, and pleural effusions.",
        "source_reference": "Journal of Thoracic Imaging"
    },
    {
        "disease_name": "Pulmonary Edema",
        "title": "Emergency Pharmacotherapy and Management",
        "category": "Treatment",
        "content": "Management includes IV loop diuretics (Furosemide), nitrates (Nitroglycerin) for preload reduction, oxygen therapy (CPAP/BiPAP), and positioning the patient upright.",
        "source_reference": "ESC Acute Heart Failure Guidelines"
    },

    # 7. ATELECTASIS
    {
        "disease_name": "Atelectasis",
        "title": "Understanding Pulmonary Atelectasis",
        "category": "Overview",
        "content": "Atelectasis refers to incomplete expansion or collapse of lung parenchyma. Radiographic features include localized increased opacity, displacement of interlobar fissures, crowding of pulmonary vessels, and ipsilateral tracheal or mediastinal shift.",
        "source_reference": "Thoracic Radiology Standard Definitions"
    },

    # 8. LUNG CANCER
    {
        "disease_name": "Lung Cancer",
        "title": "Radiological Screening and Nodular Manifestations",
        "category": "Overview",
        "content": "Pulmonary Malignancy presents as spiculated lung mass, solitary pulmonary nodule (>3cm), hilar enlargement, non-resolving consolidation, or lobar collapse secondary to endobronchial obstruction.",
        "source_reference": "NCCN Oncology Clinical Practice Guidelines"
    },
    {
        "disease_name": "Lung Cancer",
        "title": "Diagnostic Workup and Treatment Options",
        "category": "Treatment",
        "content": "Diagnostic evaluation requires high-resolution CT, PET-CT, and tissue biopsy. Treatment modalities encompass surgical resection, chemotherapy, targeted immunotherapy, and radiation therapy based on staging.",
        "source_reference": "IASLC Lung Cancer Staging Manual"
    }
]

def seed_database():
    """Populates the database with initial users and medical documents."""
    init_database()
    db = SessionLocal()
    try:
        # Create default user if not exists
        if not get_user_by_username(db, "dr_smith"):
            create_user(
                db=db,
                username="dr_smith",
                email="dr.smith@hospital.org",
                role="Senior Radiologist"
            )
            logger.info("Created default user: dr_smith (Senior Radiologist)")

        # Seed medical documents
        existing_docs = get_all_medical_documents(db)
        if len(existing_docs) < len(SEED_MEDICAL_KNOWLEDGE):
            for doc in SEED_MEDICAL_KNOWLEDGE:
                create_medical_document(
                    db=db,
                    disease_name=doc["disease_name"],
                    title=doc["title"],
                    category=doc["category"],
                    content=doc["content"],
                    source_reference=doc["source_reference"]
                )
            logger.info(f"Seeded {len(SEED_MEDICAL_KNOWLEDGE)} medical knowledge documents into SQLite.")
        else:
            logger.info("Medical knowledge documents already populated in database.")
    except Exception as e:
        logger.error(f"Error seeding database: {e}")
        db.rollback()
    finally:
        db.close()

if __name__ == "__main__":
    seed_database()
