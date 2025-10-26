from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

# Input Schema (Vaibhavi -> Abhishek)
class RawNoteInput(BaseModel):
    raw_text: str = Field(..., description="Doctor's raw typed or dictated text.")
    doctor_id: str
    patient_id: str
    specialty_hint: Optional[str] = None

# NER Entity Schema (from Praveen)
class Entity(BaseModel):
    text: str
    type: str # e.g., "SYMPTOM", "DIAGNOSIS"
    confidence: float

# Model Results (Praveen -> Abhishek)
class ModelResults(BaseModel):
    specialty: Dict[str, Any]
    entities: List[Entity]

# Final Output Schema (Abhishek -> Vaibhavi)
class StructuredNote(BaseModel):
    chief_complaint: str
    history_present_illness: str
    medications: List[str]
    # Add other required fields: past_medical_history, assessment, plan, etc.

class FinalOutput(BaseModel):
    structured_note: StructuredNote
    summary: str
    entities: List[Entity]
    specialty: str