# app/pipeline.py

from typing import List, Any
import re
from nltk.tokenize import sent_tokenize
from transformers import BartForConditionalGeneration, BartTokenizer
from .schemas import Entity

# ----------------------------------------------------------------------
# TEXT PREPROCESSING
# ----------------------------------------------------------------------

# A. Abbreviation Dictionary (Expanded List)
ABBREVIATION_MAP = {
    # Common Clinical Terms
    "pt": "patient",
    "SOB": "shortness of breath",
    "MI": "myocardial infarction",
    "BP": "blood pressure",
    "DM": "diabetes mellitus",
    "fx": "fracture",
    "HTN": "hypertension",
    "CAD": "coronary artery disease",
    "COPD": "chronic obstructive pulmonary disease",
    "c/o": "complaints of",
    "H/O": "history of",
    "Hx": "history",
    "PMH": "past medical history",
    "PHx": "past history",
    "EtOH": "alcohol",
    "WNL": "within normal limits",
    "R/O": "rule out",
    "Dx": "diagnosis",
    "Tx": "treatment",
    "Sx": "symptoms",
    "PE": "physical exam",
    
    # Medication/Prescription Terms
    "bid": "twice a day",
    "tid": "three times a day",
    "qid": "four times a day",
    "qd": "every day",
    "q.d.": "every day",
    "qod": "every other day",
    "prn": "as needed",
    "stat": "immediately",
    "po": "by mouth",
    "IV": "intravenous",
    "IM": "intramuscular",
    "subq": "subcutaneous",
    "Rx": "prescription",
    
    # Vitals/Measurements
    "Tmax": "maximum temperature",
    "HR": "heart rate",
    "RR": "respiratory rate",
    "VSS": "vital signs stable",
    "P.E.": "pulmonary embolism", 
    "kg": "kilograms",
    "mg": "milligrams",
}

def expand_abbreviations(text: str) -> str:
    """Standardize medical abbreviations."""
    words = text.split()
    expanded_words = [ABBREVIATION_MAP.get(word, word) for word in words]
    return " ".join(expanded_words)

def clean_fillers_and_typos(text: str) -> str:
    """Remove filler words and perform basic cleaning."""
    # Remove filler words ("um", "uh", "like")
    text = re.sub(r'\b(um|uh|like)\b', '', text, flags=re.IGNORECASE)
    # Basic capitalization correction
    text = text[0].upper() + text[1:] if text else text
    return text.strip()

def preprocess_text(raw_text: str) -> List[str]:
    """Combines cleaning and uses NLTK for sentence segmentation."""
    # 1. Clean up
    cleaned = clean_fillers_and_typos(raw_text)
    
    # 2. Expand abbreviations
    expanded = expand_abbreviations(cleaned)
    
    # 3. Segment sentences (using NLTK)
    sentences = sent_tokenize(expanded)
    
    return sentences

# ----------------------------------------------------------------------
# SUMMARY GENERATION USING DISTILBART (Optimized for Speed)
# ----------------------------------------------------------------------

SUM_TOKENIZER = None
SUM_MODEL = None
MODEL_NAME = "sshleifer/distilbart-cnn-12-6" # Smaller, faster model

def initialize_summarizer():
    """Initializes the model and tokenizer globally only once."""
    global SUM_TOKENIZER, SUM_MODEL
    
    if SUM_MODEL is None:
        print("--- Initializing DISTILBART Summarization Model ---")
        SUM_TOKENIZER = BartTokenizer.from_pretrained(MODEL_NAME)
        SUM_MODEL = BartForConditionalGeneration.from_pretrained(MODEL_NAME)
        print("--- Model Initialization Complete ---")

def generate_summary(text: str) -> str:
    """Generates a concise summary (50-75 words) using BART."""
    initialize_summarizer() # Initialization is called here
    
    input_text = " ".join(text) if isinstance(text, list) else text
    inputs = SUM_TOKENIZER([input_text], max_length=1024, return_tensors='pt', truncation=True)
    summary_ids = SUM_MODEL.generate(
        inputs['input_ids'], 
        num_beams=4, 
        max_length=75, 
        min_length=50, 
        early_stopping=True
    )
    summary = SUM_TOKENIZER.decode(summary_ids[0], skip_special_tokens=True)
    return summary

# ----------------------------------------------------------------------
# STRUCTURED NOTE GENERATION (Enhanced Rule-Based Logic)
# ----------------------------------------------------------------------

def generate_structured_note(sentences: List[str], entities: List[Entity]) -> dict:
    """Labels sentences and fills the structured note template using expanded rule-based logic."""
    
    # Template to fill
    structured_output = {
        "chief_complaint": "",
        "history_present_illness": "",
        "past_medical_history": "",
        "medications": [],
        "assessment": "",
        "plan": []
    }
    
    # 1. Extract lists of entities for easy lookup (using dot notation for Pydantic Entity)
    medications = [e.text for e in entities if e.type == 'MEDICATION']
    diagnoses = [e.text for e in entities if e.type == 'DIAGNOSIS']
    
    # Assign Medications directly (from NER)
    structured_output['medications'] = list(set(medications)) 
    
    # 2. Define Comprehensive Rule-Based Keywords
    cc_keywords = ["complaint of", "presents with", "came in with", "reports", "chief complaint", "c/o"]
    pmh_keywords = ["history of", "past medical history", "known to have", "has a hx of", "PMH"]
    
    assessment_keywords = ["impression is", "diagnosis is", "assessment of", "probable", "likely", "A/P"]
    plan_keywords = ["will order", "plan to", "follow up in", "recommendation is", "continue", "start", "stop", "Rx"]

    unclassified_sentences = []
    
    # 3. Process Sentences
    for sentence in sentences:
        lower_s = sentence.lower()
        classified = False
        
        # A. CHIEF COMPLAINT (CC) - Must be the first one found
        if not structured_output['chief_complaint'] and any(k in lower_s for k in cc_keywords):
            structured_output['chief_complaint'] = sentence.strip('.')
            classified = True
        
        # B. ASSESSMENT
        elif any(k in lower_s for k in assessment_keywords) or any(d.lower() in lower_s for d in diagnoses):
            # If the diagnosis itself is mentioned, it's often in the assessment
            structured_output['assessment'] += (sentence.strip('.') + ' ')
            classified = True
            
        # C. PLAN
        elif any(k in lower_s for k in plan_keywords):
            structured_output['plan'].append(sentence.strip('.'))
            classified = True
            
        # D. PAST MEDICAL HISTORY (PMH) - Separate PMH sentences from HPI
        elif any(k in lower_s for k in pmh_keywords):
            structured_output['past_medical_history'] += (sentence.strip('.') + ' ')
            classified = True
        
        # E. UNCLASSIFIED (HPI) - Everything else
        if not classified:
            unclassified_sentences.append(sentence)
            
    # Finalize HPI
    structured_output['history_present_illness'] = ' '.join(unclassified_sentences).strip()
    
    # Add extracted diagnoses to PMH if PMH field is still empty (fallback)
    if not structured_output['past_medical_history'].strip() and diagnoses:
        structured_output['past_medical_history'] = ' '.join(list(set(diagnoses))) 

    # Clean up final whitespace
    structured_output['assessment'] = structured_output['assessment'].strip()
    structured_output['past_medical_history'] = structured_output['past_medical_history'].strip()

    return structured_output