# app/main.py

from fastapi import FastAPI, HTTPException
import requests  # <-- NEW: Import the requests library
from .schemas import RawNoteInput, FinalOutput, ModelResults # Import your Pydantic schemas
from .pipeline import preprocess_text, generate_summary, generate_structured_note
import json 

app = FastAPI(title="SmartDoc NLP Engine")

# --- Praveen's API Configuration ---
# NOTE: Replace the placeholder IP and port with Praveen's actual API address.
PRAVEEN_API_URL = "http://127.0.0.1:8000/analyze_note"
# -----------------------------------

def get_praveen_results(text: str) -> ModelResults:
    """
    Function to call Praveen's external Deep Learning API.
    Handles connectivity and response parsing.
    """
    
    # Payload matching the expected input of Praveen's service (raw text)
    payload = {"raw_text": text}
    
    # Initialize a default, empty result for error handling
    default_results = ModelResults(
        specialty={"prediction": "UNKNOWN", "confidence": 0.0},
        entities=[]
    )
    
    try:
        # Make the synchronous POST request
        response = requests.post(PRAVEEN_API_URL, json=payload, timeout=10) # 10s timeout
        response.raise_for_status() # Raises an exception for 4xx or 5xx errors
        
        # Parse the JSON response
        data = response.json()
        
        # Return the data mapped to your Pydantic ModelResults schema
        return ModelResults(**data)
        
    except requests.exceptions.RequestException as e:
        # This handles connection errors, timeouts, and HTTP status errors (4xx/5xx)
        print(f"ERROR: Could not connect to Praveen's API at {PRAVEEN_API_URL}. Details: {e}")
        # Return the default, empty result to ensure the main pipeline doesn't crash
        return default_results

# NOTE: The /process-note endpoint below does NOT need to change, 
# as it still calls get_praveen_results() but now with the real logic.

@app.post("/process-note", response_model=FinalOutput)
async def process_note(input_data: RawNoteInput):
    """
    Main endpoint to process raw medical text and generate structured documentation.
    """
    try:
        #Text Preprocessing & Cleaning
        segmented_sentences = preprocess_text(input_data.raw_text)

        #Get Model Results (Praveen's API - LIVE CALL)
        praveen_data = get_praveen_results(input_data.raw_text)

        #Structured Note Generation
        structured_note = generate_structured_note(segmented_sentences, praveen_data.entities)

        #Summarization
        full_text = " ".join(segmented_sentences)
        summary = generate_summary(full_text)

        #Build Final Output
        final_output = FinalOutput(
            structured_note=structured_note,
            summary=summary,
            entities=praveen_data.entities,
            specialty=praveen_data.specialty['prediction']
        )
        
        return final_output

    except Exception as e:
        print(f"An unexpected internal error occurred during processing: {e}")
        # Return a 500 status for any uncaught errors in your pipeline
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")
