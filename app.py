import json
import os

from fastapi import FastAPI, UploadFile
from google import genai
from google.genai import types
from pydantic import BaseModel
from fastapi.responses import FileResponse


class Bill(BaseModel):
    fullName: str | None
    address: str | None
    postalCode: str | None
    city: str | None
    supplyNumber: str | None


PROMPT = """You are reading a Greek household electricity bill. Extract these fields about the account holder and supply chain and return only JSON. 
Rules:
     fullName: the account holder named on the bill.
     address: street and number of the supply (the property the electricity goes to), not the providers adress and not a different mailing adress. Do not change the spelling of the address.
     postalCode: 5 digits.
     city: the city of the supply address.
     supplyNumber: the number labelled "Αριθμός παροχής" / "Αρ. Παροχής" / "Αριθμός Παροχής", not the customer code, contract number, bill number invoice number,
        or payment code.
     If a field is not on the bill return null, do not guess. Copy the text exactly as printed on the bill."""

app = FastAPI()
client = genai.Client()

# Η αρχική σελίδα: στέλνει το index.html στον browser
@app.get("/")
def home():
    return FileResponse("index.html")

# Δέχεται το αρχείο του λογαριασμού, ρωτάει το μοντέλο και επιστρέφει τα 5 πεδία
@app.post("/extract")
def extract(file: UploadFile):
    data = file.file.read()

    response = client.models.generate_content(
        model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash"),
        contents = [
            types.Part.from_bytes(data = data, mime_type = file.content_type),
            PROMPT,
        ],
        config = types.GenerateContentConfig(
            response_mime_type = "application/json",
            response_schema = Bill,
            temperature = 0,
        ),
    )

    print(response.model_version)

    # Βγάζει το κενό από τον ΤΚ (π.χ. "113 62" -> "11362")
    result = json.loads(response.text)
    if result["postalCode"]:
        result["postalCode"] = result["postalCode"].replace(" ","")
    return result

# Δέχεται τα στοιχεία που έλεγξε ο χρήστης και τα αποθηκεύει (μία γραμμή ανά υποβολή)
@app.post("/submit")
def submit(bill: Bill):
    with open("submissions.txt", "a", encoding = "utf-8") as f:
        f.write(bill.model_dump_json() + "\n")
    return {"message": "saved"}