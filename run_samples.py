import os
import time
import json
import urllib.request


from google import genai
from google.genai import types
from pydantic import BaseModel

# Τα 5 πεδία της φόρμας. Το "| None" σημαίνει ότι μπορεί να λείπει (null).
class Bill(BaseModel):
    fullName: str | None
    address: str | None
    postalCode: str | None
    city: str | None
    supplyNumber: str | None


# Οι οδηγίες προς το μοντέλο (στα αγγλικά, γιατί το μοντέλο τις καταλαβαίνει καλύτερα)
PROMPT = """You are reading a Greek household electricity bill. Extract these fields about the account holder and supply chain and return only JSON. 
Rules:
     fullName: the account holder named on the bill.
     address: street and number of the supply (the property the electricity goes to), not the providers adress and not a different mailing adress. Do not change the spelling of the address.
     postalCode: 5 digits.
     city: the city of the supply address.
     supplyNumber: the number labelled "Αριθμός παροχής" / "Αρ. Παροχής" / "Αριθμός Παροχής", not the customer code, contract number, bill number invoice number,
        or payment code.
     If a field is not on the bill return null, do not guess. Copy the text exactly as printed on the bill."""


# Το μοντέλο διαβάζεται από τη μεταβλητή GEMINI_MODEL. Αν δεν υπάρχει, χρησιμοποιείται το gemini-3.5-flash
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")

# Τιμές σε USD ανά 1.000.000 tokens: (είσοδος, έξοδος)
PRICES = {
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.8-flash": (0.75, 3.75),   
    "gemini-3.5-flash-lite": (0.30, 2.50),
}

# Παίρνουμε τις τιμές του μοντέλου που διαλέξαμε (αν το μοντέλο δεν υπάρχει στη λίστα, το πρόγραμμα σταματά)
INPUT_PRICE, OUTPUT_PRICE = PRICES[MODEL]


# Ζητάμε τη σημερινή ισοτιμία USD -> EUR από την υπηρεσία Frankfurter, μία φορά στην αρχή
with urllib.request.urlopen("https://api.frankfurter.dev/v2/rate/usd/eur") as r:
    rate_data = json.loads(r.read())

USD_TO_EURO = rate_data["rate"]
RATE_DATE = rate_data["date"]


client = genai.Client()
results = []

# Περνάμε έναν-έναν τους λογαριασμούς του φακέλου "samples"
for name in sorted(os.listdir("samples")):
    if not name.lower().endswith("pdf"):
        continue

    with open(os.path.join("samples", name), "rb") as f:
        data = f.read()
        
    # Στέλνουμε το αρχείο και τις οδηγίες στο μοντέλο και μετράμε πόση ώρα πήρε
    start = time.time()
    response = client.models.generate_content(
        model = MODEL,
        contents = [
            types.Part.from_bytes(data = data, mime_type = "application/pdf"),
            PROMPT,
        ],
        config = types.GenerateContentConfig(
            response_mime_type = "application/json",
            response_schema = Bill,
            temperature = 0,
        ),
    )
    seconds = time.time() - start

    # Πόσα tokens χρησιμοποιήθηκαν (το "thinking" χρεώνεται ως έξοδος)
    usage = response.usage_metadata
    input_tokens = usage.prompt_token_count
    output_tokens = usage.candidates_token_count or 0
    thinking_tokens = usage.thoughts_token_count or 0

    cost_usd = (input_tokens / 1_000_000 * INPUT_PRICE + (output_tokens + thinking_tokens) / 1_000_000 * OUTPUT_PRICE)
    cost_euro = cost_usd * USD_TO_EURO

    # Αποθηκεύουμε όλα τα στοιχεία αυτού του λογαριασμού, μαζί με τον υπολογισμό
    results.append({
        "file": name,
        "fields": json.loads(response.text),
        "seconds": round(seconds, 2),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
        "cost_usd": round(cost_usd, 6),
        "cost_euro": round(cost_euro, 6),
        "calculation": f"{input_tokens} / 1e6 * {INPUT_PRICE} + ({output_tokens} + {thinking_tokens}) / 1e6 * {OUTPUT_PRICE} = {cost_usd:.6f} USD; {cost_usd:.6f} * {USD_TO_EURO} = {cost_euro:.6f} EUR",
    })
    print(name, "done")

# Το τελικό αρχείο: μοντέλο, τιμές, ισοτιμία και τα αποτελέσματα των λογαριασμών
output = {
    "model" : MODEL,
    "input_price_per_million": INPUT_PRICE,
    "output_price_per_million": OUTPUT_PRICE,
    "usd_to_euro_rate": USD_TO_EURO,
    "rate_date": RATE_DATE,
    "bills": results,
}

with open("results_" + MODEL + ".json", "w", encoding = "utf-8") as f:
    json.dump(output, f, ensure_ascii = False, indent = 2)

print("saved")
