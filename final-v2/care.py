"""Static educational navigation, not a clinical recommendation engine."""
SPECIALTIES = {
    "digestive": "Gastroenterology / Gastroenterología",
    "eye_nose": "Allergy & immunology, ophthalmology or ENT / Alergología, oftalmología u otorrinolaringología",
    "headache": "Neurology / Neurología",
    "musculoskeletal": "Orthopedics or physical medicine / Ortopedia o medicina física",
    "respiratory": "Pulmonology or ENT / Neumología u otorrinolaringología",
    "skin": "Dermatology / Dermatología",
    "urinary": "Urology / Urología",
}

EMERGENCY_HTML = """<div style="border:2px solid #b91c1c;border-radius:12px;padding:14px;background:#fff1f2;color:#881337">
<strong style="color:#881337">Emergency access (United States) / Emergencias (Estados Unidos)</strong>
<p style="color:#881337">For a real emergency, call 911 immediately; outside the U.S., use your local emergency number. / Ante una emergencia real, llama al 911; fuera de EE. UU., usa el número local.</p>
<a href="tel:911" style="display:inline-block;padding:12px 22px;border-radius:8px;background:#b91c1c;color:#ffffff;font-weight:bold;text-decoration:none">☎ Call 911 / Llamar al 911</a>
<p style="color:#881337;font-size:13px">Opens a compatible phone dialer; does not dispatch help automatically. On a desktop without calling support, dial 911 on a phone. Never test the button by placing a real call. / Abre el marcador compatible; no envía ayuda automáticamente. No hagas llamadas de prueba.</p>
<a href="https://www.911.gov/calling-911/" style="color:#881337">Official 911 guidance / Guía oficial</a></div>"""

OTC_LIBRARY = """## Medication education / Información sobre medicamentos
This independent reference is **not selected by the AI**. It does not recommend taking any product, determine suitability, or provide dosing. / Esta biblioteca no se selecciona mediante IA ni indica qué tomar, su idoneidad o dosis.

| OTC class or example | General labeled purpose / Uso general |
|---|---|
| Acetaminophen / Paracetamol | Temporary pain and fever relief / Alivio temporal del dolor y la fiebre |
| Ibuprofen (NSAID / AINE) | Temporary pain and fever relief / Alivio temporal del dolor y la fiebre |
| Antihistamines / Antihistamínicos | Certain allergy symptoms / Algunos síntomas alérgicos |
| Antacids / Antiácidos | Occasional heartburn / Acidez ocasional |

**Ask a pharmacist or clinician before use**; suitability depends on age, pregnancy, allergies, medical conditions and other medicines. Acetaminophen overdose can injure the liver; avoid duplicate active ingredients. NSAIDs may cause stomach bleeding or kidney problems and may be unsuitable during pregnancy. Some antihistamines cause drowsiness. Read the Drug Facts label. Never delay urgent care for medication. / **Consulta a un farmacéutico o médico antes de usar medicamentos**; revisa la etiqueta, las contraindicaciones e interacciones. No retrases la atención urgente.

Sources / Fuentes: [FDA OTC medicines](https://www.fda.gov/drugs/understanding-over-counter-medicines/over-counter-medicines-whats-right-you) · [FDA Drug Facts](https://www.fda.gov/drugs/understanding-over-counter-medicines/over-counter-drug-facts-label) · [FDA pain relievers](https://www.fda.gov/drugs/understanding-over-counter-medicines/safe-use-over-counter-pain-relievers-and-fever-reducers).
"""

def care_information(result):
    """Never return medication suggestions or urgency estimates from a model."""
    state = result.get("state")
    if state == "warning":
        return ("### Emergency information / Información de emergencia\n"
                "If this is a real emergency in the U.S., call 911 now. "
                "No medication or specialist suggestion is generated. / "
                "Si es una emergencia real en EE. UU., llama al 911. "
                "No se generan sugerencias de medicamentos ni especialistas.")
    if state != "topic":
        return ("### No individualized guidance / Sin orientación individual\n"
                "The system cannot assess urgency or choose a clinician. "
                "For real health concerns, consult a qualified clinician. / "
                "Consulta a un profesional de salud; este sistema no evalúa urgencia.")
    field = SPECIALTIES.get(result.get("topic"))
    if not field:
        return care_information({})
    return ("### Care navigation education / Orientación educativa\n"
            "Primary care is a general starting point for non-emergency health concerns; "
            "a clinician can decide whether a referral is needed. / Atención primaria "
            "puede orientar consultas no urgentes y decidir si se necesita una derivación.\n\n"
            "**Related specialty examples (not a referral) / Ejemplos de especialidades (no es una derivación):** "
            + field + "\n\n"
            "The model only identifies a text topic; it cannot determine which doctor or medicine you need. "
            "/ El modelo no determina qué médico o medicamento necesitas.\n\n"
            "[MedlinePlus: primary care](https://medlineplus.gov/ency/article/001939.htm)")

# Contextual retrieval of fixed, source-linked educational passages.
# Never infer a diagnosis, medication eligibility, or safe urgency from the classifier.
import re
import unicodedata

def _norm(text):
    return re.sub(r"[^a-z0-9]+", " ", "".join(c for c in unicodedata.normalize("NFKD", (text or "").lower()) if not unicodedata.combining(c))).strip()

EXTRA_ALERT = r"\b(?:chest pressure|presion en el pecho|opresion en el pecho|shortness of breath|falta de aire|me falta el aire|no puedo respirar|worst headache|peor dolor de cabeza|sudden severe headache|dolor de cabeza repentino e intenso|throat swelling|swollen tongue|lengua hinchada|garganta hinchada|passed out|me desmaye|face drooping|cara caida|vomiting blood|vomito sangre)\b"
CAUTION = r"\b(?:severe|intense|intenso|intensa|insoportable|fuerte|sudden|repentino|repentina|fall|fell|caida|accident|accidente|injury|lesion|deformity|deformidad|cannot move|no puedo mover|fever|fiebre|numbness|entumecimiento|weakness|debilidad|sweating|sudoracion|dizziness|mareo|pregnant|embarazada|child|nino|nina|baby|bebe|blood|sangre|kidney|rinon|renal|liver|higado|ulcer|ulcera|anticoagulant|anticoagulante|allergic to|alergico a|alergica a)\b"

PAIN_PRECAUTIONS = """**Precautions / Precauciones:** A pharmacist or clinician should check suitability before use. Acetaminophen: liver disease, alcohol use and duplicate ingredients matter. Ibuprofen: stomach ulcers/bleeding, kidney or heart disease, anticoagulants, NSAID allergy and pregnancy can make it unsuitable. Do not combine NSAIDs. Follow the label; no dosage is generated. / Consulta al farmacéutico o médico: enfermedad hepática, alcohol, ingredientes duplicados, úlceras, sangrado, enfermedad renal o cardíaca, anticoagulantes, alergias y embarazo pueden cambiar la seguridad. No combines AINE. Sigue la etiqueta.
[FDA: safe use of OTC pain relievers](https://www.fda.gov/drugs/understanding-over-counter-medicines/safe-use-over-counter-pain-relievers-and-fever-reducers)"""

# topic, explicit text anchor, educational passage, source
CONTEXT = (
    ("musculoskeletal", r"\b(?:shoulder|hombro)\b", """**Shoulder pain / Dolor de hombro.** MedlinePlus discusses acetaminophen (paracetamol) and ibuprofen as examples of temporary pain relief for some shoulder problems; a pharmacist must establish whether either is appropriate. / MedlinePlus describe paracetamol e ibuprofeno como opciones de alivio temporal en algunos problemas de hombro; consulta si son apropiados. A primary care clinician can assess the cause and consider orthopedics or sports medicine. / Atención primaria puede valorar y derivar a traumatología o medicina deportiva. Sudden crushing pressure, chest discomfort, breathlessness, sweating or dizziness may require emergency help; severe injury or inability to move the arm requires prompt assessment. / La opresión repentina, molestias de pecho, falta de aire, sudoración o mareo pueden requerir emergencias; lesión grave o incapacidad de mover el brazo requiere valoración inmediata.
""" + PAIN_PRECAUTIONS, "https://medlineplus.gov/ency/article/003171.htm"),
    ("musculoskeletal", r"\b(?:knee|rodilla|ankle|tobillo|joint|articulacion|hip|cadera)\b", """**Joint pain / Dolor articular.** MedlinePlus describes acetaminophen as one example of temporary soreness relief; the cause needs assessment. / MedlinePlus menciona el paracetamol para aliviar temporalmente algunas molestias; hay que evaluar la causa. Primary care may consider orthopedics or rheumatology. / Atención primaria puede valorar traumatología o reumatología.
""" + PAIN_PRECAUTIONS, "https://medlineplus.gov/ency/article/003261.htm"),
    ("headache", r"\b(?:headache|dolor de cabeza|duele la cabeza)\b", """**Headache information / Información sobre cefalea.** Acetaminophen and ibuprofen are discussed for some common headaches, not every cause; check suitability first. / Paracetamol e ibuprofeno se describen para algunas cefaleas comunes; consulta su idoneidad. Primary care can assess recurrent headaches and consider neurology. / Atención primaria puede valorar cefaleas recurrentes y derivar a neurología. Sudden severe headache or new neurological symptoms require emergency assessment. / Cefalea súbita intensa o síntomas neurológicos nuevos requieren valoración de emergencia.
""" + PAIN_PRECAUTIONS, "https://medlineplus.gov/ency/article/003024.htm"),
    ("digestive", r"\b(?:heartburn|acidez)\b", """**Heartburn information / Información sobre acidez.** OTC antacids can relieve occasional heartburn; ask a pharmacist about interactions, kidney disease and suitability. / Los antiácidos pueden aliviar acidez ocasional; consulta interacciones, enfermedad renal e idoneidad. Primary care can assess recurrent symptoms and consider gastroenterology. Chest discomfort may have other causes; seek emergency help for possible heart attack symptoms. / Atención primaria puede valorar síntomas recurrentes y derivar a gastroenterología; las molestias de pecho pueden tener otras causas.""", "https://medlineplus.gov/ency/patientinstructions/000198.htm"),
    ("eye_nose", r"\b(?:sneeze|sneezing|estornudo|estornudos|estornudar|pollen|polen)\b", """**Allergy symptom information / Información sobre síntomas alérgicos.** Antihistamines are used for certain allergies; this text match does not establish an allergy. / Los antihistamínicos se usan en algunas alergias, pero no se ha diagnosticado una alergia. Some cause drowsiness; ask a pharmacist about other medicines, age and pregnancy. / Algunos causan somnolencia; consulta interacciones, edad y embarazo. Primary care can consider an allergist. / Atención primaria puede derivar a alergología. Breathing difficulty or tongue/throat swelling needs emergency help. / Dificultad respiratoria o hinchazón de lengua/garganta requiere emergencias.""", "https://medlineplus.gov/ency/patientinstructions/000549.htm"),
)

def contextual_information(text, result):
    base = care_information(result)
    if result.get("state") != "topic":
        return base
    normalized = _norm(text)
    if re.search(EXTRA_ALERT, normalized) or re.search(CAUTION, normalized):
        return ("### Clinical review needed / Consulta profesional\n"
                "The text contains a potential warning or medication-related precaution. "
                "This prototype cannot establish urgency or medication suitability; no medication examples are selected. "
                "Seek medical evaluation, and call emergency services for a real emergency. / "
                "El texto contiene una posible alerta o precaución. No se seleccionan medicamentos. "
                "Busca valoración médica y llama a emergencias si es una emergencia real.")
    matches = [item for item in CONTEXT if re.search(item[1], normalized)]
    if len(matches) != 1 or matches[0][0] != result.get("topic"):
        return base + "\n\n**Medication information / Medicamentos:** No sufficiently specific matching reference was found. Ask a pharmacist or clinician; no drug is selected. / No se encontró una referencia suficientemente específica. Consulta a un profesional."
    if re.search(r"\b(?:no pain|no headache|no longer|no me duele|sin dolor|no tengo|not|never|denies)\b", normalized):
        return base
    _, _, passage, source = matches[0]
    return base + "\n\n### Relevant published information / Información publicada relacionada\n" + passage + "\n\n[MedlinePlus — source / fuente](" + source + ")\n\n**Educational reference, not a personal treatment recommendation. / Referencia educativa, no recomendación de tratamiento personal.**"
