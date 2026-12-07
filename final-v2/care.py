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
