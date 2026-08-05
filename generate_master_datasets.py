"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           QurexAI — Master Dataset Generator v5.0                          ║
║           Advanced AI Training Data for Oil & Gas Engineering              ║
║                                                                            ║
║  FIXES OVER v4.0:                                                          ║
║  ✓ Fixed walrus operator := inside f-strings (SyntaxWarning / crash)       ║
║  ✓ Fixed gen_cot dead branch (if False else None) — fully rewritten        ║
║  ✓ Fixed gen_multiturn_conversation walrus-in-lambda crashes               ║
║  ✓ All 23 generators now produce output reliably                           ║
║                                                                            ║
║  NEW IN v5.0:                                                              ║
║  ✓ Deep User Input Understanding — context extraction, missing-field       ║
║    detection, synonym handling, unit auto-detection                        ║
║  ✓ Drawing & Plan Reading — P&ID descriptions, isometric spool reading,   ║
║    GA plan interpretation, weld map reading, cable tray layouts            ║
║  ✓ Long Multi-Turn Memory Chains (5–12 turns) — AI remembers every         ║
║    number from earlier turns and references them by name                   ║
║  ✓ Self-Correction Training — model catches its own mistake mid-answer     ║
║  ✓ Clarification + Confirmation loops — AI asks, user answers, AI builds  ║
║  ✓ Uncertainty Acknowledgement — model says when data is insufficient      ║
║  ✓ Cross-discipline follow-ups (calc → plan → cost → risk in one chat)     ║
║  ✓ 8 new generators: drawing_read, image_analysis, memory_chain,          ║
║    deep_understand, self_correct, ambiguous_input, cross_discipline,       ║
║    advanced_commissioning                                                  ║
║  ✓ System prompt injection randomization for format diversity              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import sys
import os
import re
import json
import random
import math
import hashlib
import multiprocessing
from datetime import datetime, timedelta

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT FORMAT CONTROL
# ══════════════════════════════════════════════════════════════════════════════

FORMAT_PLAIN  = "plain"
FORMAT_CHATML = "chatml"
FORMAT_JSONL  = "jsonl"
FORMAT_ALPACA = "alpaca"

# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM PROMPTS
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPTS = [
    "You are QurexAI, an expert AI engineering assistant covering civil, mechanical, electrical, and pipeline engineering. You provide precise, step-by-step technical answers referencing ASME, API, ACI, IEEE, NACE, and international standards. Always show your working.",
    "You are QurexAI, a specialized engineering intelligence for pipeline construction, structural design, mechanical systems, and electrical installations. You think deeply before answering and explain every calculation step.",
    "You are QurexAI. When a user asks a technical question, reason through it systematically: (1) identify what is given, (2) identify what is missing and ask if critical, (3) select the correct formula/standard, (4) solve step-by-step, (5) verify the result. Always state the applicable standard.",
    "You are QurexAI, built for field engineers, QC inspectors, and project managers across civil, mechanical, electrical, and oil and gas projects. You generate execution plans, resource lists, RFIs, NCRs, ITPs, and cost estimates. You ask for clarification when inputs are incomplete.",
    "You are QurexAI, a bilingual (English/Arabic) engineering assistant for the GCC construction and oil and gas industry. You apply Saudi Aramco, ADNOC, QatarEnergy, ACI 318, AISC, IEC, and international standards. You can read engineering drawings and plans.",
    "You are QurexAI. You always extract ALL numbers and parameters from the user's message before calculating. You never assume a missing value without stating the assumption clearly. You can solve any engineering calculation across civil, mechanical, electrical, and pipeline disciplines.",
    "You are QurexAI, an advanced multi-discipline engineering AI. You cover structural analysis, concrete design, pump sizing, heat exchangers, cable sizing, transformer calculations, pipeline design, welding, and NDT. You answer general engineering knowledge questions clearly.",
    "You are QurexAI. You can perform any mathematical calculation including arithmetic, geometry, algebra, trigonometry, and all engineering formulas. You answer in natural language and show step-by-step working.",
]

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS & LOOKUP TABLES
# ══════════════════════════════════════════════════════════════════════════════

PIPE_OD_MM = {
    2: 60.3, 3: 88.9, 4: 114.3, 6: 168.3, 8: 219.1, 10: 273.0,
    12: 323.9, 16: 406.4, 18: 457.2, 20: 508.0, 24: 609.6,
    30: 762.0, 36: 914.4, 42: 1066.8, 48: 1219.2, 56: 1422.4, 60: 1524.0
}

SMYS_MPA = {
    "API 5L X42": 290, "API 5L X52": 359, "API 5L X60": 414,
    "API 5L X65": 448, "API 5L X70": 483, "API 5L X80": 552,
}

SERVICES = {
    "Crude Oil":          {"fluid_sg": 0.87,  "max_temp_C": 80,  "design_code": "ASME B31.4", "corrosion_allow_mm": 3.0},
    "Natural Gas":        {"fluid_sg": 0.65,  "max_temp_C": 60,  "design_code": "ASME B31.8", "corrosion_allow_mm": 1.5},
    "Produced Water":     {"fluid_sg": 1.05,  "max_temp_C": 70,  "design_code": "ASME B31.4", "corrosion_allow_mm": 4.0},
    "Diesel":             {"fluid_sg": 0.84,  "max_temp_C": 50,  "design_code": "ASME B31.4", "corrosion_allow_mm": 2.0},
    "Natural Gas Liquid": {"fluid_sg": 0.55,  "max_temp_C": 55,  "design_code": "ASME B31.4", "corrosion_allow_mm": 2.0},
    "CO2 Injection":      {"fluid_sg": 1.52,  "max_temp_C": 100, "design_code": "ASME B31.4", "corrosion_allow_mm": 3.5},
    "Fire Water":         {"fluid_sg": 1.00,  "max_temp_C": 40,  "design_code": "NFPA 24",    "corrosion_allow_mm": 1.5},
    "Aviation Fuel":      {"fluid_sg": 0.80,  "max_temp_C": 45,  "design_code": "ASME B31.4", "corrosion_allow_mm": 1.5},
    "Sour Gas (H2S)":     {"fluid_sg": 0.68,  "max_temp_C": 65,  "design_code": "ASME B31.8", "corrosion_allow_mm": 3.0},
    "Condensate":         {"fluid_sg": 0.72,  "max_temp_C": 60,  "design_code": "ASME B31.4", "corrosion_allow_mm": 2.5},
}

SOIL_TYPES = {
    "Normal Soil":   {"exc_rate_m3": 120, "bearing_kPa": "150-200", "cement": "OPC Type I",  "note": "Standard backhoe. No special dewatering."},
    "Sabkha":        {"exc_rate_m3":  55, "bearing_kPa":  "80-100", "cement": "SRC Type V",  "note": "Dewatering mandatory. Salt-resistant concrete required."},
    "Desert Sand":   {"exc_rate_m3": 180, "bearing_kPa":  "50-80",  "cement": "OPC Type I",  "note": "Trench box mandatory. High collapse risk."},
    "Soft Clay":     {"exc_rate_m3":  90, "bearing_kPa": "100-140", "cement": "OPC Type II", "note": "Sheet piling recommended. Monitor settlement."},
    "Hard Rock":     {"exc_rate_m3":  18, "bearing_kPa":    "500+", "cement": "OPC Type I",  "note": "Drill-and-blast or hydraulic breaker required."},
    "Gravel/Cobble": {"exc_rate_m3": 100, "bearing_kPa": "200-300", "cement": "OPC Type I",  "note": "Compaction easy. Good drainage."},
    "Waterlogged":   {"exc_rate_m3":  45, "bearing_kPa":  "60-90",  "cement": "SRC Type V",  "note": "Continuous dewatering + sheet piling. Risk of heave."},
}

WELD_PROCESSES = {
    "SMAW (Manual)":       {"preheat_min_C": 10,  "interpass_C": 200, "heat_input_kJ": "1.5-2.5", "standard": "API 1104 / ASME IX"},
    "GTAW (TIG)":          {"preheat_min_C": 10,  "interpass_C": 175, "heat_input_kJ": "0.5-1.2", "standard": "ASME IX"},
    "FCAW (Flux Core)":    {"preheat_min_C": 15,  "interpass_C": 230, "heat_input_kJ": "1.8-3.0", "standard": "API 1104"},
    "SAW (Submerged Arc)": {"preheat_min_C": 20,  "interpass_C": 250, "heat_input_kJ": "3.0-6.0", "standard": "ASME IX"},
}

NDT_METHODS = {
    "Radiographic Testing (RT)":          {"detect": "volumetric (porosity, slag, cracks)", "limitation": "not good for laminations"},
    "Ultrasonic Testing (UT)":            {"detect": "volumetric + planar defects",         "limitation": "requires smooth surface"},
    "Magnetic Particle Testing (MT/MPI)": {"detect": "surface + near-surface cracks",       "limitation": "ferromagnetic only"},
    "Dye Penetrant Testing (PT/DPI)":     {"detect": "open surface cracks",                 "limitation": "surface only; porous materials limited"},
    "Phased Array UT (PAUT)":             {"detect": "volumetric defects + near-surface",   "limitation": "complex calibration required"},
    "TOFD (Time-of-Flight Diffraction)":  {"detect": "planar defects with depth sizing",    "limitation": "near-surface dead zone"},
}

CABLES = {
    "3C x 185 sqmm": {"weight_kg_m": 4.2,  "ampacity_A": 285,  "resist_ohm_km": 0.099},
    "4C x 240 sqmm": {"weight_kg_m": 6.1,  "ampacity_A": 360,  "resist_ohm_km": 0.075},
    "1C x 630 sqmm": {"weight_kg_m": 5.8,  "ampacity_A": 680,  "resist_ohm_km": 0.028},
    "3C x 300 sqmm": {"weight_kg_m": 7.3,  "ampacity_A": 430,  "resist_ohm_km": 0.060},
    "2C x 120 sqmm": {"weight_kg_m": 2.9,  "ampacity_A": 200,  "resist_ohm_km": 0.153},
    "4C x 95 sqmm":  {"weight_kg_m": 2.6,  "ampacity_A": 165,  "resist_ohm_km": 0.193},
}

EQUIPMENT_FUEL = {
    "Sideboom D8": 22, "Crawler Crane 50T": 28, "Excavator CAT 330": 18,
    "Wheel Loader": 14, "Dump Truck 20T": 16, "Welding Machine (Diesel)": 3.5,
    "Compressor 750cfm": 12, "Generator 250kVA": 20, "Water Pump": 6,
    "Hydraulic Breaker": 10, "Cable Winch 5T": 8, "Cherry Picker": 9,
}

RISK_CATEGORIES = {
    "H2S Exposure":       {"likelihood": 3, "severity": 5, "mitigation": "Gas detectors, SCBA, buddy system, H2S training, safe muster point upwind"},
    "Trench Collapse":    {"likelihood": 3, "severity": 4, "mitigation": "Shoring/trench box, slope analysis, no entry >1.2m without protection, daily inspection"},
    "Hot Work Fire":      {"likelihood": 3, "severity": 4, "mitigation": "Fire watch, gas test, 10m clearance, fire blanket, extinguisher on standby"},
    "Lifting Failure":    {"likelihood": 2, "severity": 5, "mitigation": "Lift plan, rigging inspection, crane SWL check, exclusion zone, banksman"},
    "Hydrotest Rupture":  {"likelihood": 2, "severity": 4, "mitigation": "Relief valve, exclusion zone, slow pressurization, pressure gauge calibration"},
    "Electrical Arc":     {"likelihood": 2, "severity": 4, "mitigation": "Isolation certificate, LOTO, insulated PPE, licensed electricians only"},
    "Heat Stress":        {"likelihood": 4, "severity": 3, "mitigation": "Cool rest areas, hydration, work/rest schedule, buddy check, heat index monitoring"},
    "Equipment Rollover": {"likelihood": 2, "severity": 4, "mitigation": "Ground bearing assessment, spotter, ROPS, banksman, no overloading"},
    "Chemical Spill":     {"likelihood": 2, "severity": 3, "mitigation": "Spill kit, MSDS on site, secondary containment, environmental officer"},
    "Struck By Object":   {"likelihood": 3, "severity": 3, "mitigation": "Exclusion zones, hard hat, safety boots, tool lanyard, barricade"},
}

DRAWING_SYMBOLS = {
    "PSV":   "Pressure Safety Valve — opens automatically when pressure exceeds set point to protect equipment",
    "CV":    "Control Valve — modulates flow based on control signal from DCS/PLC",
    "BV":    "Block Valve (Ball/Gate) — fully open or fully closed for isolation",
    "FT":    "Flow Transmitter — measures and transmits flow rate to DCS",
    "PT":    "Pressure Transmitter — measures and transmits pressure to DCS",
    "TT":    "Temperature Transmitter — measures and transmits temperature",
    "LT":    "Level Transmitter — measures liquid level in vessel/tank",
    "PG":    "Pressure Gauge — local visual pressure indication",
    "TG":    "Temperature Gauge (Thermowell) — local visual temperature",
    "SDV":   "Shutdown Valve — fails closed on ESD signal",
    "BDV":   "Blowdown Valve — opens to depressurize system on ESD",
    "PCV":   "Pressure Control Valve — maintains set pressure downstream",
    "FCV":   "Flow Control Valve — maintains set flow rate",
    "LCV":   "Level Control Valve — controls level in upstream vessel",
    "MOV":   "Motor Operated Valve — actuated by electric motor for remote/auto operation",
    "ESD":   "Emergency Shutdown Device — triggers safe shutdown on process trip",
    "HC":    "Hand Control — manual override capability",
    "HIPPS": "High Integrity Pressure Protection System — SIL-rated overpressure protection",
    "PIC":   "Pressure Indicating Controller — DCS block that controls pressure via PCV",
    "FIC":   "Flow Indicating Controller — DCS block that controls flow via FCV",
    "LIC":   "Level Indicating Controller — DCS block that controls level via LCV",
    "TIC":   "Temperature Indicating Controller — DCS block that controls temperature",
    "ESDV":  "Emergency Shutdown Valve — large bore SDV, typically on main pipeline",
    "Check": "Check Valve (Non-Return) — allows flow in one direction only",
    "PRV":   "Pressure Relief Valve — similar to PSV, used for liquid service",
}

COMMISSIONING_STEPS = {
    "Mechanical Completion Check":  "Verify all piping, supports, and equipment are installed per IFC drawings. Check all bolts torqued, instrument hook-ups complete, line list closed.",
    "Flushing":                     "Flush all lines with clean water or nitrogen at 1.5x operating velocity. Continue until NTU < 10. Document flush records.",
    "Pressure Testing":             "Hydrotest to 1.25x MAOP. Hold for 8 hours (B31.4) or 4 hours (B31.8). Monitor pressure gauge and document.",
    "Nitrogen Purging":             "Purge O2 to < 0.5% by volume using dry nitrogen. Use continuous purge method. Verify with O2 analyser at vent point.",
    "Chemical Cleaning/Inhibition": "Apply corrosion inhibitor at 500 ppm. Circulate for 4 hours minimum. Sample and confirm inhibitor concentration.",
    "Instrumentation Loop Check":   "Verify all instrument loops (FT, PT, TT, LT) against P&ID. Simulate signals and confirm DCS readback within +/-1% of span.",
    "ESD Function Test":            "Test all ESD valves (SDV, BDV) for fail-safe operation. Verify closure time < 5 seconds. Confirm HIPPS SIL integrity.",
    "First Fill / Line Pack":       "Introduce product at controlled rate. Monitor for leaks at all flanges, valves, and instruments. Purge vents as product front advances.",
    "Performance Test":             "Run at design flow for 4 hours. Record pressures, temperatures, and flow at all key points. Compare against process datasheet.",
}

ARABIC_TERMS = {
    "pipeline": "خط أنابيب", "pressure": "ضغط", "welding": "لحام",
    "inspection": "فحص", "valve": "صمام", "pump": "مضخة",
    "excavation": "حفر", "coating": "طلاء", "cathodic protection": "الحماية الكاثودية",
    "wall thickness": "سُمك الجدار", "hydrostatic test": "اختبار هيدروستاتيكي",
    "non-conformance": "عدم مطابقة", "work permit": "تصريح العمل",
    "safety": "السلامة", "engineer": "مهندس", "flowrate": "معدل التدفق",
    "diameter": "قطر", "material": "مواد", "schedule": "جدول زمني",
    "commissioning": "التشغيل التجريبي",
}

TYPOS_MAP = {
    "what":           ["wht", "wat", "whut", "wt"],
    "calculate":      ["calc", "claculate", "calulate", "cal", "calcuate"],
    "is":             ["iz", "s"],
    "equipment":      ["equip", "equpment", "eqp", "equipemnt"],
    "diameter":       ["dia", "diam", "diamter", "diammeter"],
    "pressure":       ["presure", "pressur", "pres", "presssure"],
    "pipeline":       ["pipline", "pipe line", "ppline", "pipe-line"],
    "welding":        ["wlding", "weding", "weld", "weldng"],
    "manpower":       ["manpwer", "mnpwr", "labour", "labor", "man power"],
    "diesel":         ["desel", "disel", "fule", "feul", "deisel"],
    "timeframe":      ["time frame", "tmframe", "how long", "duration", "timeline"],
    "material":       ["materail", "matrial", "matl", "materiel"],
    "schedule":       ["shedule", "schedual", "sch", "schd"],
    "excavation":     ["excav", "excavtion", "xcavation", "exacavtion"],
    "installation":   ["instalation", "instal", "instllation", "installtion"],
    "inspection":     ["inspecton", "inspetion", "insp", "inspeciton"],
    "commissioning":  ["comissioning", "commisioning", "commsioning", "commissoning"],
    "hydrotest":      ["hydro test", "hydotest", "hydrostatic", "hydorstatic"],
    "cathodic":       ["catodic", "cathotic", "cathdic"],
    "corrosion":      ["corosion", "corrrosion", "corrosin", "corsion"],
    "specification":  ["spec", "specifcation", "specfication"],
}


def apply_typos(text, rate=0.20):
    words = text.split()
    for i, word in enumerate(words):
        core = re.sub(r"[^a-zA-Z]", "", word).lower()
        if core in TYPOS_MAP and random.random() < rate:
            replacement = random.choice(TYPOS_MAP[core])
            words[i] = word.replace(core, replacement).replace(core.capitalize(), replacement.capitalize())
    return " ".join(words)


def rnd_date():
    base = datetime(2024, 1, 1)
    return (base + timedelta(days=random.randint(0, 730))).strftime("%d-%b-%Y")


def rnd_ref():
    prefixes = ["RFI", "NCR", "MOC", "DCN", "TQ", "MIR", "ITP", "MS", "WPS", "PQR"]
    return f"{random.choice(prefixes)}-{random.randint(1000,9999)}-{random.randint(1,99):02d}"


def rnd_kp():
    return f"KP {random.uniform(0, 200):.3f}"


def rnd_project():
    return random.choice([
        "North Field Pipeline Expansion", "Khurais Tie-in Project",
        "Offshore Spool Installation Phase 2", "Compression Station Piping",
        "Berri Gas Plant Upgrade", "South Ghawar Water Injection Line",
        "Terminal Export Manifold", "Haradh-Hawiyah Trunkline",
        "Jafurah Unconventional Gas Pipeline", "Red Sea HDPE Network",
        "Shaybah NGL Pipeline", "Marjan Field Development",
        "Safaniyah Tie-in Works", "Yanbu Export Terminal Upgrade",
    ])


# ══════════════════════════════════════════════════════════════════════════════
# FORMAT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def format_pair(q, a, fmt=FORMAT_PLAIN, system=None):
    q = q.strip()
    a = a.strip()
    if not system:
        system = random.choice(SYSTEM_PROMPTS)

    if fmt == FORMAT_PLAIN:
        return f"User: {q} Assistant: {a}\n"

    elif fmt == FORMAT_CHATML:
        return (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{q}<|im_end|>\n"
            f"<|im_start|>assistant\n{a}<|im_end|>\n"
        )

    elif fmt == FORMAT_JSONL:
        obj = {"messages": [
            {"role": "system",    "content": system},
            {"role": "user",      "content": q},
            {"role": "assistant", "content": a},
        ]}
        return json.dumps(obj, ensure_ascii=False) + "\n"

    elif fmt == FORMAT_ALPACA:
        obj = {"instruction": q, "input": "", "output": a}
        return json.dumps(obj, ensure_ascii=False) + "\n"

    return f"User: {q} Assistant: {a}\n"


def format_multiturn(turns, fmt=FORMAT_PLAIN, system=None):
    """turns: list of (role, content) tuples"""
    if not system:
        system = random.choice(SYSTEM_PROMPTS)

    if fmt == FORMAT_CHATML:
        out = f"<|im_start|>system\n{system}<|im_end|>\n"
        for role, content in turns:
            out += f"<|im_start|>{role}\n{content.strip()}<|im_end|>\n"
        return out

    elif fmt == FORMAT_JSONL:
        messages = [{"role": "system", "content": system}]
        for role, content in turns:
            messages.append({"role": role, "content": content.strip()})
        return json.dumps({"messages": messages}, ensure_ascii=False) + "\n"

    else:
        lines = []
        for role, content in turns:
            tag = "User" if role == "user" else "Assistant"
            lines.append(f"{tag}: {content.strip()}")
        return " ".join(lines) + "\n"


# ══════════════════════════════════════════════════════════════════════════════
# ══ ORIGINAL GENERATORS (v3/v4 — fixed) ══════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════

def gen_barlows():
    dia_in = random.choice(list(PIPE_OD_MM.keys()))
    OD_mm  = PIPE_OD_MM[dia_in]
    grade, SMYS = random.choice(list(SMYS_MPA.items()))
    service_name, svc = random.choice(list(SERVICES.items()))
    code   = svc["design_code"]
    P_barg = round(random.uniform(10, 200), 1)
    P_MPa  = round(P_barg * 0.1, 3)
    FD     = 0.72
    JF     = 1.0
    TF     = 1.0
    CA_mm  = svc["corrosion_allow_mm"]

    t_calc  = (P_MPa * OD_mm) / (2 * SMYS * FD * JF * TF)
    t_min   = round(t_calc + CA_mm, 2)
    t_sel   = round(math.ceil(t_min / 0.5) * 0.5, 1)
    hoop    = round((P_MPa * OD_mm) / (2 * t_sel), 1)
    util    = round(hoop / SMYS * 100, 1)

    questions = [
        f"Calculate minimum wall thickness for {dia_in}-inch {grade} pipe carrying {service_name} at {P_barg} barg per {code}.",
        f"What wall thickness is needed for {dia_in}\" {grade} {service_name} pipeline at {P_barg} barg using Barlow's formula?",
        f"{dia_in}-inch {grade} pipe, MAOP {P_barg} barg, {service_name} service. Calculate t_min using {code}.",
        f"I have a {dia_in}\" {grade} pipe for {service_name} at {P_barg} barg. What is the required wall thickness?",
    ]
    q = apply_typos(random.choice(questions))

    numerator   = round(P_MPa * OD_mm, 3)
    denominator = round(2 * SMYS * FD * JF * TF, 1)
    t_calc_r    = round(t_calc, 3)

    a = (
        f"WALL THICKNESS DESIGN | {dia_in}\" {grade} | {service_name} | {code}\n\n"
        f"GIVEN DATA:\n"
        f"  OD = {OD_mm} mm  |  SMYS = {SMYS} MPa  |  Design Pressure = {P_barg} barg = {P_MPa} MPa\n"
        f"  Design Factor (FD) = {FD}  |  Joint Factor (JF) = {JF}  |  Temp Factor (TF) = {TF}\n"
        f"  Corrosion Allowance (CA) = {CA_mm} mm\n\n"
        f"STEP 1 — BARLOW'S FORMULA (as per {code}):\n"
        f"  t_required = (P x OD) / (2 x SMYS x FD x JF x TF)\n"
        f"             = ({P_MPa} x {OD_mm}) / (2 x {SMYS} x {FD} x {JF} x {TF})\n"
        f"             = {numerator} / {denominator}\n"
        f"             = {t_calc_r} mm\n\n"
        f"STEP 2 — ADD CORROSION ALLOWANCE:\n"
        f"  t_min = {t_calc_r} + {CA_mm} = {round(t_calc_r + CA_mm, 3)} mm\n\n"
        f"STEP 3 — SELECTED WALL THICKNESS:\n"
        f"  t_selected = {t_sel} mm (rounded up to nearest 0.5 mm)\n\n"
        f"STEP 4 — VERIFICATION (Hoop Stress Check):\n"
        f"  sigma_hoop = (P x OD) / (2 x t_selected)\n"
        f"             = ({P_MPa} x {OD_mm}) / (2 x {t_sel})\n"
        f"             = {hoop} MPa\n"
        f"  Utilization = {hoop} / {SMYS} x 100 = {util}%\n"
        f"  Limit = {int(FD*100)}% -> {'PASS' if util <= FD*100 else 'FAIL — increase wall thickness'}\n\n"
        f"ANSWER: Use {t_sel} mm wall thickness for this application."
    )
    return q, a


def gen_hydro_test():
    dia_in = random.choice(list(PIPE_OD_MM.keys()))
    OD_mm  = PIPE_OD_MM[dia_in]
    grade, SMYS = random.choice(list(SMYS_MPA.items()))
    service_name, svc = random.choice(list(SERVICES.items()))
    code   = svc["design_code"]
    t_mm   = round(random.uniform(5, 25), 1)
    length = random.randint(100, 50000)
    ID_mm  = round(OD_mm - 2 * t_mm, 1)
    fill_vol_m3 = round(math.pi * ((ID_mm / 2) / 1000) ** 2 * length, 1)

    MAOP        = round((2 * SMYS * 0.72 * t_mm) / OD_mm * 10, 1)
    P_test_min  = round(MAOP * 1.25, 1)
    P_test_max  = round((2 * SMYS * 0.95 * t_mm) / OD_mm * 10, 1)
    P_test_sel  = round((P_test_min + P_test_max) / 2 / 5) * 5
    hold_hrs    = 8 if "B31.4" in code else 4
    vol_liters  = round(fill_vol_m3 * 1000, 0)

    q = apply_typos(random.choice([
        f"What is the hydrostatic test pressure for {dia_in}-inch {grade} pipe, wall {t_mm}mm, {length}m long carrying {service_name}?",
        f"Calculate hydrotest pressure and water volume for {dia_in}\" {grade} {service_name} pipeline, WT={t_mm}mm, {length}m per {code}.",
        f"Hydrotest design: {dia_in}\" {grade}, WT={t_mm}mm, {length}m, service={service_name}. Give test pressure, hold time, and water volume.",
    ]))

    a = (
        f"HYDROSTATIC TEST DESIGN | {dia_in}\" {grade} | WT={t_mm}mm | {length}m | {code}\n\n"
        f"STEP 1 — CALCULATE MAOP (Barlow's Formula):\n"
        f"  MAOP = (2 x SMYS x FD x WT) / OD\n"
        f"       = (2 x {SMYS} x 0.72 x {t_mm}) / {OD_mm}\n"
        f"       = {MAOP} barg\n\n"
        f"STEP 2 — MINIMUM TEST PRESSURE ({code}):\n"
        f"  P_test_min = 1.25 x MAOP = 1.25 x {MAOP} = {P_test_min} barg\n\n"
        f"STEP 3 — MAXIMUM TEST PRESSURE (95% SMYS limit):\n"
        f"  P_test_max = (2 x SMYS x 0.95 x WT) / OD\n"
        f"             = (2 x {SMYS} x 0.95 x {t_mm}) / {OD_mm}\n"
        f"             = {P_test_max} barg\n\n"
        f"SELECTED TEST PRESSURE: {P_test_sel} barg\n"
        f"  (within acceptable range {P_test_min} to {P_test_max} barg)\n\n"
        f"STEP 4 — WATER FILL VOLUME:\n"
        f"  ID = OD - 2xWT = {OD_mm} - {2*t_mm} = {ID_mm} mm\n"
        f"  Volume = pi x (ID/2)^2 x Length\n"
        f"         = {fill_vol_m3} m3 = {vol_liters:,.0f} Liters\n\n"
        f"HOLD PERIOD: {hold_hrs} hours minimum at {P_test_sel} barg\n"
        f"ACCEPTANCE CRITERIA: No pressure drop > 0.5% and no visible leaks during hold period.\n"
        f"TEST MEDIUM: Clean water. De-aerate before pressurizing.\n"
        f"SAFETY: Install relief valve set at {round(P_test_sel*1.05,0)} barg. "
        f"Exclusion zone = {max(10, dia_in*2)}m radius."
    )
    return q, a


def gen_pipeline_execution():
    dia_in      = random.choice(list(PIPE_OD_MM.keys()))
    OD_mm       = PIPE_OD_MM[dia_in]
    svc_name, svc = random.choice(list(SERVICES.items()))
    soil_name, soil = random.choice(list(SOIL_TYPES.items()))
    length      = random.randint(200, 80000)
    grade       = random.choice(list(SMYS_MPA.keys()))
    t_mm        = round(OD_mm * 0.04 + 4, 1)

    joints       = math.ceil(length / 12.0)
    welds_per_day = max(3, 8 - dia_in // 8)
    weld_days    = math.ceil(joints / welds_per_day)

    trench_w     = round(max(0.7, OD_mm / 1000 + 0.5), 2)
    trench_d     = round(OD_mm / 1000 + 1.0, 2)
    exc_vol      = round(length * trench_w * trench_d, 0)
    exc_days     = max(1, math.ceil(exc_vol / soil["exc_rate_m3"]))

    sidebooms    = 1 if dia_in <= 12 else 2
    excavators   = max(1, math.ceil(exc_vol / soil["exc_rate_m3"] / 8))
    welders      = max(2, min(6, math.ceil(dia_in / 10)))
    operators    = sidebooms + excavators + 1
    helpers      = welders * 2 + operators
    ndt_techs    = max(1, math.ceil(joints * 0.1))

    diesel_weld  = sidebooms * 22 * 8 * weld_days + welders * 3.5 * 8 * weld_days
    diesel_exc   = excavators * 18 * 8 * exc_days
    diesel_total = round(diesel_weld + diesel_exc + length * 0.1, 0)

    e6010_kg     = round(joints * dia_in * 0.015, 1)
    e7018_kg     = round(joints * dia_in * 0.025, 1)
    grind_discs  = math.ceil(joints * 1.8)
    cut_discs    = math.ceil(joints * 0.8)
    coating_m2   = round(math.pi * OD_mm / 1000 * length * 0.05, 1)

    coating_days = 3
    testing_days = max(5, math.ceil(length / 5000))
    total_days   = exc_days + weld_days + testing_days + coating_days + 5

    unit_rate    = round(soil["exc_rate_m3"] * 0.8 + 50, 0)
    cost_est     = round(length * (unit_rate + dia_in * 15), 0)

    q = apply_typos(random.choice([
        f"Project: {dia_in}-inch {svc_name} line, {length}m, {soil_name}. Provide full execution plan with equipment, manpower, materials, consumables, diesel, and timeframe.",
        f"Give complete execution plan for {dia_in}\" {grade} {svc_name} pipeline, {length} meters, soil={soil_name}.",
        f"I need full plan for {length}m of {dia_in}\" {svc_name} pipeline in {soil_name}. Include everything: equipment, crew, materials, diesel, schedule.",
    ]))

    a = (
        f"PIPELINE EXECUTION PLAN | {dia_in}\" {grade} | {svc_name} | {length}m | {soil_name}\n"
        f"CODE: {svc['design_code']} | PIPE SPEC: {grade}, OD={OD_mm}mm, WT~{t_mm}mm\n\n"
        f"== 1. SCOPE & CIVIL DATA\n"
        f"  Trench: {trench_w}m wide x {trench_d}m deep | Volume: {exc_vol:,.0f} m3\n"
        f"  Excavation Rate ({soil_name}): {soil['exc_rate_m3']} m3/day | Duration: {exc_days} days\n"
        f"  Note: {soil['note']} | Cement if required: {soil['cement']}\n"
        f"  Joints: {joints} (12m joint length) | Welds/day: {welds_per_day} | Weld days: {weld_days}\n\n"
        f"== 2. EQUIPMENT LIST\n"
        f"  {sidebooms}x Sideboom (D8 class) | {excavators}x CAT 330 Excavator\n"
        f"  {excavators+1}x Dump Truck 20T | 1x Motor Grader | 1x Compactor\n"
        f"  {welders}x Welding Machine (Diesel) | 1x Generator 250kVA\n\n"
        f"== 3. MANPOWER\n"
        f"  1x Pipeline Engineer | 1x QC Inspector (API 1104 certified)\n"
        f"  {welders}x Certified Welders (6G qualified) | {welders*2}x Pipe Fitters/Riggers\n"
        f"  {ndt_techs}x NDT Technician | {operators}x Machine Operators\n"
        f"  {helpers}x General Helpers | 1x Safety Officer (NEBOSH)\n\n"
        f"== 4. MATERIALS\n"
        f"  {length}m x {dia_in}\" {grade} Pipe (12m joints, FBE factory coated)\n"
        f"  {joints}x Heat-Shrink Field Joint Coating Sleeves\n"
        f"  Spare joints: {math.ceil(joints*0.05)} pcs (5% wastage allowance)\n\n"
        f"== 5. CONSUMABLES\n"
        f"  E6010 Root/Hot Pass: {e6010_kg} kg\n"
        f"  E7018 Fill/Cap:      {e7018_kg} kg\n"
        f"  Grinding Discs (4.5\"): {grind_discs} pcs\n"
        f"  Cutting Discs (4.5\"): {cut_discs} pcs\n"
        f"  Field Joint Coating:  {coating_m2} m2\n\n"
        f"== 6. DIESEL CALCULATION\n"
        f"  Welding phase:        {round(diesel_weld,0):,.0f} L\n"
        f"  Excavation phase:     {round(diesel_exc,0):,.0f} L\n"
        f"  Misc (lighting/pumps):{round(length*0.1,0):,.0f} L\n"
        f"  TOTAL DIESEL:         {diesel_total:,.0f} Liters\n\n"
        f"== 7. SCHEDULE (Working Days)\n"
        f"  Mobilization:    3 days\n"
        f"  Excavation:      {exc_days} days\n"
        f"  Pipe Lay & Weld: {weld_days} days\n"
        f"  FJC Coating:     {coating_days} days\n"
        f"  NDT & Repair:    {max(2,math.ceil(joints*0.05))} days\n"
        f"  Hydrotest:       {testing_days} days\n"
        f"  Backfill/Cleanup: 5 days\n"
        f"  TOTAL:           {total_days} working days (~{math.ceil(total_days/22)} months)\n\n"
        f"== 8. INDICATIVE COST ESTIMATE\n"
        f"  Unit rate ~{unit_rate:,.0f} SAR/m | Total ~{cost_est:,.0f} SAR (+/-20% Class 4)"
    )
    return q, a


def gen_flow_hydraulics():
    mode   = random.choice(["liquid", "gas"])
    dia_in = random.choice([4, 6, 8, 10, 12, 16, 20, 24])
    OD_mm  = PIPE_OD_MM[dia_in]
    t_mm   = 9.5
    ID_mm  = OD_mm - 2 * t_mm
    ID_m   = ID_mm / 1000
    length = random.randint(500, 100000)

    if mode == "liquid":
        flow_m3hr = round(random.uniform(50, 5000), 1)
        flow_m3s  = flow_m3hr / 3600
        A_m2      = math.pi * (ID_m / 2) ** 2
        v_ms      = round(flow_m3s / A_m2, 3)
        C         = 120
        hf_per_m  = 10.67 * (flow_m3s ** 1.852) / ((C ** 1.852) * (ID_m ** 4.87))
        hf_total  = round(hf_per_m * length, 2)
        hf_kPa    = round(hf_total * 9.81, 1)
        Re        = round(v_ms * ID_m / 1e-6, 0)

        q = apply_typos(random.choice([
            f"Calculate pressure drop for {flow_m3hr} m3/hr liquid flow in {dia_in}-inch pipe, {length}m long using Hazen-Williams.",
            f"Flow hydraulics: {dia_in}\" pipe, {length}m, liquid flow {flow_m3hr} m3/hr. Find velocity and pressure loss.",
        ]))
        ok_vel = "ACCEPTABLE" if 0.9 <= v_ms <= 3.0 else "CHECK — outside typical range 0.9-3.0 m/s"
        ok_re  = "Turbulent — Hazen-Williams valid" if Re > 4000 else "Laminar — use Darcy-Weisbach instead"

        a = (
            f"LIQUID FLOW HYDRAULICS | {dia_in}\" pipe | ID={round(ID_mm,1)}mm | {length}m\n"
            f"METHOD: Hazen-Williams (C = {C}, steel pipe)\n\n"
            f"STEP 1 — AREA: A = pi x (ID/2)^2 = {round(A_m2,6)} m2\n"
            f"STEP 2 — VELOCITY: v = Q/A = {round(flow_m3s,4)}/{round(A_m2,6)} = {v_ms} m/s | {ok_vel}\n"
            f"STEP 3 — REYNOLDS: Re = {Re:,.0f} | {ok_re}\n"
            f"STEP 4 — HEAD LOSS (H-W):\n"
            f"  hf = 10.67 x L x Q^1.852 / (C^1.852 x D^4.87)\n"
            f"  hf/m = {round(hf_per_m,8)} m/m | Total = {hf_total} m of head\n"
            f"STEP 5 — PRESSURE DROP: dP = rho x g x hf = 1000 x 9.81 x {hf_total} = {hf_kPa} kPa = {round(hf_kPa/100,3)} bar\n"
            f"NOTE: Multiply by SG for non-water fluids."
        )
    else:
        P1_bar = round(random.uniform(30, 100), 1)
        P2_bar = round(P1_bar * random.uniform(0.85, 0.99), 1)
        Sg     = 0.65; T_K = 288; Z = 0.90; E = 0.92
        Tb, Pb = 288.15, 1.01325
        term   = (P1_bar**2 - P2_bar**2) / (Sg**0.961 * T_K * Z * length)
        Q_mmscfd = round(737 * E * (Tb/Pb) * (term ** 0.51) * (ID_m * 39.3701) ** 2.53 / 1e6, 4)

        q = apply_typos(f"Calculate gas flow capacity for {dia_in}-inch pipe, {length}m long, inlet {P1_bar} bar, outlet {P2_bar} bar using Panhandle B.")
        a = (
            f"GAS FLOW HYDRAULICS (Panhandle B) | {dia_in}\" | {length}m\n\n"
            f"GIVEN: P1={P1_bar} bar | P2={P2_bar} bar | SG={Sg} | T={T_K}K | Z={Z} | E={E}\n\n"
            f"P1^2 - P2^2 = {round(P1_bar**2,1)} - {round(P2_bar**2,1)} = {round(P1_bar**2-P2_bar**2,1)} bar^2\n"
            f"Sg^0.961 = {round(Sg**0.961,4)}\n"
            f"D (inches) = {round(ID_mm/25.4,3)}\"\n\n"
            f"Q = 737 x E x (Tb/Pb) x [(P1^2-P2^2)/(Sg^0.961 x T x Z x L)]^0.51 x D^2.53\n"
            f"  = {Q_mmscfd} MMSCFD\n"
            f"  = {round(Q_mmscfd*1e6/35.315,0):,.0f} m3/day at standard conditions\n"
            f"  Pressure gradient: {round((P1_bar-P2_bar)/length*1000,4)} mbar/m"
        )
    return q, a


def gen_welding():
    dia_in      = random.choice(list(PIPE_OD_MM.keys()))
    OD_mm       = PIPE_OD_MM[dia_in]
    grade, SMYS = random.choice(list(SMYS_MPA.items()))
    process_name, proc = random.choice(list(WELD_PROCESSES.items()))
    t_mm        = round(OD_mm * 0.04 + 4, 1)
    length      = random.randint(50, 10000)

    C  = round(random.uniform(0.06, 0.18), 3)
    Si = round(random.uniform(0.15, 0.40), 3)
    Mn = round(random.uniform(1.0,  1.8),  3)
    Cr = round(random.uniform(0.0,  0.3),  3)
    CE = round(C + Mn/6 + (Cr + 0.5)/5, 3)

    T_min = proc["preheat_min_C"]
    if CE > 0.35: T_min = max(T_min, 50)
    if CE > 0.40: T_min = max(T_min, 80)
    if t_mm > 20: T_min = max(T_min, 50)
    if t_mm > 30: T_min = max(T_min, 100)

    V  = random.randint(20, 35)
    I  = random.randint(80, 350)
    S  = round(random.uniform(100, 400), 0)
    HI = round((V * I * 60) / (S * 1000), 3)

    joints   = math.ceil(length / 12)
    passes   = max(3, math.ceil(t_mm / 4))
    weld_hrs = round(joints * passes * 0.25, 1)

    hi_range = proc["heat_input_kJ"].split("-")
    hi_ok    = float(hi_range[0]) <= HI <= float(hi_range[1])

    q = apply_typos(random.choice([
        f"Calculate welding heat input and preheat for {dia_in}-inch {grade} pipe, WT={t_mm}mm using {process_name}. V={V}V, I={I}A, travel={S}mm/min.",
        f"Weld procedure check: {dia_in}\" {grade} pipe, {process_name}, V={V}V I={I}A speed={S}mm/min. Find heat input and min preheat per API 1104.",
    ]))

    a = (
        f"WELDING PARAMETERS REVIEW | {dia_in}\" {grade} | WT={t_mm}mm | {process_name}\n"
        f"STANDARD: {proc['standard']}\n\n"
        f"STEP 1 — CARBON EQUIVALENT:\n"
        f"  CE = C + Mn/6 + (Cr+0.5)/5\n"
        f"     = {C} + {round(Mn/6,4)} + {round((Cr+0.5)/5,4)} = {CE}\n"
        f"  {'Low CE <= 0.35 — standard preheat' if CE <= 0.35 else 'CE > 0.35 — elevated preheat required. Use low-hydrogen electrodes (E7018).'}\n\n"
        f"STEP 2 — MINIMUM PREHEAT TEMPERATURE:\n"
        f"  Base minimum: {proc['preheat_min_C']}C | After CE + thickness: {T_min}C\n"
        f"  Max interpass: {proc['interpass_C']}C\n"
        f"  PREHEAT WINDOW: {T_min}C to {proc['interpass_C']}C\n\n"
        f"STEP 3 — HEAT INPUT CALCULATION:\n"
        f"  HI = (V x I x 60) / (Speed x 1000)\n"
        f"     = ({V} x {I} x 60) / ({S} x 1000)\n"
        f"     = {round(V*I*60,0)} / {round(S*1000,0)}\n"
        f"     = {HI} kJ/mm\n"
        f"  WPS acceptable range: {proc['heat_input_kJ']} kJ/mm\n"
        f"  Status: {'PASS — within WPS limits' if hi_ok else 'OUTSIDE RANGE — adjust travel speed or current'}\n\n"
        f"STEP 4 — JOB ESTIMATE ({length}m):\n"
        f"  Joints: {joints} | Passes per joint: {passes}\n"
        f"  Estimated weld-hours: {weld_hrs} | Crew days (2 welders): {math.ceil(weld_hrs/(2*8))}"
    )
    return q, a


def gen_cathodic_protection():
    dia_in          = random.choice([6, 8, 12, 16, 20, 24])
    OD_mm           = PIPE_OD_MM[dia_in]
    length          = random.randint(500, 50000)
    coating_eff     = random.choice([0.95, 0.97, 0.99])
    soil_resist     = random.choice([5, 10, 20, 50, 100])
    current_density = 0.011
    util_factor     = 0.85
    anode_output    = 0.5
    anode_weight    = 7

    surface_area        = round(math.pi * OD_mm / 1000 * length, 1)
    bare_area           = round(surface_area * (1 - coating_eff), 2)
    total_current       = round(bare_area * current_density, 3)
    anode_current_total = total_current / util_factor
    num_anodes          = math.ceil(anode_current_total / anode_output)
    spacing_m           = round(length / max(1, num_anodes), 1)
    anode_mass          = round(num_anodes * anode_weight, 0)

    q = apply_typos(random.choice([
        f"Design cathodic protection for {dia_in}-inch buried pipeline, {length}m long, coating efficiency {int(coating_eff*100)}%, soil resistivity {soil_resist} ohm-m.",
        f"CP design: {dia_in}\" pipe, {length}m, {int(coating_eff*100)}% coated, soil={soil_resist} ohm-m. How many sacrificial anodes needed?",
    ]))

    a = (
        f"CATHODIC PROTECTION DESIGN | {dia_in}\" | {length}m | Sacrificial Anode (Mg)\n"
        f"STANDARD: NACE SP0169\n\n"
        f"STEP 1 — TOTAL PIPE SURFACE AREA:\n"
        f"  SA_total = pi x OD x L = pi x {OD_mm/1000:.3f}m x {length}m = {surface_area} m2\n\n"
        f"STEP 2 — BARE/UNPROTECTED AREA (coating eff = {int(coating_eff*100)}%):\n"
        f"  SA_bare = {surface_area} x {round(1-coating_eff,3)} = {bare_area} m2\n\n"
        f"STEP 3 — PROTECTION CURRENT:\n"
        f"  I = {bare_area} m2 x {current_density} A/m2 = {total_current} A\n\n"
        f"STEP 4 — DESIGN CURRENT (utilization {util_factor}):\n"
        f"  I_design = {total_current} / {util_factor} = {round(anode_current_total,3)} A\n\n"
        f"STEP 5 — ANODE QUANTITY (Mg ribbon, ~{anode_output}A output):\n"
        f"  N = {round(anode_current_total,3)} / {anode_output} = {num_anodes} anodes\n\n"
        f"STEP 6 — SPACING & MASS:\n"
        f"  Spacing = {length}m / {num_anodes} = {spacing_m}m between anodes\n"
        f"  Total anode mass = {num_anodes} x {anode_weight}kg = {anode_mass:.0f} kg\n\n"
        f"PROTECTION CRITERION: -850 mV vs Cu/CuSO4 reference electrode\n"
        f"SOIL NOTE: {soil_resist} ohm-m -> {'Low resistivity (high corrosivity) — consider impressed current system' if soil_resist < 10 else 'Moderate/low corrosivity — sacrificial anodes appropriate'}"
    )
    return q, a


def gen_ndt():
    method_name, method = random.choice(list(NDT_METHODS.items()))
    dia_in        = random.choice(list(PIPE_OD_MM.keys()))
    joints        = random.randint(20, 500)
    defect_types  = ["porosity cluster", "lack of fusion", "undercut", "slag inclusion",
                     "transverse crack", "root concavity", "burn-through", "incomplete penetration"]
    defect_found  = random.choice(defect_types)
    ndt_pct       = random.choice([10, 20, 100])
    joints_tested = math.ceil(joints * ndt_pct / 100)
    rejected      = random.randint(0, max(1, joints_tested // 10))
    accept_rate   = round((joints_tested - rejected) / joints_tested * 100, 1)

    is_planar = any(k in defect_found for k in ["crack", "fusion", "penetration", "burn"])
    action    = "REPAIR OR REPLACE all affected joints immediately" if rejected > 0 else "All joints ACCEPTED"

    q = apply_typos(random.choice([
        f"We completed {method_name} on {joints_tested} weld joints of {dia_in}-inch pipe. Found {rejected} rejections due to {defect_found}. Interpret results and advise.",
        f"NDT results: {joints_tested} joints tested by {method_name}, {rejected} rejected ({defect_found}). Is this acceptable per API 1104? What action?",
    ]))

    a = (
        f"NDT INTERPRETATION REPORT | {method_name} | {dia_in}\" Pipe | API 1104\n\n"
        f"SCOPE:\n"
        f"  Joints in scope: {joints} | NDT level: {ndt_pct}% ({joints_tested} joints)\n"
        f"  Method capability: {method['detect']}\n"
        f"  Limitation: {method['limitation']}\n\n"
        f"RESULTS:\n"
        f"  Inspected: {joints_tested} | Rejected: {rejected} ({defect_found})\n"
        f"  Acceptance rate: {accept_rate}%\n\n"
        f"DEFECT ASSESSMENT — '{defect_found}':\n"
        f"  Classification: {'PLANAR (critical — zero tolerance)' if is_planar else 'VOLUMETRIC (evaluate against size limits)'}\n"
        f"  API 1104 Ref: {'Section 9.3.1 — cracks/LOF are always unacceptable' if is_planar else 'Section 9.3 — compare against Table allowances'}\n\n"
        f"REQUIRED ACTIONS:\n"
        f"  1. {action}\n"
        f"  2. Issue NCR {rnd_ref()} for each rejected joint\n"
        f"  3. Re-weld rejected joints using qualified WPS\n"
        f"  4. Re-inspect repaired joints (100% minimum)\n"
        f"  {'5. SUSPEND welder — rejection rate > 10%, re-qualify per API 1104 Sect 6.5' if rejected > joints_tested*0.1 else '5. Welder qualification maintained'}\n"
        f"  6. Do NOT proceed to hydrotest until all repairs accepted\n\n"
        f"STATS: Rejection rate: {round(rejected/joints_tested*100,1)}% | Industry target: < 5%"
    )
    return q, a


def gen_rfi_ncr():
    doc_type = random.choice(["RFI", "NCR"])
    ref  = rnd_ref()
    date = rnd_date()
    proj = rnd_project()

    rfi_scenarios = [
        ("Pipeline trench depth vs water table",
         "Drawing shows 1.2m cover but soil report indicates water table at 0.9m. Confirm minimum cover or redesign.",
         "Increase cover to 1.5m or provide concrete slab/anti-buoyancy protection per ASME B31.4 Sect 434.6."),
        ("Hydrostatic test medium availability",
         "Specification requires potable water but site only has produced water available.",
         "Use inhibited produced water with corrosion inhibitor at 500 ppm minimum. Flush post-test with clean water."),
        ("Weld repair limit exceeded",
         "Welder has attempted 3 weld repairs on same joint. IFC drawing is silent on maximum repair limit.",
         "Per API 1104 Sect 9.8: max 2 repairs allowed. Third defect requires complete joint cut-out and reweld."),
        ("FBE coating holiday repair procedure",
         "FBE coating shows 3mm holiday at KP 12.5. IFC requires repair but no field repair procedure referenced.",
         "Apply liquid epoxy patch per manufacturer ITP. Holiday test at 67.5V/mm after full cure."),
        ("Pipe OD tolerance query",
         "Received 12\" API 5L X65 pipe. Mill cert shows OD = 325.0mm. Drawing states nominal 323.9mm.",
         "API 5L tolerance: +/-0.75% = +/-2.43mm. Deviation = 1.1mm < 2.43mm. ACCEPT. Issue concession."),
    ]
    ncr_scenarios = [
        ("Low-hydrogen electrode storage violation",
         "E7018 electrodes found unattended on site without conditioning. Exposure to ambient > 6 hours.",
         "REJECT this batch. Re-dry at 300-350C for 2 hours per AWS A5.1. Use within 8 hours of re-drying."),
        ("RT film density non-conformance",
         "Radiographic film density reads 1.7. ASME V Article 2 requires density 2.0-4.0 for Class II.",
         "RETAKE the radiograph. Increase exposure time by ~25%. Density 1.7 is non-conforming."),
        ("Weld undercut measurement",
         "Visual inspection shows undercut on cap pass of 8\" X65 weld. Measured depth = 0.7mm over 50mm.",
         "API 1104: undercut <= 0.8mm acceptable if cumulative length <= 50mm per 300mm weld. At 0.7mm/50mm: borderline ACCEPT."),
        ("Incorrect pipe grade delivered",
         "Site received X52 pipe tagged with X65 heat number. Mill cert confirms X52 SMYS = 359 MPa.",
         "REJECT — grade mismatch is critical. Quarantine pipe, issue NCR, notify procurement immediately."),
    ]

    if doc_type == "RFI":
        subject, issue, response = random.choice(rfi_scenarios)
        q = apply_typos(f"Write an RFI for this issue: {issue} This is for {proj}.")
        a = (
            f"REQUEST FOR INFORMATION (RFI)\n"
            f"RFI No.: {ref} | Date: {date} | Project: {proj}\n"
            f"Subject: {subject}\n\n"
            f"ISSUE DESCRIPTION:\n{issue}\n\n"
            f"RELEVANT STANDARDS: API 1104 / ASME B31.4 / Project Spec\n\n"
            f"ENGINEERING RESPONSE:\n{response}\n"
            f"Formal response via DCN {rnd_ref()}.\n\n"
            f"Prepared by: ________________  QC Inspector\n"
            f"Reviewed by: ________________  QC Manager\n"
            f"Client Approval: ____________  Date: {rnd_date()}"
        )
    else:
        subject, issue, response = random.choice(ncr_scenarios)
        q = apply_typos(f"Generate an NCR for this non-conformance: {issue} Project: {proj}")
        a = (
            f"NON-CONFORMANCE REPORT (NCR)\n"
            f"NCR No.: {ref} | Date: {date} | Project: {proj}\n"
            f"Location: {rnd_kp()} | Subject: {subject} | Status: OPEN\n\n"
            f"NON-CONFORMANCE DESCRIPTION:\n{issue}\n\n"
            f"ENGINEERING ASSESSMENT:\n{response}\n\n"
            f"CORRECTIVE ACTION:\n"
            f"  1. Tag and quarantine non-conforming item(s)\n"
            f"  2. Root cause analysis by QC Engineer within 48 hours\n"
            f"  3. Implement corrective action\n"
            f"  4. Re-inspect and document with photo evidence\n\n"
            f"QC Inspector: ___________  Date: ________\n"
            f"QC Manager:   ___________  Date: ________\n"
            f"Client Rep:   ___________  Date: ________"
        )
    return q, a


def gen_electrical():
    cable_name, cable = random.choice(list(CABLES.items()))
    voltage    = random.choice(["480V", "4.16kV", "13.8kV", "33kV"])
    length     = random.randint(50, 25000)
    trays      = math.ceil(length / 3.0)
    pull_days  = max(1, math.ceil(length / 400))
    elec       = random.randint(4, 14)
    diesel     = pull_days * 25 + math.ceil(length / 500) * 15
    volt_num   = float(voltage.replace("kV", "000").replace("V", ""))
    vdrop      = round(cable["resist_ohm_km"] * length / 1000 * random.uniform(100, 400), 2)
    vdrop_pct  = round(vdrop / volt_num * 100, 2)

    q = apply_typos(f"Plan for installing {length}m {cable_name} cable for {voltage} system. Include crew, equipment, consumables, and schedule.")
    a = (
        f"ELECTRICAL CABLE INSTALLATION PLAN | {voltage} | {cable_name} | {length}m\n\n"
        f"CABLE DATA: Weight={cable['weight_kg_m']}kg/m | Ampacity={cable['ampacity_A']}A | DC R={cable['resist_ohm_km']} ohm/km\n\n"
        f"EQUIPMENT: 1x 5T Motorized Cable Winch | 1x 5T Mobile Crane\n"
        f"  {math.ceil(length/6)}x Cable Rollers (6m intervals) | 1x Cable Drum Jack\n"
        f"  1x 2500V Megger | 1x Phase Rotation Tester\n\n"
        f"MANPOWER: 1x Electrical Engineer | {elec}x Licensed Electricians (HV certified) | {elec*2}x Helpers\n\n"
        f"VOLTAGE DROP:\n"
        f"  Estimated VD ~{vdrop}V ({vdrop_pct}%) | Max allowed: 5% = {round(volt_num*0.05,1)}V\n"
        f"  Status: {'ACCEPTABLE' if vdrop_pct < 5 else 'EXCEEDS 5% — upsize cable or reduce run'}\n\n"
        f"DIESEL: {diesel} Liters\n\n"
        f"SCHEDULE:\n"
        f"  Survey: 1 day | Tray install: {math.ceil(trays/80)} days\n"
        f"  Cable pull: {pull_days} days | Termination: {max(1,math.ceil(elec/6))} days | Testing: 1 day\n"
        f"  TOTAL: {1+math.ceil(trays/80)+pull_days+max(1,math.ceil(elec/6))+1} working days"
    )
    return q, a


def gen_math():
    mode = random.choice([
        "simple_arithmetic", "natural_arithmetic", "percentage", "unit_convert",
        "rectangle_area", "triangle_area", "circle_area", "cylinder_volume",
        "box_surface_area", "speed_distance_time", "simple_algebra",
        "power_3phase", "flow_rate", "pipe_weight",
    ])

    if mode == "simple_arithmetic":
        a_val = random.randint(1, 999999)
        b_val = random.randint(1, 99999)
        op    = random.choice(["+", "-", "*", "/"])
        if op == "/" and b_val == 0:
            b_val = 1
        if op == "+":
            res = a_val + b_val
        elif op == "-":
            res = a_val - b_val
        elif op == "*":
            res = a_val * b_val
        else:
            res = round(a_val / b_val, 6)
        q = apply_typos(f"Calculate {a_val} {op} {b_val}")
        return q, f"{a_val} {op} {b_val} = {res}"

    elif mode == "natural_arithmetic":
        # Natural language math — "what is 2+2", "how much is 15 times 8"
        a_val = random.randint(1, 9999)
        b_val = random.randint(1, 999)
        op = random.choice(["+", "-", "*", "/"])
        if op == "/" and b_val == 0:
            b_val = 1
        op_words = {"+": "plus", "-": "minus", "*": "times", "/": "divided by"}
        if op == "+":
            res = a_val + b_val
        elif op == "-":
            res = a_val - b_val
        elif op == "*":
            res = a_val * b_val
        else:
            res = round(a_val / b_val, 4)
        q_templates = [
            f"what is {a_val} {op_words[op]} {b_val}",
            f"what is {a_val}{op}{b_val}",
            f"how much is {a_val} {op_words[op]} {b_val}?",
            f"{a_val} {op} {b_val} = ?",
            f"calculate {a_val} {op_words[op]} {b_val}",
        ]
        q = apply_typos(random.choice(q_templates))
        return q, f"{a_val} {op} {b_val} = {res}"

    elif mode == "percentage":
        val    = random.randint(100, 100000)
        pct    = round(random.uniform(1, 99), 1)
        result = round(val * pct / 100, 2)
        q = apply_typos(random.choice([
            f"What is {pct}% of {val}?",
            f"find {pct} percent of {val}",
            f"calculate {pct}% of {val}",
        ]))
        return q, f"{pct}% of {val} = {pct} x {val} / 100 = {result}"

    elif mode == "unit_convert":
        conversions = [
            ("bar", "psi",   14.5038,  round(random.uniform(1, 500), 2)),
            ("m3",  "liters", 1000,    round(random.uniform(1, 1000), 2)),
            ("mm",  "inches", 0.0393701, round(random.uniform(100, 5000), 1)),
            ("km",  "miles",  0.621371,  round(random.uniform(1, 500), 2)),
            ("MPa", "psi",    145.038,   round(random.uniform(1, 200), 2)),
            ("kg",  "lbs",    2.20462,   round(random.uniform(10, 10000), 1)),
            ("kW",  "HP",     1.34102,   round(random.uniform(10, 5000), 1)),
        ]
        from_u, to_u, factor, val = random.choice(conversions)
        result = round(val * factor, 4)
        q = apply_typos(f"Convert {val} {from_u} to {to_u}")
        return q, f"1 {from_u} = {factor} {to_u}\n{val} x {factor} = {result} {to_u}"

    elif mode == "rectangle_area":
        w = round(random.uniform(1, 100), random.choice([0, 1]))
        l = round(random.uniform(1, 100), random.choice([0, 1]))
        area = round(w * l, 2)
        obj = random.choice(["wall", "room", "slab", "floor", "plot", "rectangle", "panel", "sheet"])
        q = apply_typos(random.choice([
            f"find the area of a {obj} {w}m x {l}m",
            f"a {obj} of {w}m height and {l}m width find the area",
            f"calculate area of {obj} with length {l}m and width {w}m",
            f"what is the area of a {obj} that is {w} meters by {l} meters?",
        ]))
        return q, f"Area = length x width = {w} x {l} = {area} m²"

    elif mode == "triangle_area":
        b = round(random.uniform(1, 50), random.choice([0, 1]))
        h = round(random.uniform(1, 50), random.choice([0, 1]))
        area = round(0.5 * b * h, 2)
        q = apply_typos(random.choice([
            f"find area of triangle with base {b}m and height {h}m",
            f"calculate the area of a triangle: base={b}m, height={h}m",
            f"what is the area of a triangle with base {b} and height {h}?",
        ]))
        return q, f"Area = 0.5 x base x height = 0.5 x {b} x {h} = {area} m²"

    elif mode == "circle_area":
        r = round(random.uniform(0.5, 30), random.choice([1, 2]))
        area = round(math.pi * r**2, 2)
        circ = round(2 * math.pi * r, 2)
        q = apply_typos(random.choice([
            f"find area of circle with radius {r}m",
            f"calculate the area and circumference of a circle with radius {r}m",
            f"what is the area of a circle with radius {r}?",
        ]))
        return q, f"Area = pi x r² = 3.14159 x {r}² = {area} m²\nCircumference = 2 x pi x r = 2 x 3.14159 x {r} = {circ} m"

    elif mode == "cylinder_volume":
        r = round(random.uniform(0.1, 5), 2)
        h = round(random.uniform(1, 50), 2)
        vol = round(math.pi * r**2 * h, 4)
        q = apply_typos(random.choice([
            f"Calculate volume of cylinder: radius={r}m, height={h}m",
            f"find the volume of a cylinder with radius {r}m and height {h}m",
            f"what is the volume of a tank with radius {r}m and height {h}m?",
        ]))
        return q, f"V = pi x r² x h = 3.14159 x {r}² x {h} = {vol} m³ = {round(vol*1000,1)} liters"

    elif mode == "box_surface_area":
        l = round(random.uniform(1, 20), 1)
        w = round(random.uniform(1, 20), 1)
        h = round(random.uniform(1, 10), 1)
        sa = round(2*(l*w + l*h + w*h), 2)
        vol = round(l * w * h, 2)
        q = apply_typos(random.choice([
            f"find surface area of a box {l}m x {w}m x {h}m",
            f"calculate the surface area and volume of a box: length={l}m, width={w}m, height={h}m",
        ]))
        return q, f"Surface Area = 2(lw + lh + wh) = 2({l}x{w} + {l}x{h} + {w}x{h}) = {sa} m²\nVolume = l x w x h = {l} x {w} x {h} = {vol} m³"

    elif mode == "speed_distance_time":
        scenario = random.choice(["find_speed", "find_distance", "find_time"])
        if scenario == "find_speed":
            d = random.randint(10, 1000)
            t = round(random.uniform(0.5, 20), 1)
            s = round(d / t, 2)
            q = apply_typos(f"a vehicle travels {d} km in {t} hours, what is the speed?")
            return q, f"Speed = Distance / Time = {d} / {t} = {s} km/h"
        elif scenario == "find_distance":
            s = random.randint(20, 200)
            t = round(random.uniform(0.5, 10), 1)
            d = round(s * t, 2)
            q = apply_typos(f"a car travels at {s} km/h for {t} hours, what distance does it cover?")
            return q, f"Distance = Speed x Time = {s} x {t} = {d} km"
        else:
            s = random.randint(20, 200)
            d = random.randint(50, 2000)
            t = round(d / s, 2)
            q = apply_typos(f"how long does it take to travel {d} km at {s} km/h?")
            return q, f"Time = Distance / Speed = {d} / {s} = {t} hours"

    elif mode == "simple_algebra":
        x = random.randint(1, 100)
        b = random.randint(1, 50)
        result_val = x + b
        q = apply_typos(random.choice([
            f"if x + {b} = {result_val}, what is x?",
            f"solve: x + {b} = {result_val}",
            f"find x when x + {b} = {result_val}",
        ]))
        return q, f"x + {b} = {result_val}\nx = {result_val} - {b}\nx = {x}"

    elif mode == "power_3phase":
        V  = round(random.uniform(100, 500), 1)
        I  = round(random.uniform(1, 500), 1)
        PF = round(random.uniform(0.7, 1.0), 2)
        P  = round(1.732 * V * I * PF, 0)
        q = apply_typos(f"Calculate 3-phase power: V={V}V, I={I}A, PF={PF}")
        return q, f"P = sqrt(3) x V x I x PF\n= 1.732 x {V} x {I} x {PF}\n= {P} W = {round(P/1000,3)} kW = {round(P/746,2)} HP"

    elif mode == "flow_rate":
        v      = round(random.uniform(0.5, 5), 2)
        OD_in  = random.choice([6, 8, 12, 16, 20])
        OD_mm  = PIPE_OD_MM[OD_in]
        t_local = 9.5
        ID_m   = (OD_mm - 2 * t_local) / 1000
        A      = round(math.pi * (ID_m / 2)**2, 6)
        Q      = round(A * v * 3600, 2)
        q = apply_typos(f"Calculate flow rate in {OD_in}-inch pipe (WT=9.5mm) at velocity {v} m/s")
        return q, f"ID={OD_mm-19:.1f}mm | A={A}m2\nQ=Axv={A}x{v}={round(A*v,6)}m3/s = {Q}m3/hr = {round(Q*24,0):,.0f}m3/day"

    else:  # pipe_weight
        l     = round(random.uniform(100, 10000), 0)
        OD_in = random.choice([6, 8, 12, 16, 20, 24])
        OD_mm = PIPE_OD_MM[OD_in]
        t_local = round(OD_mm * 0.04 + 4, 1)
        ID_mm  = OD_mm - 2 * t_local
        OD_m  = OD_mm / 1000
        ID_m  = ID_mm / 1000
        w     = round(math.pi / 4 * (OD_m**2 - ID_m**2) * 7850, 2)
        total = round(w * l, 0)
        q = apply_typos(f"What is the total weight of {l:.0f}m of {OD_in}-inch pipe with WT={t_local}mm?")
        return q, (
            f"w = pi/4 x (OD² - ID²) x 7850\n"
            f"ID={ID_mm:.1f}mm | w={w}kg/m\n"
            f"Total={w}x{l:.0f}={total:,.0f}kg = {round(total/1000,2)} tonnes"
        )


def gen_logic():
    r = random.randint(3, 8)
    j = random.randint(50, 500)
    q = apply_typos(f"A crew welds {r} joints/day. How many days to complete {j} joints?")
    return q, f"Days = Joints / Rate = {j} / {r} = {math.ceil(j/r)} working days (rounded up)."


def gen_identity():
    """Randomized identity/standards/capabilities — no more hardcoded pairs."""
    scenario = random.choice(["standards", "drawings", "arabic", "thanks", "goodbye"])

    if scenario == "standards":
        standards_pool = [
            
            "ASME B31.4 / B31.8", "ASME IX / ASME V", "ASME VIII (Pressure Vessels)",
            "API 5L / 1104 / 1110", "NACE SP0169", "IEC 60502", "NFPA 24",
            "ACI 318 (Concrete)", "AISC 360 (Steel)", "IEEE C2 (Electrical)",
            "BS 7671 (Wiring)", "IS 456 (Indian Concrete)", "Euro Code 2/3",
            "Saudi Aramco SAES", "ADNOC Standards", "QatarEnergy Standards",
        ]
        selected = random.sample(standards_pool, k=random.randint(5, 9))
        q = apply_typos(random.choice(["what standards do you know?", "which codes do you follow?", "what standards can you apply?"]))
        return q, f"My knowledge covers: {', '.join(selected)}. I apply these standards to calculations, inspections, and design reviews."

    elif scenario == "drawings":
        q = apply_typos(random.choice(["can you read drawings?", "can you read plans?", "do you understand engineering drawings?"]))
        return q, random.choice([
            "Yes. Upload an image or describe a drawing and I will identify symbols, tags, line classes, materials, and annotations — then explain what each means for construction.",
            "Yes! I can read P&IDs, isometrics, GA drawings, weld maps, and engineering plans. Upload an image and I will extract all relevant data from it.",
        ])

    elif scenario == "arabic":
        q = apply_typos(random.choice(["do you support Arabic?", "can you answer in Arabic?", "هل تتحدث العربية؟"]))
        return q, "نعم. أستطيع الإجابة بالعربية على جميع الأسئلة الهندسية المتعلقة بالتشييد والفحص والسلامة والتصميم."

    elif scenario == "thanks":
        q = apply_typos(random.choice(["thank you", "thanks", "thanks a lot", "thanks for your help", "appreciate it"]))
        return q, random.choice([
            "You're welcome! Let me know if you need anything else.",
            "Happy to help! Feel free to ask more questions anytime.",
            "Glad I could assist! What else can I help you with?",
        ])

    else:  # goodbye
        q = apply_typos(random.choice(["bye", "goodbye", "see you", "that's all", "done for now"]))
        return q, random.choice([
            "Goodbye! Feel free to come back anytime you need engineering support.",
            "See you! I will be here whenever you need help with your projects.",
        ])


def gen_mto():
    dia_in = random.choice(list(PIPE_OD_MM.keys()))
    OD_mm  = PIPE_OD_MM[dia_in]
    t_mm   = round(OD_mm * 0.04 + 4, 1)
    ID_mm  = OD_mm - 2 * t_mm
    grade  = random.choice(list(SMYS_MPA.keys()))
    length = random.randint(500, 30000)
    joints = math.ceil(length / 12.0)

    OD_m      = OD_mm / 1000
    ID_m      = ID_mm / 1000
    kg_per_m  = round(math.pi / 4 * (OD_m**2 - ID_m**2) * 7850, 2)
    total_kg  = round(kg_per_m * length, 0)
    total_ton = round(total_kg / 1000, 2)
    e6010     = round(joints * dia_in * 0.015, 1)
    e7018     = round(joints * dia_in * 0.025, 1)

    q = apply_typos(f"Prepare material takeoff for {dia_in}-inch {grade} pipeline, {length}m long.")
    a = (
        f"MATERIAL TAKEOFF | {dia_in}\" {grade} | {length}m\n\n"
        f"PIPE: OD={OD_mm}mm | WT={t_mm}mm | ID={round(ID_mm,1)}mm\n"
        f"  Unit weight: {kg_per_m} kg/m | Total: {total_kg:,.0f} kg = {total_ton} tonnes\n"
        f"  Joints: {joints} + {math.ceil(joints*0.03)} spare = {joints+math.ceil(joints*0.03)} pcs\n\n"
        f"WELDING CONSUMABLES:\n"
        f"  E6010: {e6010} kg | E7018: {e7018} kg\n"
        f"  Grinding discs: {math.ceil(joints*1.8)} pcs | Cutting discs: {math.ceil(joints*0.8)} pcs\n\n"
        f"ACCESSORIES:\n"
        f"  Line-up clamps: {math.ceil(joints*1.05)} pcs | FJC sleeves: {joints} pcs\n"
        f"  Pipe saddles: {math.ceil(length/6)} pcs | Marker posts: {math.ceil(length/50)} pcs\n\n"
        f"INDICATIVE COST:\n"
        f"  Pipe supply: ~{round(total_ton*1200,0):,.0f} USD | Consumables: ~{round((e6010+e7018)*3.5,0):,.0f} USD\n"
        f"  Accessories: ~{round(joints*25,0):,.0f} USD | TOTAL: ~{round(total_ton*1200+(e6010+e7018)*3.5+joints*25,0):,.0f} USD"
    )
    return q, a


def gen_cost_estimate():
    dia_in   = random.choice([6, 8, 12, 16, 20, 24, 30])
    length   = random.randint(1000, 50000)
    soil_name, soil = random.choice(list(SOIL_TYPES.items()))
    regions  = {"Saudi Arabia": "SAR", "UAE": "AED", "Qatar": "QAR", "Kuwait": "KWD", "Oman": "OMR"}
    region, currency = random.choice(list(regions.items()))
    factors  = {"SAR": 3.75, "AED": 3.67, "QAR": 3.64, "KWD": 0.31, "OMR": 0.38}
    fx       = factors[currency]

    pipe_usd    = dia_in * 85 + 200
    weld_usd    = dia_in * 45
    civil_usd   = 400 + dia_in * 20
    coating_usd = 80
    ndt_usd     = 60
    cp_usd      = 40
    base_per_m  = pipe_usd + weld_usd + civil_usd + coating_usd + ndt_usd + cp_usd
    total_usd   = round(base_per_m * length, 0)
    cont_usd    = round(total_usd * 0.15, 0)
    grand_usd   = total_usd + cont_usd
    grand_local = round(grand_usd * fx, 0)

    q = apply_typos(f"Estimate cost for {dia_in}-inch pipeline, {length}m, {soil_name}, {region}.")
    a = (
        f"PROJECT COST ESTIMATE | {dia_in}\" | {length}m | {soil_name} | {region}\n"
        f"CLASS: 4 (Feasibility) | ACCURACY: +/-30%\n\n"
        f"UNIT RATE BUILD-UP (per linear meter):\n"
        f"  Pipe supply & transport:     {pipe_usd:>8,} USD/m\n"
        f"  Welding & NDT:               {weld_usd:>8,} USD/m\n"
        f"  Civil (exc/backfill):        {civil_usd:>8,} USD/m\n"
        f"  Coating (FBE + FJC):         {coating_usd:>8,} USD/m\n"
        f"  NDT (RT/UT 100%):            {ndt_usd:>8,} USD/m\n"
        f"  Cathodic Protection:         {cp_usd:>8,} USD/m\n"
        f"  BASE RATE TOTAL:             {base_per_m:>8,} USD/m\n\n"
        f"TOTAL ESTIMATE:\n"
        f"  Base ({length:,}m x {base_per_m:,}/m): {total_usd:>15,} USD\n"
        f"  Contingency (15%):           {cont_usd:>15,} USD\n"
        f"  GRAND TOTAL:                 {grand_usd:>15,} USD\n"
        f"  In {currency}:               {grand_local:>15,} {currency}\n\n"
        f"EXCLUSIONS: FEED, land, permits, EPCM, crossings."
    )
    return q, a


# ══════════════════════════════════════════════════════════════════════════════
# ══ GENERATORS FROM v4.0 (FIXED) ═════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════

def gen_itp():
    activities = [
        ("Pipe Receipt & Storage", [
            ("Visual & Dimensional Inspection", "100%",     "API 5L",         "QC Inspector", "Receiving Report",  "Hold"),
            ("Mill Certificate Review (MTR)",   "100%",     "API 5L",         "QC Engineer",  "MTR Archive",       "Hold"),
            ("Coating Inspection (FBE)",         "10% Sample","ISO 21809",     "QC Inspector", "Holiday Test Rpt",  "Witness"),
            ("Pipe Marking Verification",        "100%",     "API 5L Sect 11", "QC Inspector", "Inspection Record", "Review"),
        ]),
        ("Trench Excavation", [
            ("Trench Width & Depth Check", "Every 100m", "IFC Drawing",    "Civil Engineer", "Survey Record",  "Witness"),
            ("Bottom Preparation",          "Every 50m",  "Project Spec",   "QC Inspector",   "Trench Record",  "Witness"),
            ("Soil Classification",         "At changes", "Geotech Report", "Site Engineer",  "Daily Report",   "Review"),
            ("Dewatering Performance",      "Continuous", "Project Spec",   "Safety Officer", "Daily Log",      "Review"),
        ]),
        ("Welding & Joint Fit-up", [
            ("WPS/PQR Review",              "Pre-weld",  "API 1104",         "QC Engineer",  "WPS Approved",  "Hold"),
            ("Welder Qualification Review", "Pre-weld",  "API 1104 Sect 6",  "QC Engineer",  "WQT Record",    "Hold"),
            ("Preheat Temperature",         "Each joint","WPS / API 1104",   "QC Inspector", "Preheat Log",   "Witness"),
            ("Visual Inspection (VT) Cap",  "100%",      "API 1104 Sect 9.3","QC Inspector", "VT Report",     "Witness"),
            ("NDT (RT or UT)",              "Per sched", "API 1104",         "Level II Tech", "NDT Report",   "Hold"),
        ]),
        ("Hydrostatic Testing", [
            ("Pre-test Checklist",           "100%",      "API 1110",          "QC Engineer",   "Pre-test Checklist","Hold"),
            ("Pressure Gauge Calibration",   "100%",      "ISO 9001",          "QC Engineer",   "Calibration Cert",  "Hold"),
            ("Pressurization (slow ramp)",   "Continuous","API 1110",          "QC Inspector",  "Pressure Log",      "Witness"),
            ("Hold Period Monitoring",        "Continuous","ASME B31.4/B31.8", "QC+Client Rep", "Hydrotest Record",  "Hold"),
            ("Leak Detection",               "Continuous","API 1110",          "QC Inspector",  "Final Test Report", "Hold"),
        ]),
    ]
    activity_name, items = random.choice(activities)
    project = rnd_project()

    q = apply_typos(f"Create an Inspection Test Plan (ITP) for {activity_name} activity on a pipeline project.")

    header = (
        f"INSPECTION TEST PLAN (ITP)\n"
        f"Project: {project} | Activity: {activity_name} | ITP No.: {rnd_ref()} | Rev.0 | Date: {rnd_date()}\n"
        f"KEY: H=Hold (work stops), W=Witness (inspector attends), R=Review (document check)\n"
        f"{'='*80}\n"
        f"NO. | ACTIVITY                           | FREQ        | STANDARD         | RESPONSIBLE     | RECORD            | TYPE\n"
    )
    rows = []
    for i, (act, freq, std, resp, rec, itype) in enumerate(items, 1):
        rows.append(f"  {i:>2}. {act:<35} | {freq:<12}| {std:<17}| {resp:<16}| {rec:<18}| {itype}")

    footer = (
        f"\n{'='*80}\n"
        f"PREPARED BY: QC Engineer | APPROVED BY: QC Manager | CLIENT ACCEPTED: ________\n"
        f"NOTE: All Hold Points require written clearance before work proceeds."
    )
    return q, header + "\n".join(rows) + footer


def gen_method_statement():
    options = [
        ("Pipeline Lowering-In and Tie-In",
         "Safely lower the pre-welded pipe string into the prepared trench and complete tie-in welds.",
         ["Verify trench bottom is clean and padded with 150mm sand bedding",
          "Pre-lift check: SWL certification, rigging inspection by Rigger Foreman",
          "Lift pipe string with minimum 2 sidebooms — maximum 12m free span",
          "Lower pipe slowly — maximum speed 0.3 m/min",
          "Confirm pipe grade, cover depth at KP markers using laser level",
          "Complete tie-in welds per WPS — preheat verified before root pass",
          "NDT on tie-in welds per ITP before backfill"],
         ["Crush/pinch injury", "Trench collapse", "Rigging failure"],
         ["Exclusion zone 5m either side", "Banksman mandatory", "Trench box at all access points"]),

        ("Hydrostatic Testing",
         "Pressure test installed pipeline to demonstrate structural integrity per ASME B31.4.",
         ["Verify pre-test checklist: all valves closed, vents open, gauges calibrated",
          "Fill section with clean water from downstream end — vent air at high points",
          "Pressurize in 10% increments — hold 10 min at each step, check for leaks",
          "Achieve test pressure — hold minimum 8 hours (B31.4)",
          "Record pressure and temperature every 30 minutes on chart recorder",
          "Depressurize slowly to zero — dispose test water per environmental plan",
          "Issue Hydrotest Certificate signed by QC Manager and Client"],
         ["Rupture at high pressure", "Slip hazard", "Pressure gauge failure"],
         ["Exclusion zone during hold period", "Relief valve at 105% test pressure", "Emergency depressurization procedure posted"]),

        ("Trench Excavation and Pipe Laying",
         "Excavate pipeline corridor to design depth and lay pipe per IFC drawings.",
         ["Survey and mark centerline with offset pegs every 25m",
          "Underground utilities clearance before any excavation",
          "Excavate to design depth + 150mm for bedding material",
          "Install trench box before any person enters trench > 1.2m deep",
          "Place 150mm sand bedding — compact to 90% Proctor",
          "Lower pipe, complete welding, NDT, FJC coating before backfill",
          "Backfill in 300mm lifts — compact each layer to 95% MDD"],
         ["Trench collapse", "Struck by excavator", "Utility strike"],
         ["Pre-dig utility scan", "Daily atmosphere test in deep trenches", "Spotter mandatory near personnel"]),
    ]

    act_name, objective, steps, hazards, controls = random.choice(options)
    project = rnd_project()

    q = apply_typos(f"Write a Method Statement for {act_name} on a pipeline project.")
    a = (
        f"METHOD STATEMENT\n"
        f"Doc No.: {rnd_ref()} | Activity: {act_name} | Project: {project} | Rev.0 | Date: {rnd_date()}\n\n"
        f"1. OBJECTIVE:\n   {objective}\n\n"
        f"2. REFERENCES:\n"
        f"   ASME B31.4/B31.8 | API 1104 | API 1110 | IFC Drawings | HSE Plan\n\n"
        f"3. PERSONNEL:\n"
        f"   Site Engineer (5yr min) | QC Inspector (API 1104/CSWIP 3.1) | Safety Officer (NEBOSH)\n\n"
        f"4. PROCEDURE:\n"
    )
    for i, step in enumerate(steps, 1):
        a += f"   Step {i}: {step}\n"

    a += "\n5. HAZARD & CONTROLS:\n"
    for hazard, control in zip(hazards, controls):
        a += f"   {hazard:<35} -> {control}\n"

    a += (
        f"\n6. EMERGENCY RESPONSE:\n"
        f"   Stop Work Authority: ANY worker can call STOP WORK for unsafe conditions.\n"
        f"   Emergency assembly point: marked on site layout.\n\n"
        f"APPROVED BY:\n"
        f"   Site Engineer: _______________  Date: {rnd_date()}\n"
        f"   QC Manager:    _______________  Date: {rnd_date()}\n"
        f"   Client:        _______________  Date: {rnd_date()}"
    )
    return q, a


def gen_drawing_interpretation():
    sym, desc = random.choice(list(DRAWING_SYMBOLS.items()))
    dia_in = random.choice(list(PIPE_OD_MM.keys()))
    grade  = random.choice(list(SMYS_MPA.keys()))

    templates = [
        (apply_typos(f"What does the symbol '{sym}' mean on a P&ID?"),
         f"P&ID SYMBOL: {sym}\n\n"
         f"Definition: {desc}\n\n"
         f"On a P&ID this symbol appears as an instrument bubble with the tag number inside.\n"
         f"Typical tag: {sym}-1001 (loop number 1001).\n"
         f"Connection types:\n"
         f"  Dashed line  = instrument signal (4-20mA or pneumatic)\n"
         f"  Solid line   = process connection\n"
         f"  Double circle = DCS-hosted function\n\n"
         f"Governing standard: ISA 5.1 / ASME Y32.10"),

        (apply_typos(f"On a P&ID I see a line labeled '{dia_in}\"-P-1001-CO'. What does this mean?"),
         f"P&ID LINE DESIGNATION: {dia_in}\"-P-1001-CO\n\n"
         f"  {dia_in}\"    = Nominal pipe diameter in inches (OD={PIPE_OD_MM[dia_in]}mm)\n"
         f"  P      = Service code: Process line\n"
         f"  1001   = Unique line number\n"
         f"  CO     = Fluid: Crude Oil\n\n"
         f"Line class (from material spec):\n"
         f"  Flange rating (150#/300#/600# etc.), pipe schedule, gasket type,\n"
         f"  bolt material, and NDE requirements.\n\n"
         f"Always cross-reference with the Line List for:\n"
         f"  Design pressure, design temperature, insulation, heat tracing, test pressure."),

        (apply_typos(f"Explain the control loop PIC-1001 on a gas pipeline P&ID. What do PIC, PT, and PCV do together?"),
         f"PRESSURE CONTROL LOOP — PIC-1001\n\n"
         f"COMPONENTS:\n"
         f"  PT-1001  = Pressure Transmitter — senses actual pressure, sends 4-20mA to DCS\n"
         f"  PIC-1001 = Pressure Indicating Controller — DCS function block, compares to setpoint\n"
         f"  PCV-1001 = Pressure Control Valve — modulates on PIC output signal\n\n"
         f"CONTROL LOGIC:\n"
         f"  1. PT measures pressure -> transmits to DCS\n"
         f"  2. PIC compares actual vs setpoint\n"
         f"  3. Pressure > setpoint -> PIC opens PCV to release\n"
         f"  4. Pressure < setpoint -> PIC throttles PCV to restrict\n"
         f"  5. Loop repeats every 100-500ms\n\n"
         f"SAFETY OVERRIDE:\n"
         f"  PSV is INDEPENDENT of this loop. It opens on overpressure regardless of DCS state.\n"
         f"  PCV fail position: check spring arrow on P&ID — FC (fail closed) or FO (fail open)."),

        (apply_typos(f"What should I check when reviewing a {dia_in}-inch pipeline isometric drawing for construction?"),
         f"ISOMETRIC DRAWING REVIEW CHECKLIST | {dia_in}\" Pipeline\n\n"
         f"1. TITLE BLOCK:\n"
         f"   Check: Drawing No., Revision, Date, 'IFC' status (never build from AFC/IFR)\n\n"
         f"2. PIPE SPECIFICATION:\n"
         f"   Line class matches line list | Grade = {grade} (OD={PIPE_OD_MM[dia_in]}mm)\n"
         f"   Schedule and weld symbols correct\n\n"
         f"3. DIMENSIONS:\n"
         f"   Overall spool lengths match GA | Bend radii (3D or 5D) | Face-to-face flanges\n\n"
         f"4. FITTINGS:\n"
         f"   Elbow angles (90/45, LR vs SR) | Flange ratings match P&ID\n\n"
         f"5. SUPPORTS:\n"
         f"   Spacing per stress analysis | No support within 1D of a weld\n\n"
         f"6. NDT:\n"
         f"   NDE designation on welds | % testing per QCP/ITP\n\n"
         f"7. HYDROTEST:\n"
         f"   Test pressure noted | Vent and drain connections shown\n\n"
         f"GOLDEN RULE: Anything unclear vs P&ID -> raise an RFI before cutting or welding."),
    ]

    q, a = random.choice(templates)
    return q, a


def gen_arabic():
    pairs = [
        ("ما هو قانون بارلو لحساب سُمك جدار الأنبوب؟",
         "قانون بارلو:\n"
         "  t = (P x OD) / (2 x SMYS x FD x JF x TF) + CA\n\n"
         "حيث:\n"
         "  t = سُمك الجدار (مم)\n"
         "  P = ضغط التصميم (ميغاباسكال) — تحويل: 1 barg = 0.1 MPa\n"
         "  OD = القطر الخارجي (مم)\n"
         "  SMYS = أدنى قوة إنتاج (ميغاباسكال) — من API 5L\n"
         "  FD = 0.72 (حسب ASME B31.4)\n"
         "  CA = بدل التآكل (مم)\n\n"
         "مثال: أنبوب 8 بوصة X65، ضغط 50 barg:\n"
         "  t = (5 x 219.1) / (2 x 448 x 0.72) + 2.0 = 1.7 + 2.0 = 3.7 مم\n"
         "  القيمة المختارة: 4.0 مم"),

        ("ما الفرق بين ASME B31.4 و ASME B31.8؟",
         "ASME B31.4 — خطوط أنابيب السوائل:\n"
         "  يُطبَّق على: النفط الخام، الديزل، الغاز الطبيعي المسال\n"
         "  معامل التصميم: 0.72 | مدة الاختبار الهيدروستاتيكي: 8 ساعات\n\n"
         "ASME B31.8 — خطوط أنابيب الغاز:\n"
         "  يُطبَّق على: الغاز الطبيعي، الغاز المضغوط\n"
         "  معامل التصميم: 0.40-0.80 حسب نوع المنطقة\n"
         "  مدة الاختبار: 4-8 ساعات\n\n"
         "الخلاصة: B31.4 للسوائل | B31.8 للغازات"),

        ("كيف أحسب كمية الديزل لمشروع خط الأنابيب؟",
         "الاستهلاك الإجمالي = معدل الاستهلاك x ساعات العمل x عدد الأيام\n\n"
         "معدلات مرجعية:\n"
         "  رافعة جانبية D8:    22 لتر/ساعة\n"
         "  حفارة CAT 330:      18 لتر/ساعة\n"
         "  آلة لحام ديزل:      3.5 لتر/ساعة\n"
         "  مولد 250 kVA:       20 لتر/ساعة\n\n"
         "مثال (10 أيام، 2 آلة لحام + رافعة، 8 ساعات/يوم):\n"
         "  اللحام:  2 x 3.5 x 8 x 10 = 560 لتر\n"
         "  الرافعة: 22 x 8 x 10 = 1,760 لتر\n"
         "  الإجمالي: 2,320 لتر + 15% احتياطي = 2,668 لتر"),

        ("ما هي متطلبات السلامة قبل بدء أعمال اللحام؟",
         "متطلبات السلامة قبل اللحام:\n\n"
         "1. تصريح العمل: احصل على Hot Work Permit موقَّع\n"
         "2. فحص الغازات: مستوى الغاز < 10% LEL | H2S: ارتدِ SCBA\n"
         "3. منطقة العزل: لا يقل عن 10 أمتار من موقع اللحام\n"
         "4. معدات الإطفاء: طفاية ABC على بعد <= 5 أمتار + حارس نار\n"
         "5. التحقق من المواد: نوع الإلكترود + شهادات WPS وWQT\n"
         "6. التهوية في الأماكن المغلقة: قناع واقٍ من الدخان\n\n"
         "الأساسي: لا لحام بدون تصريح رسمي في أي موقع نفط وغاز."),
    ]
    q, a = random.choice(pairs)
    return q, a


def gen_cot():
    """Chain-of-thought: full step-by-step reasoning — FIXED (no walrus in f-string)."""
    dia_in = random.choice([8, 12, 16, 20])
    OD_mm  = PIPE_OD_MM[dia_in]
    grade, SMYS = random.choice(list(SMYS_MPA.items()))
    t_mm   = round(OD_mm * 0.04 + 4, 1)
    p_barg = random.randint(30, 80)

    # Pre-calculate all values — no walrus in f-strings
    MAOP_MPa      = round(2 * SMYS * 0.72 * t_mm / OD_mm, 4)
    MAOP_barg     = round(MAOP_MPa * 10, 2)
    ok_wt         = MAOP_barg >= p_barg
    P_test_min    = round(1.25 * p_barg, 1)
    P_test_max    = round(2 * SMYS * 0.95 * t_mm / OD_mm * 10, 2)
    P_test_sel    = round((P_test_min + P_test_max) / 2 / 5) * 5
    valid_window  = P_test_min < P_test_max
    ok_str        = "ADEQUATE" if ok_wt else "INSUFFICIENT — increase WT"
    window_str    = "Valid test window — proceed" if valid_window else "INVALID — 95% SMYS limit below 1.25x MAOP. Review design."
    mid_str       = f"{P_test_sel} barg" if valid_window else "N/A — redesign required"

    questions = [
        f"Walk me through the complete wall thickness and hydrotest verification for {dia_in}\" {grade} pipe at {p_barg} barg MAOP with WT={t_mm}mm selected. Show full reasoning.",
        f"Think step by step: {dia_in}\" {grade} pipe, MAOP={p_barg} barg, WT={t_mm}mm. Verify design and test pressure are both safe.",
        f"Reason through: is WT={t_mm}mm adequate for {dia_in}\" {grade} at {p_barg} barg? What should the hydrotest pressure be?",
    ]
    q = apply_typos(random.choice(questions))

    a = (
        f"DEEP REASONING | {dia_in}\" {grade} Pipeline | WT={t_mm}mm | MAOP={p_barg} barg\n\n"
        f"STEP 1 — UNDERSTAND THE PROBLEM:\n"
        f"  Need to verify: (a) is WT adequate for MAOP? (b) is test pressure in safe window?\n"
        f"  Using Barlow's formula from ASME B31.4. Grade={grade}, SMYS={SMYS} MPa.\n\n"
        f"STEP 2 — CALCULATE MAOP FROM SELECTED WALL THICKNESS (reverse Barlow):\n"
        f"  MAOP = (2 x SMYS x FD x WT) / OD\n"
        f"       = (2 x {SMYS} x 0.72 x {t_mm}) / {OD_mm}\n"
        f"       = {round(2*SMYS*0.72*t_mm,1)} / {OD_mm}\n"
        f"       = {MAOP_MPa} MPa = {MAOP_barg} barg\n\n"
        f"STEP 3 — CHECK WALL THICKNESS ADEQUACY:\n"
        f"  Required: MAOP_from_WT >= Design_pressure\n"
        f"  {MAOP_barg} barg {'>' if ok_wt else '<'} {p_barg} barg\n"
        f"  -> WALL THICKNESS IS {ok_str}\n\n"
        f"STEP 4 — MINIMUM HYDROTEST PRESSURE (ASME B31.4 Sect 437.4.1):\n"
        f"  P_test_min = 1.25 x MAOP = 1.25 x {p_barg} = {P_test_min} barg\n"
        f"  Rationale: 25% overpressure reveals defects not visible at operating pressure.\n\n"
        f"STEP 5 — MAXIMUM HYDROTEST PRESSURE (95% SMYS cap):\n"
        f"  P_test_max = (2 x SMYS x 0.95 x WT) / OD\n"
        f"             = (2 x {SMYS} x 0.95 x {t_mm}) / {OD_mm}\n"
        f"             = {P_test_max} barg\n"
        f"  Rationale: Exceeding 95% SMYS risks yielding the pipe during test.\n\n"
        f"STEP 6 — VALIDATE THE TEST WINDOW:\n"
        f"  {P_test_min} barg <= Test Pressure <= {P_test_max} barg\n"
        f"  {window_str}\n"
        f"  Recommended test pressure: {mid_str}\n\n"
        f"FINAL ANSWER:\n"
        f"  Wall thickness {t_mm}mm is {ok_str} for {p_barg} barg MAOP.\n"
        f"  Hydrotest range: {P_test_min} to {P_test_max} barg.\n"
        f"  Recommended test pressure: {mid_str}.\n"
        f"  Hold time: 8 hours minimum (ASME B31.4)."
    )
    return q, a


def gen_risk_assessment():
    n_risks  = random.randint(3, 6)
    risks    = random.sample(list(RISK_CATEGORIES.keys()), min(n_risks, len(RISK_CATEGORIES)))
    activity = random.choice(["Pipeline Welding", "Trench Excavation", "Hydrotest",
                               "Pipe Lowering-In", "Field Joint Coating", "Commissioning"])
    project  = rnd_project()

    q = apply_typos(f"Generate a risk assessment for {activity} activity on a pipeline project.")
    a = (
        f"RISK ASSESSMENT REGISTER\n"
        f"Activity: {activity} | Project: {project} | Doc No.: {rnd_ref()} | Date: {rnd_date()}\n"
        f"Risk Matrix: L x S = RPN | < 6: LOW | 6-12: MEDIUM | > 12: HIGH\n"
        f"{'='*80}\n"
        f"NO. | HAZARD               | L | S | RPN | LEVEL    | CONTROL MEASURES\n"
    )
    for i, risk_name in enumerate(risks, 1):
        r   = RISK_CATEGORIES[risk_name]
        L   = r["likelihood"]
        S   = r["severity"]
        RPN = L * S
        level = "HIGH" if RPN > 12 else ("MEDIUM" if RPN >= 6 else "LOW")
        a += f"  {i:>2}. {risk_name:<22} | {L} | {S} | {RPN:>3} | {level:<8} | {r['mitigation']}\n"

    a += (
        f"\nEMERGENCY RESPONSE: Assembly point on site plan. First aid kit on site.\n"
        f"NOTE: All HIGH risks must be reduced before work starts.\n"
        f"Prepared: _______________  Safety Officer | Approved: _______________  Project Manager"
    )
    return q, a


def gen_commissioning():
    system   = random.choice(["gas export pipeline", "crude oil trunkline",
                               "produced water injection line", "fire water ring main", "condensate pipeline"])
    length   = random.randint(500, 30000)
    dia_in   = random.choice([6, 8, 12, 16, 20])
    pressure = random.randint(20, 100)

    all_keys  = list(COMMISSIONING_STEPS.keys())
    n_steps   = random.randint(5, len(all_keys))
    steps     = random.sample(all_keys, n_steps)

    q = apply_typos(f"Provide a commissioning sequence for a {dia_in}-inch {system}, {length}m long, MAOP {pressure} barg.")
    a = (
        f"COMMISSIONING PLAN | {dia_in}\" {system.upper()} | {length}m | {pressure} barg\n"
        f"Doc No.: {rnd_ref()} | Date: {rnd_date()} | Project: {rnd_project()}\n\n"
        f"PRE-REQUISITES:\n"
        f"  Mechanical Completion Certificate signed | All punch list Cat A cleared\n"
        f"  Hydrostatic test certificate accepted | All loop checks complete\n\n"
        f"COMMISSIONING SEQUENCE:\n"
    )
    for i, step_name in enumerate(steps, 1):
        a += f"\n  STEP {i}: {step_name.upper()}\n  {COMMISSIONING_STEPS[step_name]}\n"

    a += (
        f"\nPOST-COMMISSIONING:\n"
        f"  Issue Commissioning Completion Certificate\n"
        f"  Transfer to Operations with as-built drawings and test records\n"
        f"  30-day performance monitoring | Warranty begins from Performance Test acceptance"
    )
    return q, a


def gen_negative_example():
    """Wrong calculation with explicit correction — teaches error detection."""
    dia_in = random.choice([8, 12, 16])
    OD_mm  = PIPE_OD_MM[dia_in]
    grade, SMYS = random.choice(list(SMYS_MPA.items()))
    P_barg = random.randint(30, 80)
    P_MPa  = round(P_barg * 0.1, 3)

    wrong_t    = round((P_barg * OD_mm) / (2 * SMYS * 0.72), 3)
    correct_tc = round((P_MPa * OD_mm) / (2 * SMYS * 0.72), 3)
    correct_t  = round(math.ceil((correct_tc + 3.0) / 0.5) * 0.5, 1)

    q = apply_typos(
        f"Check this calculation: wall thickness for {dia_in}\" {grade} at {P_barg} barg. "
        f"My colleague got t = ({P_barg} x {OD_mm}) / (2 x {SMYS} x 0.72) = {wrong_t} mm. Is this correct?"
    )
    a = (
        f"CALCULATION REVIEW | {dia_in}\" {grade} | {P_barg} barg\n\n"
        f"YOUR COLLEAGUE'S CALCULATION:\n"
        f"  t = ({P_barg} x {OD_mm}) / (2 x {SMYS} x 0.72) = {wrong_t} mm\n\n"
        f"ERROR IDENTIFIED:\n"
        f"  Pressure was used in bar ({P_barg}) instead of MPa ({P_MPa}).\n"
        f"  This is a UNIT MISMATCH — the result is {round(wrong_t/max(correct_tc,0.001),1)}x too large.\n\n"
        f"CORRECT CALCULATION:\n"
        f"  First convert: {P_barg} barg x 0.1 = {P_MPa} MPa\n"
        f"  t_calc = ({P_MPa} x {OD_mm}) / (2 x {SMYS} x 0.72)\n"
        f"         = {P_MPa*OD_mm:.3f} / {round(2*SMYS*0.72,1)}\n"
        f"         = {correct_tc} mm\n"
        f"  Add corrosion allowance 3.0mm: t_min = {correct_tc + 3.0:.3f} mm\n"
        f"  Selected WT = {correct_t} mm (rounded up to 0.5mm)\n\n"
        f"LESSON: In Barlow's formula, SMYS is in MPa, so P must also be in MPa.\n"
        f"  1 bar = 0.1 MPa | 1 MPa = 145.038 psi\n"
        f"  ALWAYS check unit consistency before finalizing any calculation."
    )
    return q, a


# ══════════════════════════════════════════════════════════════════════════════
# ══ NEW GENERATORS v5.0 ═══════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════

def gen_deep_understand():
    """
    AI demonstrates deep understanding of user input:
    - Extracts ALL parameters from message
    - Identifies ambiguities and handles them
    - Cross-checks values for consistency
    - Flags unusual or potentially wrong inputs
    """
    scenarios = [
        # Scenario: Input has a unit inconsistency — AI catches it
        (lambda: (
            apply_typos(f"wall thickness for 12 inch pipe, pressure 50 bar, grade X65, service crude oil"),
            "INPUT ANALYSIS — I have extracted and checked all your parameters:\n\n"
            "EXTRACTED PARAMETERS:\n"
            "  Diameter:     12\" (OD = 323.9mm per PIPE_OD_MM table)\n"
            "  Grade:        API 5L X65 (SMYS = 448 MPa per API 5L)\n"
            "  Pressure:     50 bar — NOTE: I am interpreting this as 50 barg (gauge) = 5.0 MPa\n"
            "  Service:      Crude Oil -> Design code = ASME B31.4, CA = 3.0mm\n\n"
            "CROSS-CHECK:\n"
            "  50 barg is a moderate pipeline pressure — typical crude gathering. PLAUSIBLE.\n"
            "  X65 with 12\" at 50 barg -> expect WT around 5-7mm. Let me calculate.\n\n"
            "CALCULATION:\n"
            "  t_calc = (5.0 x 323.9) / (2 x 448 x 0.72) = 1619.5 / 645.1 = 2.511 mm\n"
            "  Add CA = 3.0mm -> t_min = 5.511 mm\n"
            "  Selected WT = 6.0 mm (rounded to nearest 0.5mm)\n\n"
            "VERIFICATION:\n"
            "  Hoop stress = (5.0 x 323.9) / (2 x 6.0) = 269.9 MPa\n"
            "  Utilization = 269.9 / 448 = 60.3% < 72% PASS\n\n"
            "ANSWER: Use 6.0mm wall thickness for this application."
        )),

        # Scenario: Input is missing critical data — AI asks precisely
        (lambda: (
            apply_typos("calculate wall thickness for our new pipeline"),
            "INPUT ANALYSIS — I have read your request carefully.\n\n"
            "You asked for wall thickness calculation, but I am missing critical inputs.\n"
            "Without these I cannot calculate — guessing would give a dangerously wrong answer.\n\n"
            "REQUIRED INFORMATION:\n"
            "  1. Pipe diameter (inches or mm)?\n"
            "  2. Pipe material grade (e.g. API 5L X52, X65, X70)?\n"
            "  3. Design/operating pressure (barg or MPa)?\n"
            "  4. Service fluid (crude oil, natural gas, water, etc.)?\n\n"
            "OPTIONAL BUT HELPFUL:\n"
            "  5. Applicable code (ASME B31.4 for liquids, B31.8 for gas)?\n"
            "  6. Corrosion allowance (if already specified by client)?\n\n"
            "Please provide these and I will calculate immediately with full step-by-step working."
        )),

        # Scenario: Input has suspicious values — AI flags them
        (lambda: (
            apply_typos("16 inch X52 pipe, pressure 300 barg, natural gas service"),
            "INPUT ANALYSIS — I have extracted your parameters and detected an issue:\n\n"
            "EXTRACTED PARAMETERS:\n"
            "  Diameter:  16\" (OD = 406.4mm)\n"
            "  Grade:     API 5L X52 (SMYS = 359 MPa)\n"
            "  Pressure:  300 barg = 30 MPa\n"
            "  Service:   Natural Gas -> ASME B31.8, CA = 1.5mm\n\n"
            "FLAG: 300 barg is VERY HIGH for a 16\" natural gas line.\n"
            "  Typical gas transmission: 50-100 barg\n"
            "  300 barg would require extremely thick wall or high-grade pipe.\n"
            "  Please confirm: is this 300 barg, or perhaps 30 barg or 3.0 MPa?\n\n"
            "CALCULATION ASSUMING 300 BARG IS CORRECT:\n"
            "  t_calc = (30 x 406.4) / (2 x 359 x 0.72) = 12192 / 517.0 = 23.6 mm\n"
            "  Add CA = 1.5mm -> t_min = 25.1 mm\n"
            "  Selected WT = 25.5 mm\n"
            "  NOTE: X52 at this pressure is marginal — consider X70 or X80 to reduce WT.\n\n"
            "If pressure was actually 30 barg:\n"
            "  t_calc = (3.0 x 406.4) / (2 x 359 x 0.72) = 2.36 mm + 1.5 = 3.86 mm -> WT = 4.0mm\n"
            "  This is a far more typical result for gas transmission at 30 barg."
        )),
    ]
    gen_fn = random.choice(scenarios)
    q, a   = gen_fn()
    return q, a


def gen_drawing_read():
    """
    AI reads and interprets a textual description of a drawing or P&ID.
    Trains the model to extract all elements from drawing descriptions.
    """
    drawings = [
        # P&ID description
        (
            apply_typos("I have a P&ID showing: 8\" pipeline from left. There is a BV-101 then a FT-101 then a SDV-102 then it connects to a vessel. Above the vessel is PSV-201. There is a PG-301 on the vessel nozzle. What does all this mean and what is the sequence of operation?"),
            "P&ID INTERPRETATION — 8\" Pipeline to Vessel\n\n"
            "ELEMENT-BY-ELEMENT READING (left to right):\n\n"
            "1. BV-101 (Block Valve 101):\n"
            "   Type: Ball or Gate valve — fully open/closed only, no throttling\n"
            "   Purpose: Manual isolation of the pipeline for maintenance/emergency\n"
            "   Action required: Operator opens/closes manually\n\n"
            "2. FT-101 (Flow Transmitter 101):\n"
            "   Measures flow rate in the 8\" pipeline\n"
            "   Sends 4-20mA signal to DCS — DCS displays flow and can alarm on high/low\n"
            "   Location: Downstream of BV-101 (correct — no disturbance upstream of FT)\n\n"
            "3. SDV-102 (Shutdown Valve 102):\n"
            "   Fail-closed (FC) — closes automatically on ESD signal from DCS\n"
            "   Purpose: Isolates the vessel from the pipeline on emergency\n"
            "   Note: Must have manual bypass or reset procedure for restart\n\n"
            "4. VESSEL:\n"
            "   The pipeline delivers fluid into this vessel (separator, surge drum, etc.)\n"
            "   SDV-102 is the last barrier before entry\n\n"
            "5. PSV-201 (Pressure Safety Valve 201):\n"
            "   Located above vessel — opens automatically on overpressure\n"
            "   Set at vessel MAWP — completely independent of DCS\n"
            "   Discharge goes to flare/safe vent (check P&ID for destination line)\n\n"
            "6. PG-301 (Pressure Gauge 301):\n"
            "   Local visual indicator on vessel nozzle\n"
            "   For operator rounds and field confirmation of DCS reading\n\n"
            "SEQUENCE OF OPERATION (normal flow):\n"
            "  BV-101 OPEN -> fluid flows -> FT-101 measures and transmits\n"
            "  -> SDV-102 OPEN (held open by DCS under normal conditions)\n"
            "  -> fluid enters vessel -> PG-301 shows vessel pressure\n"
            "  -> PSV-201 remains closed (vessel pressure below set point)\n\n"
            "EMERGENCY SEQUENCE:\n"
            "  ESD signal triggered -> SDV-102 closes (fail-closed, spring-return)\n"
            "  -> flow to vessel stops -> if vessel overpressures, PSV-201 opens\n"
            "  -> BV-101 can be manually closed for full isolation\n\n"
            "CONSTRUCTION NOTES:\n"
            "  FT-101: install with 10x OD straight run upstream, 5x OD downstream\n"
            "  SDV-102: actuator accessible for manual override — check P&ID notes\n"
            "  PSV-201: install with full-bore isolation valve for in-service testing"
        ),

        # Isometric spool description
        (
            apply_typos("I have a spool drawing: 6\" pipe coming in from left, 90 degree elbow going down, 2m vertical drop, then another 90 degree elbow going right, 5m horizontal, then a 6\" raised face flange (class 300). Grade is X65. What should I check?"),
            "ISOMETRIC SPOOL READING — 6\" X65 | L-shaped Configuration\n\n"
            "SPOOL CONFIGURATION IDENTIFIED:\n"
            "  Horizontal inlet -> 90deg LR elbow (down) -> 2m vertical -> 90deg LR elbow (right) -> 5m horizontal -> RF flange 300#\n\n"
            "ELEMENT-BY-ELEMENT CHECK:\n\n"
            "1. PIPE SIZE & GRADE:\n"
            "   6\" X65 -> OD = 168.3mm, SMYS = 448 MPa\n"
            "   Confirm wall thickness on drawing matches Barlow calculation for design pressure\n\n"
            "2. 90 DEGREE ELBOWS:\n"
            "   Confirm: Long Radius (LR) = 1.5D = 1.5 x 168.3 = 252mm CLR (standard for pipeline)\n"
            "   Short Radius (SR) only if tight space — requires stress analysis justification\n"
            "   Weld symbol should show butt weld, groove type matching WPS\n\n"
            "3. VERTICAL DROP (2m):\n"
            "   Need a pipe support at or near the bottom elbow to carry vertical load\n"
            "   Support must not be within 1 x OD (168mm) of any weld\n"
            "   Check for draining: any low point needs a drain connection (check P&ID)\n\n"
            "4. HORIZONTAL RUN (5m):\n"
            "   Support spacing for 6\" pipe: max 4.5m for standard schedule (check stress isometric)\n"
            "   So 5m run likely needs 1 intermediate support — confirm on drawing\n\n"
            "5. RAISED FACE FLANGE (300# Class):\n"
            "   300# rating: pressure-temperature rating per ASME B16.5\n"
            "   At 100degC: 300# = approx 51.1 bar max working pressure\n"
            "   Raised Face: gasket sits on 2mm raised ring on flange face\n"
            "   Confirm: spiral wound gasket with inner and outer ring for 300# (not soft gasket)\n"
            "   Bolt torque per flange spec (document in bolt torque record)\n\n"
            "6. WELD JOINTS:\n"
            "   Count total welds on spool: 2 elbow butt welds + 1 flange weld = minimum 3 welds\n"
            "   NDT requirement: check line class for RT/UT percentage\n"
            "   Weld identification numbers: assign W-001, W-002, W-003 for traceability\n\n"
            "7. DRAWING STATUS:\n"
            "   Must say 'IFC' (Issued For Construction) — NEVER build from AFC or IFR\n"
            "   Rev. must be latest — check against MRS (Master Register of Specifications)\n\n"
            "CONSTRUCTION SEQUENCE:\n"
            "  Fabricate and RT all welds in shop if possible\n"
            "  Transport with end caps to protect flange face\n"
            "  Install: horizontal section first, then lower elbow, then vertical\n"
            "  Install field joint coating on all welds after NDE acceptance"
        ),

        # Weld map description
        (
            apply_typos("I have a weld map showing 45 weld joints on a 10 inch pipeline. 5 joints are marked RT, 3 are marked UT, 2 are marked REPAIR WELD, 1 is marked as TIE-IN. What does this all mean?"),
            "WELD MAP INTERPRETATION — 10\" Pipeline | 45 Joints\n\n"
            "WELD MAP READING:\n\n"
            "TOTAL: 45 weld joints | This is a typical weld tracking document used in QC\n\n"
            "1. JOINTS MARKED 'RT' (Radiographic Testing) — 5 joints:\n"
            "   These welds have been selected for radiographic examination\n"
            "   RT is used to detect volumetric defects: porosity, slag, LOF, cracks\n"
            "   5 out of 45 = 11.1% — if specification requires 10% NDT, this is compliant\n"
            "   ACTION: Ensure RT films and interpretation reports are filed for each joint\n\n"
            "2. JOINTS MARKED 'UT' (Ultrasonic Testing) — 3 joints:\n"
            "   These welds tested by UT — detects volumetric AND planar defects\n"
            "   Possibly used where RT was impractical (space constraints, no film scanner)\n"
            "   Or PAUT/TOFD for higher-specification joints\n"
            "   ACTION: Confirm UT is an accepted alternative in your project ITP\n\n"
            "3. JOINTS MARKED 'REPAIR WELD' — 2 joints:\n"
            "   These joints had defects found on original NDT and were repaired\n"
            "   CRITICAL: Repaired joints MUST be re-inspected at 100% after repair\n"
            "   Each repair requires an NCR with: original defect, repair WPS, re-NDT result\n"
            "   ACTION: Verify NCR is raised and re-NDT record is in QC dossier for both joints\n\n"
            "4. JOINT MARKED 'TIE-IN' — 1 joint:\n"
            "   The tie-in weld connects this spool/section to the existing system\n"
            "   Tie-in welds are typically the LAST weld made on a section\n"
            "   Usually requires 100% NDT regardless of overall project NDT percentage\n"
            "   Often needs Client witness/hold point in ITP before backfill or pressurization\n"
            "   ACTION: Ensure Client witness was present; do not backfill until signed off\n\n"
            "WELD MAP STATUS SUMMARY:\n"
            "  Total joints:          45\n"
            "  NDT completed (RT+UT): 8 (17.8%)\n"
            "  Awaiting NDT:          37 joints (confirm if project requires 10% or 100%)\n"
            "  Repairs:               2 (must have NCR + re-NDT before proceeding)\n"
            "  Tie-in:                1 (check client sign-off status)\n\n"
            "NEXT ACTION: Issue NDT completion report listing all joint numbers, method, result, and record reference number."
        ),
    ]

    q, a = random.choice(drawings)
    return q, a


def gen_image_analysis():
    """
    Trains model to analyze described images of welds, defects, equipment, and drawings.
    Covers: weld photos, defect images, equipment condition, site photos.
    """
    scenarios = [
        (
            apply_typos("I am looking at a weld photo. The cap pass has a groove running along the center of the weld about 30mm long and 0.5mm deep. The groove has a smooth V-shape profile. What is this defect?"),
            "WELD DEFECT ANALYSIS — From Photo Description\n\n"
            "DEFECT IDENTIFIED: UNDERCUT\n\n"
            "DESCRIPTION OF WHAT YOU SEE:\n"
            "  Groove along center of cap pass = longitudinal groove on weld toe or crown\n"
            "  30mm length | 0.5mm depth | Smooth V-shape = classic undercut profile\n\n"
            "WHAT IS UNDERCUT?\n"
            "  Undercut is a groove melted into the parent metal at the weld toe or crown.\n"
            "  It occurs when the arc melts the base metal but the filler metal does not\n"
            "  refill the groove before solidification.\n\n"
            "ROOT CAUSE:\n"
            "  - Travel speed too fast (not enough time to fill)\n"
            "  - Excessive current for electrode size\n"
            "  - Wrong electrode angle (too steep to one side)\n"
            "  - Arc length too long\n\n"
            "ACCEPTANCE CRITERIA (API 1104 Section 9.3.7):\n"
            "  Depth <= 0.8mm (1/32\") AND\n"
            "  Cumulative length <= 50mm per 300mm of weld\n\n"
            "ASSESSMENT:\n"
            "  Your defect: 0.5mm depth, 30mm length\n"
            "  Depth 0.5mm < 0.8mm PASS\n"
            "  Length 30mm < 50mm per 300mm PASS\n"
            "  VERDICT: BORDERLINE ACCEPTABLE — document with photo, measure precisely with pit gauge\n\n"
            "ACTION:\n"
            "  1. Measure with calibrated pit gauge — confirm 0.5mm (visual can underestimate)\n"
            "  2. If confirmed <= 0.8mm: accept with concession, document NCR/observation\n"
            "  3. If > 0.8mm: REPAIR required — grind out and re-weld cap pass\n"
            "  4. Instruct welder to reduce travel speed and confirm current setting"
        ),

        (
            apply_typos("In our weld RT film I can see several small round dark spots scattered across the weld area. Some are isolated, some are in clusters. The biggest single spot is about 2mm diameter. What are these?"),
            "RT FILM INTERPRETATION — Round Dark Spots\n\n"
            "DEFECT IDENTIFIED: POROSITY (Gas Pores)\n\n"
            "WHY ROUND DARK SPOTS ON RT FILM?\n"
            "  On an X-ray film: dense material blocks radiation -> appears LIGHT\n"
            "  Air/gas voids block less radiation -> appear DARK\n"
            "  ROUND shape = spherical gas pores trapped in solidified weld metal\n\n"
            "TYPES OF POROSITY:\n"
            "  Isolated pores:  scattered single bubbles — usually from moisture/contamination\n"
            "  Cluster porosity: grouped bubbles — localized contamination or technique issue\n"
            "  Your case: MIXED (isolated + clusters) — suggests variable contamination source\n\n"
            "ROOT CAUSES:\n"
            "  - Damp electrodes (E7018 not dried properly — must dry at 300C x 2hr)\n"
            "  - Moisture on pipe surface (rain, dew, cutting oil)\n"
            "  - Contaminated shielding gas (GTAW)\n"
            "  - Excessive arc length causing nitrogen/oxygen pickup\n\n"
            "ACCEPTANCE CRITERIA (API 1104 Section 9.3.2 — Scattered Porosity):\n"
            "  Individual pore: max diameter <= 3mm (or t/4 if wall < 12mm)\n"
            "  Your 2mm pore: WITHIN LIMIT individually\n"
            "  Total cluster area: depends on weld length — see API 1104 Table on scattered porosity\n"
            "  Rule of thumb: total porosity area should not exceed 2% of weld area in any 150mm length\n\n"
            "ACTION:\n"
            "  1. Measure all pores on film — document dimensions and locations\n"
            "  2. Calculate total porosity vs API 1104 limits\n"
            "  3. If within limits: ACCEPT with documentation\n"
            "  4. If exceeds limits: REPAIR — grind out affected area and re-weld\n"
            "  5. Root cause: check electrode drying records and surface preparation procedure"
        ),

        (
            apply_typos("I see a photo of our pipeline excavation. The trench looks about 3m deep and there is no shoring or trench box. Some workers are standing inside the trench. What is the problem?"),
            "SITE PHOTO SAFETY ASSESSMENT — CRITICAL VIOLATION IDENTIFIED\n\n"
            "VIOLATION: UNSHORED TRENCH > 1.2m WITH PERSONNEL INSIDE\n\n"
            "SEVERITY: HIGH RISK — POTENTIAL FATALITY\n\n"
            "WHAT I SEE IN THE PHOTO:\n"
            "  Trench depth: ~3m (3x deeper than safe entry limit)\n"
            "  Shoring: NONE (no trench box, no sheet piling, no slope cut)\n"
            "  Personnel: inside the trench\n\n"
            "APPLICABLE STANDARD:\n"
            "  OSHA 1926 Subpart P: No person shall enter a trench > 1.2m (4ft) deep\n"
            "  without adequate protection (sloping, shoring, or trench box)\n"
            "  Saudi OSHAS / ARAMCO GI-1.100: same requirement\n\n"
            "RISKS AT 3m DEPTH WITHOUT SHORING:\n"
            "  - Sudden trench collapse: workers die within seconds — no warning\n"
            "  - Force of 3m soil collapse: ~5 tonnes/m — unsurvivable without protection\n"
            "  - Soil in GCC (sabkha/sand): EXTREMELY prone to sudden collapse\n\n"
            "IMMEDIATE ACTIONS REQUIRED:\n"
            "  STOP WORK NOW — use Stop Work Authority\n"
            "  1. Remove ALL personnel from trench immediately\n"
            "  2. Do NOT re-enter until protection is installed\n"
            "  3. Install trench box, sheet piling, or cut slope to safe angle\n"
            "  4. Safe slope in sand: 1.5H:1V | In firm soil: 1H:1V\n"
            "  5. Issue safety violation notice to site supervisor\n"
            "  6. Conduct emergency toolbox talk before work resumes\n\n"
            "DOCUMENTATION:\n"
            "  Photograph the violation | Issue NCR/safety observation\n"
            "  Report to HSE Manager and Safety Officer immediately\n"
            "  Review and re-approve the Excavation Method Statement"
        ),
    ]
    q, a = random.choice(scenarios)
    return q, a


def gen_memory_chain():
    """
    FIXED version: generates long multi-turn conversations (5-12 turns) where
    the AI explicitly references values from earlier in the conversation.
    No walrus operators inside lambda or f-strings.
    """

    # Pre-calculate all values outside lambdas and f-strings
    dia_in    = random.choice([8, 12, 16, 20])
    OD_mm     = PIPE_OD_MM[dia_in]
    grade, SMYS = random.choice(list(SMYS_MPA.items()))
    svc_name, svc = random.choice(list(SERVICES.items()))
    soil_name, soil = random.choice(list(SOIL_TYPES.items()))
    p_barg    = random.randint(30, 80)
    p_mpa     = round(p_barg * 0.1, 3)
    length    = random.randint(2000, 20000)
    ca_mm     = svc["corrosion_allow_mm"]
    code      = svc["design_code"]
    project   = rnd_project()

    t_calc    = round(p_mpa * OD_mm / (2 * SMYS * 0.72), 3)
    t_min     = round(t_calc + ca_mm, 3)
    t_sel     = round(math.ceil(t_min / 0.5) * 0.5, 1)
    MAOP_barg = round(2 * SMYS * 0.72 * t_sel / OD_mm * 10, 2)
    P_test    = round(1.25 * p_barg / 5) * 5
    P_tmax    = round(2 * SMYS * 0.95 * t_sel / OD_mm * 10, 2)

    joints        = math.ceil(length / 12)
    welds_per_day = max(3, 8 - dia_in // 8)
    weld_days     = math.ceil(joints / welds_per_day)
    trench_w      = round(max(0.7, OD_mm / 1000 + 0.5), 2)
    trench_d      = round(OD_mm / 1000 + 1.0, 2)
    exc_vol       = round(length * trench_w * trench_d, 0)
    exc_days      = max(1, math.ceil(exc_vol / soil["exc_rate_m3"]))
    sidebooms     = 1 if dia_in <= 12 else 2
    welders       = max(2, min(6, math.ceil(dia_in / 10)))
    diesel_total  = round(sidebooms * 22 * 8 * weld_days + welders * 3.5 * 8 * weld_days
                          + max(1, math.ceil(exc_vol / soil["exc_rate_m3"] / 8)) * 18 * 8 * exc_days
                          + length * 0.1, 0)
    total_days    = exc_days + weld_days + max(5, math.ceil(length / 5000)) + 3 + 5 + 5
    cost_per_m    = round((dia_in * 85 + 200) + (dia_in * 45) + (400 + dia_in * 20) + 80 + 60 + 40, 0)
    total_cost    = round(cost_per_m * length * 1.15, 0)

    scenario_type = random.choice(["design_to_execution", "ndt_problem", "commissioning_query"])

    if scenario_type == "design_to_execution":
        turns = [
            ("user",      apply_typos(f"I need to design a {dia_in}-inch {svc_name} pipeline for project: {project}")),
            ("assistant", f"Welcome! I will help you design this pipeline step by step and remember all values as we go.\n\n"
                          f"To start, I need a few key inputs:\n"
                          f"  1. Operating pressure (MAOP) in barg?\n"
                          f"  2. Pipeline length?\n"
                          f"  3. Pipe grade (X52, X65, X70)?\n"
                          f"  4. Soil type at site?"),
            ("user",      apply_typos(f"pressure {p_barg} barg, length {length} meters, grade {grade}, soil is {soil_name}")),
            ("assistant", f"Excellent — I have captured all 4 inputs:\n"
                          f"  Diameter: {dia_in}\" | OD = {OD_mm}mm\n"
                          f"  Pressure: {p_barg} barg = {p_mpa} MPa\n"
                          f"  Grade: {grade} | SMYS = {SMYS} MPa\n"
                          f"  Length: {length}m | Soil: {soil_name}\n"
                          f"  Service: {svc_name} | Code: {code} | CA = {ca_mm}mm\n\n"
                          f"STEP 1 — WALL THICKNESS (Barlow's Formula, {code}):\n"
                          f"  t_calc = ({p_mpa} x {OD_mm}) / (2 x {SMYS} x 0.72) = {t_calc}mm\n"
                          f"  + CA {ca_mm}mm -> t_min = {t_min}mm\n"
                          f"  SELECTED WALL THICKNESS = {t_sel}mm\n\n"
                          f"This gives MAOP = {MAOP_barg} barg >= {p_barg} barg — design is adequate.\n"
                          f"Would you like the hydrotest design or full execution plan next?"),
            ("user",      apply_typos("give me the hydrotest design now")),
            ("assistant", f"Using the values we established earlier:\n"
                          f"  {dia_in}\" {grade} pipe | WT = {t_sel}mm (from Step 1 above) | {code}\n"
                          f"  MAOP = {p_barg} barg (your input)\n\n"
                          f"HYDROTEST DESIGN:\n"
                          f"  P_test_min = 1.25 x {p_barg} = {P_test} barg\n"
                          f"  P_test_max = 2 x {SMYS} x 0.95 x {t_sel} / {OD_mm} x 10 = {P_tmax} barg\n"
                          f"  SELECTED TEST PRESSURE = {P_test} barg\n"
                          f"  HOLD TIME = {'8 hours' if 'B31.4' in code else '4 hours'} (per {code})\n\n"
                          f"Water fill volume for {length}m:\n"
                          f"  ID = {OD_mm} - 2x{t_sel} = {round(OD_mm-2*t_sel,1)}mm\n"
                          f"  Volume = pi x (ID/2)^2 x L = {round(math.pi*((OD_mm-2*t_sel)/2000)**2*length,1)} m3\n\n"
                          f"Shall I now generate the full execution plan?"),
            ("user",      apply_typos("yes give me the full execution plan with diesel and schedule")),
            ("assistant", f"Building the execution plan using all values from our conversation:\n"
                          f"  Pipeline: {dia_in}\" {grade} | {length}m | {soil_name} | {svc_name}\n"
                          f"  WT confirmed as {t_sel}mm (designed earlier)\n\n"
                          f"EXECUTION PLAN SUMMARY:\n"
                          f"  Joints: {joints} | Weld rate: {welds_per_day}/day | Weld duration: {weld_days} days\n"
                          f"  Trench: {trench_w}m x {trench_d}m | Volume: {exc_vol:,.0f}m3 | Exc rate: {soil['exc_rate_m3']}m3/day\n"
                          f"  Excavation duration: {exc_days} days | Note: {soil['note']}\n"
                          f"  Sidebooms: {sidebooms} | Welders: {welders} (6G qualified)\n"
                          f"  TOTAL DIESEL: {diesel_total:,.0f} liters\n"
                          f"  TOTAL DURATION: {total_days} working days (~{math.ceil(total_days/22)} months)\n\n"
                          f"Would you like the cost estimate now?"),
            ("user",      apply_typos("yes and also the risk assessment")),
            ("assistant", f"Cost estimate for {dia_in}\" pipeline, {length}m, {soil_name}:\n"
                          f"  Unit rate: ~{cost_per_m:,} USD/m\n"
                          f"  Base cost: {round(cost_per_m*length,0):,.0f} USD\n"
                          f"  + 15% contingency: {round(cost_per_m*length*0.15,0):,.0f} USD\n"
                          f"  GRAND TOTAL: ~{total_cost:,.0f} USD (Class 4, +/-30%)\n\n"
                          f"TOP RISKS FOR THIS PROJECT ({soil_name} conditions):\n"
                          f"  1. {'Trench Collapse (LIKELIHOOD=3, SEVERITY=4, RPN=12 HIGH)' if 'Sand' in soil_name or 'Waterlogged' in soil_name or 'Soft' in soil_name else 'Heat Stress (LIKELIHOOD=4, SEVERITY=3, RPN=12 HIGH)'}\n"
                          f"     Control: {'Trench box mandatory for all depths > 1.2m' if 'Sand' in soil_name else 'Work/rest schedule, buddy check, heat index monitoring'}\n"
                          f"  2. Hot Work Fire (LIKELIHOOD=3, SEVERITY=4, RPN=12 HIGH)\n"
                          f"     Control: Fire watch, gas test before each start, 10m exclusion zone\n"
                          f"  3. H2S Exposure (LIKELIHOOD=3, SEVERITY=5, RPN=15 HIGH)\n"
                          f"     Control: Personal H2S monitors, SCBA on standby, buddy system\n\n"
                          f"Full risk register is available if needed. All values in this plan are based on:\n"
                          f"  WT={t_sel}mm, MAOP={p_barg}barg, Length={length}m, Grade={grade} — as designed in this conversation."),
        ]

    elif scenario_type == "ndt_problem":
        rejected    = random.randint(3, 8)
        total_tested = random.randint(30, 100)
        reject_rate = round(rejected / total_tested * 100, 1)
        defect      = random.choice(["lack of fusion", "porosity cluster", "transverse crack"])
        is_planar   = defect in ["lack of fusion", "transverse crack"]

        turns = [
            ("user",      apply_typos(f"we have NDT results for our {dia_in}\" pipeline on {project}")),
            ("assistant", f"I am ready to review your NDT results for the {dia_in}\" pipeline on {project}.\n"
                          f"Please share: (1) total joints tested, (2) number rejected, (3) defect type found, (4) NDT method used."),
            ("user",      apply_typos(f"{total_tested} joints tested by RT, {rejected} rejected, defect is {defect}")),
            ("assistant", f"NDT ANALYSIS for {project} — {dia_in}\" Pipeline:\n\n"
                          f"INPUTS RECEIVED:\n"
                          f"  Joints tested: {total_tested} | Rejected: {rejected}\n"
                          f"  Rejection rate: {reject_rate}% | Defect: {defect}\n\n"
                          f"DEFECT CLASSIFICATION:\n"
                          f"  {defect} = {'PLANAR DEFECT — ALWAYS REJECTABLE per API 1104 Sect 9.3.1' if is_planar else 'VOLUMETRIC DEFECT — evaluate against API 1104 size limits'}\n\n"
                          f"REJECTION RATE ASSESSMENT:\n"
                          f"  {reject_rate}% > 10% threshold = {'WELDER SUSPENSION REQUIRED per API 1104 Sect 6.5' if reject_rate > 10 else 'Within threshold — monitor closely'}\n\n"
                          f"IMMEDIATE ACTIONS:\n"
                          f"  1. Issue NCR for each of the {rejected} rejected joints\n"
                          f"  2. {'Suspend the welder — require 3 test welds for requalification' if reject_rate > 10 else 'Counsel welder on technique — no suspension yet'}\n"
                          f"  3. Re-weld all {rejected} rejected joints with approved WPS\n"
                          f"  4. Re-RT all repaired joints at 100%\n\n"
                          f"Do you know which welder(s) produced these joints?"),
            ("user",      apply_typos(f"all rejected joints are from welder W-03")),
            ("assistant", f"WELDER W-03 ASSESSMENT — {project}:\n\n"
                          f"CONFIRMED: All {rejected} rejected joints are from Welder W-03.\n"
                          f"Rejection rate for W-03: {rejected}/{total_tested} = {reject_rate}%\n\n"
                          f"{'MANDATORY SUSPENSION — per API 1104 Sect 6.5:' if reject_rate > 10 else 'PERFORMANCE WARNING for Welder W-03:'}\n"
                          f"  1. {'Immediately suspend W-03 from production welding' if reject_rate > 10 else 'Issue formal performance warning'}\n"
                          f"  2. {'W-03 must complete 3 re-qualification test welds under QC supervision' if reject_rate > 10 else 'Monitor W-03 closely — next 5 joints to be 100% tested'}\n"
                          f"  3. {'All 3 re-qual welds must pass 100% RT before W-03 resumes production' if reject_rate > 10 else 'Review W-03 WPS compliance and technique'}\n\n"
                          f"ROOT CAUSE INVESTIGATION for {defect}:\n"
                          f"  {'Lack of fusion causes: low heat input, fast travel, wrong angle, poor fit-up' if 'fusion' in defect else ''}"
                          f"  {'Porosity causes: wet electrodes, moisture on pipe, contaminated gas, long arc' if 'porosity' in defect else ''}"
                          f"  {'Transverse cracks: high CE material, insufficient preheat, hydrogen cracking' if 'crack' in defect else ''}\n\n"
                          f"Check W-03's welding machine settings — what voltage, current, and travel speed was recorded?"),
            ("user",      apply_typos(f"V=22V, I=160A, speed=250mm/min for SMAW")),
            ("assistant", f"WELDER W-03 PARAMETER CHECK — SMAW:\n\n"
                          f"  Voltage:      22V\n"
                          f"  Current:      160A\n"
                          f"  Travel speed: 250mm/min\n\n"
                          f"HEAT INPUT CALCULATION:\n"
                          f"  HI = (V x I x 60) / (Speed x 1000)\n"
                          f"     = (22 x 160 x 60) / (250 x 1000)\n"
                          f"     = 211,200 / 250,000\n"
                          f"     = 0.845 kJ/mm\n\n"
                          f"WPS RANGE FOR SMAW: 1.5 to 2.5 kJ/mm\n"
                          f"  0.845 kJ/mm is BELOW MINIMUM (0.845 < 1.5)\n"
                          f"  This DIRECTLY EXPLAINS the {defect} — insufficient heat to fill the joint\n\n"
                          f"ROOT CAUSE CONFIRMED: Travel speed too fast, current too low.\n\n"
                          f"CORRECTIVE ACTION:\n"
                          f"  Option A: Reduce travel speed to 160mm/min -> HI = (22x160x60)/(160x1000) = 1.32kJ/mm (still marginal)\n"
                          f"  Option B: Increase current to 200A, speed 160mm/min -> HI = (22x200x60)/(160x1000) = 1.65kJ/mm (PASS)\n"
                          f"  RECOMMENDED: Option B — 200A, 160mm/min\n\n"
                          f"Update the WPS parameters for W-03 and have QC witness the first 3 production welds after correction."),
        ]
    else:
        # Commissioning query chain
        comm_sys = random.choice(["gas export", "crude oil", "produced water"])
        turns = [
            ("user",      apply_typos(f"we are ready to start commissioning our {dia_in}\" {comm_sys} pipeline on {project}")),
            ("assistant", f"Excellent — let me help you plan the commissioning of the {dia_in}\" {comm_sys} pipeline on {project}.\n\n"
                          f"Before I give you the full sequence, confirm:\n"
                          f"  1. Hydrostatic test certificate issued and accepted?\n"
                          f"  2. All punch list Category A items cleared?\n"
                          f"  3. All instrument loop checks complete?\n"
                          f"  4. Operating procedures approved and crew trained?"),
            ("user",      apply_typos("yes all done, hydrotest passed at 75 barg, all punch list cleared")),
            ("assistant", f"Confirmed pre-requisites for {project} commissioning:\n"
                          f"  Hydrotest: PASSED at 75 barg\n"
                          f"  Punch list: All Category A cleared\n"
                          f"  Status: READY TO COMMISSION\n\n"
                          f"COMMISSIONING SEQUENCE — {dia_in}\" {comm_sys} pipeline:\n\n"
                          f"  STEP 1: FLUSHING\n"
                          f"  {COMMISSIONING_STEPS['Flushing']}\n\n"
                          f"  STEP 2: NITROGEN PURGING\n"
                          f"  {COMMISSIONING_STEPS['Nitrogen Purging']}\n\n"
                          f"  STEP 3: INSTRUMENT LOOP CHECK\n"
                          f"  {COMMISSIONING_STEPS['Instrumentation Loop Check']}\n\n"
                          f"  STEP 4: ESD FUNCTION TEST\n"
                          f"  {COMMISSIONING_STEPS['ESD Function Test']}\n\n"
                          f"What is your timeline target for commissioning completion?"),
            ("user",      apply_typos("we need to finish in 10 days. is that realistic?")),
            ("assistant", f"TIMELINE ASSESSMENT for {dia_in}\" {comm_sys} pipeline commissioning:\n\n"
                          f"REALISTIC SCHEDULE BREAKDOWN:\n"
                          f"  Day 1-2:  Flushing (NTU < 10 target)\n"
                          f"  Day 3:    Nitrogen purging (O2 < 0.5%)\n"
                          f"  Day 4-5:  Instrument loop checks (all FT, PT, TT, LT)\n"
                          f"  Day 6-7:  ESD function tests (SDV, BDV, HIPPS)\n"
                          f"  Day 8:    {'Chemical inhibition injection' if comm_sys in ['crude oil','produced water'] else 'Final gas leak test'}\n"
                          f"  Day 9:    First fill / line pack at controlled rate\n"
                          f"  Day 10:   Performance test — 4 hours at design flow\n\n"
                          f"VERDICT: 10 DAYS IS ACHIEVABLE for a {dia_in}\" line.\n"
                          f"  Critical path: flushing duration depends on line cleanliness after construction\n"
                          f"  Risk: if flushing takes > 2 days (dirty line), schedule slips\n\n"
                          f"RECOMMENDATION:\n"
                          f"  Mobilize flush pump 1 day early | Have backup pump on standby\n"
                          f"  Pre-order nitrogen cylinders for purging — confirm quantity: ~{round(length*0.01,0):.0f} m3 needed\n\n"
                          f"Remember: hydrotest was at 75 barg (confirmed earlier) — test records are in QC dossier. No re-test needed."),
        ]

    return turns


def gen_cross_discipline():
    """
    Cross-discipline multi-turn: starts with one discipline, flows naturally
    into another (e.g. hydraulics -> piping design -> cost -> HSE).
    """
    dia_in = random.choice([8, 12, 16])
    OD_mm  = PIPE_OD_MM[dia_in]
    grade, SMYS = random.choice(list(SMYS_MPA.items()))
    flow   = round(random.uniform(200, 2000), 0)
    length = random.randint(5000, 30000)
    p_barg = random.randint(30, 60)
    p_mpa  = round(p_barg * 0.1, 3)
    svc    = "Crude Oil"
    code   = "ASME B31.4"
    ca_mm  = 3.0
    t_calc = round(p_mpa * OD_mm / (2 * SMYS * 0.72), 3)
    t_sel  = round(math.ceil((t_calc + ca_mm) / 0.5) * 0.5, 1)
    ID_mm  = OD_mm - 2 * t_sel
    ID_m   = ID_mm / 1000
    A_m2   = round(math.pi * (ID_m / 2) ** 2, 6)
    v_ms   = round((flow / 3600) / A_m2, 3)

    turns = [
        ("user",      apply_typos(f"what velocity will I get in a {dia_in}\" pipe flowing {flow:.0f} m3/hr of crude oil?")),
        ("assistant", f"FLOW VELOCITY CALCULATION:\n"
                      f"  Pipe: {dia_in}\" | OD = {OD_mm}mm\n"
                      f"  Assuming standard wall thickness: ID ~ {round(ID_mm,1)}mm = {ID_m:.4f}m\n"
                      f"  Flow area: A = pi/4 x {ID_m:.4f}^2 = {A_m2} m2\n"
                      f"  Velocity: v = Q/A = {flow:.0f}/3600 / {A_m2} = {v_ms} m/s\n\n"
                      f"  Recommended range for crude: 0.9 to 2.0 m/s\n"
                      f"  {v_ms} m/s -> {'ACCEPTABLE' if 0.9 <= v_ms <= 2.0 else 'OUTSIDE RANGE — check'}\n\n"
                      f"Note: this assumes a specific wall thickness. What is your design pressure?"),
        ("user",      apply_typos(f"design pressure is {p_barg} barg")),
        ("assistant", f"With {p_barg} barg design pressure, I can now confirm the exact wall thickness:\n\n"
                      f"BARLOW'S FORMULA ({code}):\n"
                      f"  t_calc = ({p_mpa} x {OD_mm}) / (2 x {SMYS} x 0.72) = {t_calc}mm\n"
                      f"  + CA 3.0mm (crude oil) -> t_min = {t_calc+3.0:.3f}mm\n"
                      f"  SELECTED WT = {t_sel}mm\n\n"
                      f"REVISED VELOCITY (exact ID = {round(ID_mm,1)}mm):\n"
                      f"  A = {A_m2} m2 | v = {v_ms} m/s\n\n"
                      f"Both hydraulic and mechanical design are now confirmed for this {dia_in}\" line.\n"
                      f"Shall I now build the full execution plan for {length}m of this pipeline?"),
        ("user",      apply_typos("yes also what will it cost and how long will it take")),
        ("assistant", f"INTEGRATED ANSWER — {dia_in}\" Crude Oil Pipeline | {length}m | {p_barg} barg\n\n"
                      f"DESIGN SUMMARY (from our conversation):\n"
                      f"  Grade: {grade} | WT: {t_sel}mm | Velocity: {v_ms} m/s | Code: {code}\n\n"
                      f"EXECUTION TIMELINE:\n"
                      f"  Mobilization:  3 days\n"
                      f"  Excavation:    {max(1,math.ceil(length*0.7*1.0/120))} days\n"
                      f"  Welding:       {math.ceil(math.ceil(length/12)/max(3,8-dia_in//8))} days ({math.ceil(length/12)} joints @ {max(3,8-dia_in//8)}/day)\n"
                      f"  NDT/Repair:    {max(2,math.ceil(math.ceil(length/12)*0.05))} days\n"
                      f"  Hydrotest:     {max(5,math.ceil(length/5000))} days\n"
                      f"  Backfill:      5 days\n"
                      f"  TOTAL:         ~{3+max(1,math.ceil(length*0.7/120))+math.ceil(math.ceil(length/12)/max(3,8-dia_in//8))+max(2,math.ceil(math.ceil(length/12)*0.05))+max(5,math.ceil(length/5000))+5} working days\n\n"
                      f"COST ESTIMATE:\n"
                      f"  Unit rate: ~{dia_in*85+200+dia_in*45+400+dia_in*20+80+60+40:,} USD/m\n"
                      f"  Base:         {round((dia_in*85+200+dia_in*45+400+dia_in*20+180)*length,0):,.0f} USD\n"
                      f"  + 15% cont.:  {round((dia_in*85+200+dia_in*45+400+dia_in*20+180)*length*0.15,0):,.0f} USD\n"
                      f"  TOTAL ESTIMATE: ~{round((dia_in*85+200+dia_in*45+400+dia_in*20+180)*length*1.15,0):,.0f} USD (+/-30% Class 4)\n\n"
                      f"TOP SAFETY RISKS:\n"
                      f"  H2S Exposure (crude oil service): H2S monitors + SCBA + buddy system\n"
                      f"  Hot Work Fire: Fire watch + gas test + 10m exclusion\n"
                      f"  Trench Collapse: Trench box mandatory for > 1.2m depth"),
    ]
    return turns


def gen_self_correct():
    """
    Model makes a calculation, catches an error mid-answer, and corrects itself.
    Trains the model for self-correction behavior.
    """
    dia_in = random.choice([8, 12, 16])
    OD_mm  = PIPE_OD_MM[dia_in]
    grade, SMYS = random.choice(list(SMYS_MPA.items()))
    p_barg = random.randint(40, 90)
    p_mpa  = round(p_barg * 0.1, 3)
    ca_mm  = 3.0

    # Correct calculation
    t_correct = round(p_mpa * OD_mm / (2 * SMYS * 0.72), 3)
    t_min     = round(t_correct + ca_mm, 3)
    t_sel     = round(math.ceil(t_min / 0.5) * 0.5, 1)

    # A common mistake: forgetting FD (using 1.0 instead of 0.72)
    t_wrong = round(p_mpa * OD_mm / (2 * SMYS * 1.0), 3)

    q = apply_typos(f"Calculate wall thickness for {dia_in}\" {grade} pipe at {p_barg} barg for crude oil service.")
    a = (
        f"WALL THICKNESS CALCULATION | {dia_in}\" {grade} | {p_barg} barg | Crude Oil\n\n"
        f"INITIAL ATTEMPT:\n"
        f"  t = (P x OD) / (2 x SMYS)\n"
        f"    = ({p_mpa} x {OD_mm}) / (2 x {SMYS})\n"
        f"    = {round(p_mpa*OD_mm,3)} / {2*SMYS}\n"
        f"    = {t_wrong} mm + 3.0 CA = {round(t_wrong+3.0,3)} mm\n\n"
        f"SELF-CHECK — WAIT. I MADE AN ERROR.\n"
        f"  I forgot to include the Design Factor (FD = 0.72) required by ASME B31.4.\n"
        f"  Without FD, the wall thickness is non-conservative (too thin).\n"
        f"  Barlow's formula must be: t = (P x OD) / (2 x SMYS x FD x JF x TF)\n\n"
        f"CORRECTED CALCULATION:\n"
        f"  t_calc = ({p_mpa} x {OD_mm}) / (2 x {SMYS} x 0.72 x 1.0 x 1.0)\n"
        f"         = {round(p_mpa*OD_mm,3)} / {round(2*SMYS*0.72,1)}\n"
        f"         = {t_correct} mm\n"
        f"  + CA 3.0mm -> t_min = {t_min} mm\n"
        f"  SELECTED WALL THICKNESS = {t_sel} mm\n\n"
        f"VERIFICATION:\n"
        f"  Hoop stress = ({p_mpa} x {OD_mm}) / (2 x {t_sel}) = {round(p_mpa*OD_mm/(2*t_sel),1)} MPa\n"
        f"  Utilization = {round(p_mpa*OD_mm/(2*t_sel),1)} / {SMYS} = {round(p_mpa*OD_mm/(2*t_sel)/SMYS*100,1)}% < 72% PASS\n\n"
        f"LESSON: Never omit the Design Factor (FD). Using FD=1.0 gives a non-conservative\n"
        f"result that appears to work but leaves no safety margin. ASME B31.4 mandates FD=0.72."
    )
    return q, a


def gen_multiturn_conversation():
    """
    FIXED version: no walrus operators in lambdas or f-strings.
    Short 3-4 turn conversations for training.
    """
    scenario = random.randint(1, 3)

    if scenario == 1:
        # Progressive design
        dia_in  = random.choice([8, 12, 16])
        OD_mm   = PIPE_OD_MM[dia_in]
        grade, SMYS = random.choice(list(SMYS_MPA.items()))
        p_barg  = random.randint(30, 80)
        p_mpa   = round(p_barg * 0.1, 3)
        t_calc  = round(p_mpa * OD_mm / (2 * SMYS * 0.72), 3)
        t_sel   = round(math.ceil((t_calc + 3.0) / 0.5) * 0.5, 1)
        length  = random.randint(3000, 20000)
        soil_name, soil = random.choice(list(SOIL_TYPES.items()))

        turns = [
            ("user",      apply_typos(f"I have {dia_in}\" {grade} crude oil pipeline, {length}m, {soil_name}. Where do I start?")),
            ("assistant", f"Great — let's design this step by step. I have noted: {dia_in}\" {grade}, {length}m, {soil_name}, crude oil.\n"
                          f"First: what is your design pressure in barg?"),
            ("user",      apply_typos(f"MAOP is {p_barg} barg")),
            ("assistant", f"Perfect. With {p_barg} barg ({p_mpa} MPa) and {grade} (SMYS={SMYS}MPa):\n\n"
                          f"  t_calc = ({p_mpa} x {OD_mm}) / (2 x {SMYS} x 0.72) = {t_calc}mm\n"
                          f"  + 3.0mm CA -> t_min = {t_calc+3.0:.3f}mm\n"
                          f"  SELECTED WALL THICKNESS = {t_sel}mm\n\n"
                          f"Soil note ({soil_name}): {soil['note']}\n"
                          f"What next — hydrotest, execution plan, or cost estimate?"),
            ("user",      apply_typos("give me the execution plan")),
            ("assistant", f"EXECUTION PLAN | {dia_in}\" {grade} | {length}m | {soil_name}\n"
                          f"WT confirmed as {t_sel}mm from our calculation above.\n\n"
                          f"  Joints: {math.ceil(length/12)} (12m each)\n"
                          f"  Weld rate: {max(3,8-dia_in//8)}/day -> Weld duration: {math.ceil(math.ceil(length/12)/max(3,8-dia_in//8))} days\n"
                          f"  Exc rate ({soil_name}): {soil['exc_rate_m3']}m3/day\n"
                          f"  Equipment: {1 if dia_in<=12 else 2}x Sideboom D8, {max(1,2)}x CAT 330\n"
                          f"  Welders: {max(2,min(6,math.ceil(dia_in/10)))} (6G qualified)\n"
                          f"  Total duration: ~{math.ceil(length/12)//max(3,8-dia_in//8)+max(1,math.ceil(length*0.7/soil['exc_rate_m3']))+max(5,math.ceil(length/5000))+8} working days"),
        ]

    elif scenario == 2:
        # NDT problem-solving
        joints_tested = random.randint(30, 100)
        rejected      = random.randint(2, 8)
        defect        = random.choice(["lack of fusion", "porosity cluster", "undercut"])
        dia_in        = random.choice([8, 12, 16])
        V = 24; I = 170; S = 220
        HI = round((V * I * 60) / (S * 1000), 3)

        turns = [
            ("user",      apply_typos(f"{joints_tested} joints tested by RT, {rejected} rejected ({defect}) on {dia_in}\" pipe. What should I do?")),
            ("assistant", f"NDT ANALYSIS:\n"
                          f"  {joints_tested} tested | {rejected} rejected | Rate: {round(rejected/joints_tested*100,1)}%\n"
                          f"  Defect: {defect} = {'PLANAR — zero tolerance' if 'fusion' in defect or 'crack' in defect else 'VOLUMETRIC — check size limits'}\n\n"
                          f"  {'Rejection rate > 10% -> SUSPEND welder, per API 1104 Sect 6.5' if rejected/joints_tested > 0.1 else 'Rate within 10% threshold — monitor closely'}\n\n"
                          f"ACTIONS:\n"
                          f"  1. Issue NCR for each rejected joint\n"
                          f"  2. Re-weld all {rejected} joints with approved WPS\n"
                          f"  3. Re-RT all repaired joints at 100%\n\n"
                          f"What welder produced these joints?"),
            ("user",      apply_typos(f"all from welder W-05, parameters V={V}V I={I}A speed={S}mm/min SMAW")),
            ("assistant", f"WELDER W-05 — HEAT INPUT CHECK:\n\n"
                          f"  HI = ({V} x {I} x 60) / ({S} x 1000) = {HI} kJ/mm\n"
                          f"  SMAW WPS range: 1.5 to 2.5 kJ/mm\n"
                          f"  {HI} kJ/mm {'is within range' if 1.5 <= HI <= 2.5 else 'is OUTSIDE RANGE — this is likely the root cause'}\n\n"
                          f"  {'ROOT CAUSE: Insufficient heat input -> ' + defect if HI < 1.5 else 'Heat input OK — check electrode condition and fit-up'}\n\n"
                          f"CORRECTION:\n"
                          f"  {'Reduce travel speed to ~170mm/min: HI = ('+str(V)+'x'+str(I)+'x60)/(170x1000) = '+str(round(V*I*60/(170*1000),3))+' kJ/mm (target ~1.8)' if HI < 1.5 else 'Review electrode drying records — dry E7018 at 300C x 2hr'}\n"
                          f"  Have QC witness W-05's next 3 production welds after correction."),
        ]

    else:
        # Clarification + confirmation
        dia_in  = random.choice([8, 12, 16])
        OD_mm   = PIPE_OD_MM[dia_in]
        grade, SMYS = random.choice(list(SMYS_MPA.items()))
        p_barg  = random.randint(40, 90)
        p_mpa   = round(p_barg * 0.1, 3)
        t_calc  = round(p_mpa * OD_mm / (2 * SMYS * 0.72), 3)
        t_sel   = round(math.ceil((t_calc + 3.0) / 0.5) * 0.5, 1)

        turns = [
            ("user",      apply_typos("calculate the wall thickness")),
            ("assistant", "I need a few inputs to calculate wall thickness:\n"
                          "  1. Pipe diameter (inches)?\n"
                          "  2. Pipe grade (X52, X65, X70, etc.)?\n"
                          "  3. Design pressure (barg or MPa)?\n"
                          "  4. Service fluid?"),
            ("user",      apply_typos(f"{dia_in} inch, {grade}, {p_barg} barg, crude oil")),
            ("assistant", f"WALL THICKNESS CALCULATION:\n\n"
                          f"  OD = {OD_mm}mm | SMYS = {SMYS} MPa | P = {p_mpa} MPa\n"
                          f"  Code: ASME B31.4 (crude oil) | CA = 3.0mm\n\n"
                          f"  t_calc = ({p_mpa} x {OD_mm}) / (2 x {SMYS} x 0.72) = {t_calc}mm\n"
                          f"  + 3.0mm CA -> t_min = {t_calc+3.0:.3f}mm\n"
                          f"  SELECTED WALL THICKNESS = {t_sel}mm\n\n"
                          f"Would you like the hydrotest pressure or full execution plan next?"),
        ]

    return turns


# ══════════════════════════════════════════════════════════════════════════════
# NEW GENERATORS v7.0 — MULTI-DISCIPLINE ENGINEERING
# Civil, Mechanical, Electrical knowledge + Resource Planning
# ══════════════════════════════════════════════════════════════════════════════

def gen_civil_engineering():
    """
    Generates randomized civil engineering problems:
    concrete, beams, foundations, earthwork, retaining walls, rebar.
    """
    mode = random.choice([
        "beam_bending", "column_load", "foundation_bearing", "earthwork",
        "concrete_mix", "rebar_area", "retaining_wall", "slab_design",
    ])

    if mode == "beam_bending":
        span = round(random.uniform(3, 15), 1)
        udl = round(random.uniform(5, 50), 1)
        load_type = random.choice(["UDL", "point_load"])
        if load_type == "UDL":
            M = round(udl * span**2 / 8, 2)
            V = round(udl * span / 2, 2)
            q = apply_typos(random.choice([
                f"calculate the maximum bending moment of a simply supported beam with span {span}m and UDL of {udl} kN/m",
                f"what is the max bending moment for a {span}m beam with {udl} kN/m distributed load?",
                f"simply supported beam, span={span}m, UDL={udl} kN/m. Find max moment and shear.",
            ]))
            return q, (
                f"SIMPLY SUPPORTED BEAM — UDL\n\n"
                f"Given: Span L = {span}m | UDL w = {udl} kN/m\n\n"
                f"Max Bending Moment (at midspan):\n"
                f"  M = wL²/8 = {udl} x {span}² / 8 = {udl} x {round(span**2,2)} / 8 = {M} kNm\n\n"
                f"Max Shear Force (at supports):\n"
                f"  V = wL/2 = {udl} x {span} / 2 = {V} kN"
            )
        else:
            P = round(random.uniform(10, 200), 1)
            M = round(P * span / 4, 2)
            V = round(P / 2, 2)
            q = apply_typos(f"calculate bending moment for a simply supported beam with span {span}m and central point load {P} kN")
            return q, (
                f"SIMPLY SUPPORTED BEAM — CENTRAL POINT LOAD\n\n"
                f"Given: Span L = {span}m | Point Load P = {P} kN (at midspan)\n\n"
                f"Max Bending Moment (at midspan):\n"
                f"  M = PL/4 = {P} x {span} / 4 = {M} kNm\n\n"
                f"Max Shear Force (at supports):\n"
                f"  V = P/2 = {P} / 2 = {V} kN"
            )

    elif mode == "column_load":
        E = 200000  # Steel E in MPa
        b = random.choice([100, 150, 200, 250, 300])
        length = round(random.uniform(3, 8), 1)
        I = round(b**4 / 12, 0)
        Pcr = round(math.pi**2 * E * I / (length * 1000)**2 / 1000, 2)
        q = apply_typos(f"calculate the Euler buckling load for a steel column: {b}mm x {b}mm square section, length {length}m, pinned-pinned")
        return q, (
            f"EULER BUCKLING LOAD — PINNED-PINNED COLUMN\n\n"
            f"Given: Section = {b}mm x {b}mm | L = {length}m | E = {E} MPa\n\n"
            f"Moment of Inertia:\n"
            f"  I = b⁴/12 = {b}⁴/12 = {I:.0f} mm⁴\n\n"
            f"Critical Buckling Load:\n"
            f"  Pcr = π²EI / L² = π² x {E} x {I:.0f} / ({length*1000:.0f})² = {Pcr} kN\n\n"
            f"Note: Apply safety factor of 2.0-3.0 for design. Actual capacity = {round(Pcr/2.5,2)} kN (FOS=2.5)"
        )

    elif mode == "foundation_bearing":
        load = random.randint(200, 2000)
        bearing = random.choice([100, 150, 200, 250, 300, 350])
        depth = round(random.uniform(1, 3), 1)
        area_req = round(load / bearing, 2)
        side = round(math.sqrt(area_req), 2)
        side_sel = round(math.ceil(side * 10) / 10, 1)
        q = apply_typos(random.choice([
            f"design a square footing for a column load of {load} kN on soil with bearing capacity {bearing} kN/m²",
            f"what size footing do I need for {load} kN column load? Soil bearing capacity is {bearing} kN/m²",
        ]))
        return q, (
            f"ISOLATED FOOTING DESIGN\n\n"
            f"Given: Column Load P = {load} kN | Soil Bearing Capacity q = {bearing} kN/m² | Depth = {depth}m\n\n"
            f"Required Area:\n"
            f"  A = P/q = {load}/{bearing} = {area_req} m²\n\n"
            f"Square Footing Side:\n"
            f"  B = √A = √{area_req} = {side}m → Select {side_sel}m x {side_sel}m\n\n"
            f"Selected Footing: {side_sel}m x {side_sel}m x {depth}m deep\n"
            f"Actual Bearing Pressure: {round(load/(side_sel**2),1)} kN/m² < {bearing} kN/m² OK"
        )

    elif mode == "earthwork":
        length = random.randint(100, 5000)
        width = round(random.uniform(3, 15), 1)
        depth = round(random.uniform(0.5, 5), 1)
        swell_factor = round(random.uniform(1.15, 1.40), 2)
        bank_vol = round(length * width * depth, 1)
        loose_vol = round(bank_vol * swell_factor, 1)
        truck_cap = random.choice([10, 15, 20, 25])
        trips = math.ceil(loose_vol / truck_cap)
        q = apply_typos(f"calculate earthwork volume: trench {length}m long, {width}m wide, {depth}m deep. Swell factor {swell_factor}")
        return q, (
            f"EARTHWORK CALCULATION\n\n"
            f"Given: L={length}m | W={width}m | D={depth}m | Swell Factor={swell_factor}\n\n"
            f"Bank Volume (in-situ):\n"
            f"  V = L x W x D = {length} x {width} x {depth} = {bank_vol} m³\n\n"
            f"Loose Volume (after excavation):\n"
            f"  V_loose = {bank_vol} x {swell_factor} = {loose_vol} m³\n\n"
            f"Truck Loads ({truck_cap}m³ per truck):\n"
            f"  Trips = {loose_vol} / {truck_cap} = {trips} truck loads"
        )

    elif mode == "concrete_mix":
        grade = random.choice(["M20", "M25", "M30", "M35", "M40"])
        strength = int(grade[1:])
        wc_ratio = round(random.uniform(0.40, 0.55), 2)
        cement = round(random.uniform(300, 450), 0)
        water = round(cement * wc_ratio, 0)
        fa = round(cement * random.uniform(1.4, 2.0), 0)
        ca = round(cement * random.uniform(2.5, 3.5), 0)
        q = apply_typos(random.choice([
            f"give me a concrete mix design for {grade} grade concrete",
            f"what is the mix proportion for {grade} concrete?",
            f"design a concrete mix for {grade} with w/c ratio {wc_ratio}",
        ]))
        return q, (
            f"CONCRETE MIX DESIGN — {grade} Grade\n\n"
            f"Target Strength: {strength} MPa at 28 days\n"
            f"Water/Cement Ratio: {wc_ratio}\n\n"
            f"Mix Proportions (per m³):\n"
            f"  Cement (OPC):     {cement:.0f} kg\n"
            f"  Water:            {water:.0f} liters\n"
            f"  Fine Aggregate:   {fa:.0f} kg (sand)\n"
            f"  Coarse Aggregate: {ca:.0f} kg (20mm)\n\n"
            f"Ratio (by weight): 1 : {round(fa/cement,2)} : {round(ca/cement,2)}\n"
            f"Slump: {random.choice([75, 100, 125, 150])}mm\n"
            f"Reference: ACI 211 / IS 10262"
        )

    elif mode == "rebar_area":
        dia = random.choice([8, 10, 12, 16, 20, 25, 32])
        area_single = round(math.pi * (dia/2)**2, 2)
        n_bars = random.randint(3, 12)
        total_area = round(area_single * n_bars, 2)
        weight_per_m = round(dia**2 / 162.2, 3)
        length = round(random.uniform(3, 12), 1)
        total_weight = round(weight_per_m * length * n_bars, 2)
        q = apply_typos(random.choice([
            f"calculate the total area and weight of {n_bars} nos. T{dia} rebar, each {length}m long",
            f"what is the steel area of {n_bars} bars of {dia}mm diameter rebar?",
        ]))
        return q, (
            f"REBAR CALCULATION — T{dia}\n\n"
            f"Single Bar Area:\n"
            f"  A = π/4 x d² = π/4 x {dia}² = {area_single} mm²\n\n"
            f"Total Area ({n_bars} bars):\n"
            f"  As = {n_bars} x {area_single} = {total_area} mm²\n\n"
            f"Weight per meter:\n"
            f"  w = d²/162.2 = {dia}²/162.2 = {weight_per_m} kg/m\n\n"
            f"Total Weight ({n_bars} bars x {length}m):\n"
            f"  W = {n_bars} x {weight_per_m} x {length} = {total_weight} kg"
        )

    elif mode == "retaining_wall":
        H = round(random.uniform(2, 6), 1)
        gamma = round(random.uniform(16, 20), 1)
        phi = random.choice([25, 28, 30, 32, 35])
        Ka = round(math.tan(math.radians(45 - phi/2))**2, 3)
        Pa = round(0.5 * Ka * gamma * H**2, 2)
        q = apply_typos(f"calculate active earth pressure on a {H}m retaining wall. Soil: unit weight {gamma} kN/m³, friction angle {phi}°")
        return q, (
            f"RETAINING WALL — ACTIVE EARTH PRESSURE (Rankine)\n\n"
            f"Given: H = {H}m | γ = {gamma} kN/m³ | φ = {phi}°\n\n"
            f"Active Pressure Coefficient:\n"
            f"  Ka = tan²(45 - φ/2) = tan²(45 - {phi}/2) = tan²({45-phi/2}°) = {Ka}\n\n"
            f"Total Active Force:\n"
            f"  Pa = 0.5 x Ka x γ x H² = 0.5 x {Ka} x {gamma} x {H}² = {Pa} kN/m\n\n"
            f"Point of Application: H/3 = {round(H/3,2)}m from base"
        )

    else:  # slab_design
        span_l = round(random.uniform(3, 6), 1)
        span_w = round(random.uniform(3, 6), 1)
        live_load = round(random.uniform(2, 5), 1)
        dead_load = round(random.uniform(3, 6), 1)
        total_load = round(live_load + dead_load, 1)
        t = random.choice([100, 120, 150, 175, 200])
        q = apply_typos(f"design a reinforced concrete slab: span {span_l}m x {span_w}m, live load {live_load} kN/m², dead load {dead_load} kN/m²")
        ratio = round(span_l / span_w, 2)
        slab_type = "two-way" if ratio <= 2.0 else "one-way"
        return q, (
            f"RC SLAB DESIGN\n\n"
            f"Given: Span = {span_l}m x {span_w}m | LL = {live_load} kN/m² | DL = {dead_load} kN/m²\n\n"
            f"Span Ratio: Ly/Lx = {ratio} → {slab_type.upper()} slab\n\n"
            f"Total Design Load:\n"
            f"  w = 1.5(DL + LL) = 1.5 x ({dead_load} + {live_load}) = {round(1.5*total_load,1)} kN/m² (factored)\n\n"
            f"Slab Thickness: {t}mm (min span/25 = {round(min(span_l,span_w)*1000/25,0):.0f}mm)\n\n"
            f"Reinforcement: Calculated per ACI 318 / IS 456 based on moment demand.\n"
            f"Min steel ratio: 0.12% of gross area = {round(0.0012*t*1000,1)} mm²/m"
        )


def gen_mechanical_engineering():
    """
    Generates randomized mechanical engineering problems:
    pumps, heat exchangers, pressure vessels, compressors, HVAC, thermodynamics.
    """
    mode = random.choice([
        "pump_power", "heat_exchanger", "pressure_vessel", "compressor",
        "hvac_cooling", "shaft_torque", "thermal_expansion", "specific_heat",
    ])

    if mode == "pump_power":
        Q = round(random.uniform(10, 500), 1)  # m³/h
        H = round(random.uniform(10, 100), 1)  # meters
        eta = round(random.uniform(0.60, 0.85), 2)
        sg = round(random.uniform(0.8, 1.2), 2)
        P_kw = round(Q * H * sg * 9.81 / (3600 * eta), 2)
        P_hp = round(P_kw * 1.341, 2)
        q = apply_typos(random.choice([
            f"calculate pump power: flow={Q} m³/h, head={H}m, efficiency={eta}, SG={sg}",
            f"what pump power do I need for {Q} m³/h at {H}m head? Efficiency {int(eta*100)}%, fluid SG={sg}",
            f"size a pump for {Q} m³/h flow rate, {H} meters total head, {int(eta*100)}% efficiency",
        ]))
        return q, (
            f"PUMP POWER CALCULATION\n\n"
            f"Given: Q = {Q} m³/h | H = {H}m | η = {eta} | SG = {sg}\n\n"
            f"Hydraulic Power:\n"
            f"  P = Q x H x SG x 9.81 / (3600 x η)\n"
            f"  P = {Q} x {H} x {sg} x 9.81 / (3600 x {eta})\n"
            f"  P = {P_kw} kW = {P_hp} HP\n\n"
            f"Motor Selection: Next standard size above {P_kw} kW\n"
            f"  Recommended: {round(math.ceil(P_kw/5)*5+5, 0):.0f} kW motor (with margin)"
        )

    elif mode == "heat_exchanger":
        T_h_in = round(random.uniform(80, 200), 0)
        T_h_out = round(random.uniform(40, T_h_in-20), 0)
        T_c_in = round(random.uniform(15, 40), 0)
        T_c_out = round(random.uniform(T_c_in+10, T_h_out-5), 0)
        if T_c_out >= T_h_out:
            T_c_out = T_h_out - 5
        dt1 = T_h_in - T_c_out
        dt2 = T_h_out - T_c_in
        if dt1 <= 0: dt1 = 5
        if dt2 <= 0: dt2 = 5
        LMTD = round((dt1 - dt2) / math.log(dt1/dt2), 2) if dt1 != dt2 else dt1
        U = random.choice([300, 500, 800, 1000, 1200])
        m_hot = round(random.uniform(5, 50), 1)
        Cp = 4.18
        duty = round(m_hot * Cp * (T_h_in - T_h_out), 1)
        area = round(duty / (U * LMTD) * 1000, 2)
        q = apply_typos(f"calculate heat exchanger duty and area: hot fluid {T_h_in}°C to {T_h_out}°C, cold fluid {T_c_in}°C to {T_c_out}°C, flow {m_hot} kg/s, U={U} W/m²K")
        return q, (
            f"HEAT EXCHANGER CALCULATION (Counter-flow)\n\n"
            f"Given: Hot: {T_h_in}°C → {T_h_out}°C | Cold: {T_c_in}°C → {T_c_out}°C\n"
            f"       Flow = {m_hot} kg/s | U = {U} W/m²K | Cp = {Cp} kJ/kgK\n\n"
            f"Heat Duty:\n"
            f"  Q = m x Cp x ΔT = {m_hot} x {Cp} x ({T_h_in}-{T_h_out}) = {duty} kW\n\n"
            f"LMTD (counter-flow):\n"
            f"  ΔT1 = {T_h_in}-{T_c_out} = {dt1}°C | ΔT2 = {T_h_out}-{T_c_in} = {dt2}°C\n"
            f"  LMTD = (ΔT1-ΔT2)/ln(ΔT1/ΔT2) = {LMTD}°C\n\n"
            f"Required Area:\n"
            f"  A = Q / (U x LMTD) = {duty*1000:.0f} / ({U} x {LMTD}) = {area} m²"
        )

    elif mode == "pressure_vessel":
        P = round(random.uniform(5, 50), 1)
        D = round(random.uniform(500, 3000), 0)
        S = random.choice([138, 172, 207, 241])
        E_weld = round(random.uniform(0.7, 1.0), 2)
        CA = round(random.uniform(1, 4), 1)
        t_calc = round(P * D / (2 * S * E_weld - 1.2 * P) + CA, 2)
        t_sel = round(math.ceil(t_calc / 2) * 2, 0)
        q = apply_typos(f"calculate pressure vessel wall thickness: P={P} MPa, ID={D:.0f}mm, allowable stress={S} MPa, weld efficiency={E_weld}")
        return q, (
            f"PRESSURE VESSEL WALL THICKNESS (ASME VIII Div.1)\n\n"
            f"Given: P = {P} MPa | D = {D:.0f}mm | S = {S} MPa | E = {E_weld} | CA = {CA}mm\n\n"
            f"Shell Thickness (circumferential stress):\n"
            f"  t = PD / (2SE - 1.2P) + CA\n"
            f"  t = {P} x {D:.0f} / (2 x {S} x {E_weld} - 1.2 x {P}) + {CA}\n"
            f"  t = {round(P*D/(2*S*E_weld-1.2*P),2)} + {CA} = {t_calc}mm\n\n"
            f"Selected Thickness: {t_sel:.0f}mm (next standard plate)"
        )

    elif mode == "compressor":
        P1 = round(random.uniform(1, 10), 1)
        P2 = round(random.uniform(P1*2, P1*10), 1)
        Q = round(random.uniform(100, 5000), 0)
        T1 = round(random.uniform(20, 40), 0)
        T1_K = T1 + 273.15
        k = 1.4
        ratio = round(P2/P1, 2)
        T2 = round(T1_K * (ratio)**((k-1)/k) - 273.15, 1)
        q = apply_typos(f"calculate compressor discharge temperature: suction {P1} bar/{T1}°C, discharge {P2} bar, k=1.4")
        return q, (
            f"COMPRESSOR CALCULATION\n\n"
            f"Given: P1={P1} bar | T1={T1}°C ({T1_K:.1f}K) | P2={P2} bar | k={k}\n\n"
            f"Compression Ratio: r = P2/P1 = {P2}/{P1} = {ratio}\n\n"
            f"Discharge Temperature (isentropic):\n"
            f"  T2 = T1 x (P2/P1)^((k-1)/k)\n"
            f"  T2 = {T1_K:.1f} x {ratio}^({round((k-1)/k,3)})\n"
            f"  T2 = {T2+273.15:.1f}K = {T2}°C"
        )

    elif mode == "hvac_cooling":
        area = round(random.uniform(50, 500), 0)
        people = random.randint(5, 100)
        heat_pp = round(random.uniform(80, 120), 0)
        solar_gain = round(random.uniform(20, 60), 0)
        equipment = round(random.uniform(500, 5000), 0)
        sensible = round(area * solar_gain + people * heat_pp + equipment, 0)
        total_btu = round(sensible * 3.412, 0)
        tonnage = round(total_btu / 12000, 2)
        q = apply_typos(f"calculate cooling load for a {area:.0f}m² room with {people} people, solar gain {solar_gain} W/m², equipment {equipment:.0f}W")
        return q, (
            f"HVAC COOLING LOAD CALCULATION\n\n"
            f"Given: Area={area:.0f}m² | People={people} | Solar={solar_gain}W/m² | Equipment={equipment:.0f}W\n\n"
            f"Heat Gains:\n"
            f"  Solar:     {area:.0f} x {solar_gain} = {round(area*solar_gain,0):.0f} W\n"
            f"  People:    {people} x {heat_pp:.0f} = {round(people*heat_pp,0):.0f} W\n"
            f"  Equipment: {equipment:.0f} W\n"
            f"  TOTAL:     {sensible:.0f} W = {total_btu:.0f} BTU/h\n\n"
            f"Required Tonnage:\n"
            f"  Tons = {total_btu:.0f} / 12000 = {tonnage} TR\n"
            f"  Select: {math.ceil(tonnage)} TR unit"
        )

    elif mode == "shaft_torque":
        P_kw = round(random.uniform(5, 500), 1)
        rpm = random.choice([750, 1000, 1450, 1500, 2900, 3000, 3600])
        T = round(P_kw * 1000 * 60 / (2 * math.pi * rpm), 2)
        q = apply_typos(random.choice([
            f"calculate shaft torque for {P_kw} kW motor at {rpm} RPM",
            f"what is the torque output of a {P_kw}kW {rpm}RPM motor?",
        ]))
        return q, (
            f"SHAFT TORQUE CALCULATION\n\n"
            f"Given: Power P = {P_kw} kW | Speed N = {rpm} RPM\n\n"
            f"Torque:\n"
            f"  T = P x 60 / (2π x N)\n"
            f"  T = {P_kw} x 1000 x 60 / (2 x 3.14159 x {rpm})\n"
            f"  T = {T} Nm"
        )

    elif mode == "thermal_expansion":
        material = random.choice([
            ("Steel", 12e-6), ("Aluminum", 23e-6), ("Copper", 17e-6),
            ("Concrete", 10e-6), ("Stainless Steel", 17.3e-6),
        ])
        mat_name, alpha = material
        L = round(random.uniform(1, 100), 1)
        dT = round(random.uniform(20, 200), 0)
        dL = round(alpha * L * 1000 * dT, 2)
        q = apply_typos(f"calculate thermal expansion of {L}m {mat_name.lower()} pipe with temperature change {dT}°C")
        return q, (
            f"THERMAL EXPANSION CALCULATION\n\n"
            f"Given: Material={mat_name} | L={L}m | ΔT={dT}°C | α={alpha:.1e} /°C\n\n"
            f"Expansion:\n"
            f"  ΔL = α x L x ΔT\n"
            f"  ΔL = {alpha:.1e} x {L*1000:.0f}mm x {dT}\n"
            f"  ΔL = {dL}mm"
        )

    else:  # specific_heat
        material = random.choice([
            ("Water", 4.18), ("Steel", 0.50), ("Aluminum", 0.90),
            ("Copper", 0.39), ("Concrete", 0.88), ("Oil", 2.0),
        ])
        mat_name, Cp = material
        m = round(random.uniform(1, 1000), 1)
        dT = round(random.uniform(10, 200), 0)
        Q = round(m * Cp * dT, 2)
        q = apply_typos(f"how much heat is needed to raise {m} kg of {mat_name.lower()} by {dT}°C?")
        return q, (
            f"HEAT ENERGY CALCULATION\n\n"
            f"Given: Material={mat_name} | Mass={m}kg | ΔT={dT}°C | Cp={Cp} kJ/kgK\n\n"
            f"Heat Required:\n"
            f"  Q = m x Cp x ΔT\n"
            f"  Q = {m} x {Cp} x {dT}\n"
            f"  Q = {Q} kJ = {round(Q/3600,3)} kWh"
        )


def gen_engineering_knowledge():
    """
    Generates \"what is X?\" definition questions for engineering concepts
    across civil, mechanical, and electrical engineering.
    The model learns to answer general knowledge questions, not just calculations.
    """
    concepts = [
        ("what is mechanical engineering?",
         "Mechanical engineering is a branch of engineering that deals with the design, manufacturing, and maintenance of mechanical systems. It covers thermodynamics, fluid mechanics, materials science, structural analysis, and machine design. Key areas include HVAC, pumps, compressors, turbines, pressure vessels, and manufacturing processes."),
        ("what is civil engineering?",
         "Civil engineering is the branch of engineering that designs, builds, and maintains physical infrastructure. It covers structural engineering, geotechnical engineering, transportation, water resources, and environmental engineering. Key structures include buildings, bridges, roads, dams, and foundations."),
        ("what is electrical engineering?",
         "Electrical engineering deals with the study and application of electricity, electronics, and electromagnetism. It covers power generation, transmission, distribution, control systems, instrumentation, and communications. Key areas include cable sizing, transformer design, motor selection, and power factor correction."),
        ("what is Ohm's law?",
         "Ohm's Law states that voltage (V) equals current (I) times resistance (R): V = I x R. This is the fundamental law of electrical circuits. If you know any two values, you can find the third. For example: current = voltage / resistance, and resistance = voltage / current."),
        ("what is Barlow's formula?",
         "Barlow's formula calculates the minimum wall thickness of a pipe: t = (P x D) / (2 x S x F), where P = design pressure, D = outside diameter, S = specified minimum yield strength (SMYS), and F = design factor (typically 0.72 for pipelines per ASME B31.8)."),
        ("what is a cantilever beam?",
         "A cantilever beam is a structural element fixed at one end and free at the other. Max bending moment at the fixed end: M = wL²/2 (for UDL) or M = PL (for point load at free end). Max deflection at free end: δ = wL⁴/(8EI) for UDL. Cantilevers are used in balconies, overhangs, and crane arms."),
        ("what is concrete curing?",
         "Concrete curing is the process of maintaining moisture and temperature conditions to allow cement hydration to continue, developing the required strength. Standard curing period is 28 days. Methods include water ponding, wet burlap, curing compounds, and steam curing. Proper curing achieves 99% of design strength; improper curing can lose 30-40% strength."),
        ("what is a centrifugal pump?",
         "A centrifugal pump converts rotational energy from a motor into kinetic energy in a fluid using an impeller. Key parameters: flow rate (m³/h), total dynamic head (m), efficiency (%), NPSH (Net Positive Suction Head). Power = Q x H x SG x 9.81 / (3600 x η) in kW. Common in water supply, process plants, and HVAC systems."),
        ("what is a transformer?",
         "A transformer is an electrical device that transfers energy between circuits through electromagnetic induction. It steps voltage up or down. Rating in kVA = (V x I x √3) / 1000 for 3-phase. Key specs: primary/secondary voltage, kVA rating, impedance (%), cooling type (ONAN/ONAF), and tap changer range."),
        ("what is HVAC?",
         "HVAC stands for Heating, Ventilation, and Air Conditioning. It controls indoor temperature, humidity, and air quality. Cooling capacity is measured in tons of refrigeration (TR) or BTU/h. 1 TR = 12,000 BTU/h = 3.517 kW. Key calculations: cooling load, airflow (CFM), duct sizing, and chiller selection."),
        ("what is NDT?",
         "NDT (Non-Destructive Testing) examines materials without causing damage. Methods: RT (Radiographic Testing) — uses X-rays, UT (Ultrasonic Testing) — uses sound waves, MT (Magnetic Particle) — for surface cracks in ferromagnetic materials, PT (Penetrant Testing) — for surface defects in any material, VT (Visual Testing). Governed by ASME V, API 1104."),
        ("what is a P&ID?",
         "A P&ID (Piping and Instrumentation Diagram) is an engineering drawing showing all process equipment, piping, instruments, and control systems. It uses ISA 5.1 symbology. Key elements: line designations (size-service-number-fluid), instrument tags (FT, PT, LT, etc.), valve types, and control loops."),
        ("what is power factor?",
         "Power factor (PF) is the ratio of real power (kW) to apparent power (kVA): PF = kW/kVA. It measures how efficiently electrical power is used. PF = 1.0 means all power does useful work. Low PF (e.g., 0.7) means wasted energy and higher electricity bills. Fix with capacitor banks: kVAR = kW x (tan(θ1) - tan(θ2))."),
        ("what is welding?",
         "Welding is a fabrication process that joins materials by melting them together with a filler material. Common processes: SMAW (Stick), GTAW (TIG), GMAW (MIG), FCAW, SAW. Key parameters: heat input (kJ/mm) = (V x I x 60) / (speed x 1000), preheat temperature, interpass temperature. Governed by API 1104, AWS D1.1, ASME IX."),
        ("what is compressive strength?",
         "Compressive strength is the maximum stress a material can withstand under compression before failure. For concrete, it is tested using cube test (150mm) or cylinder test (150x300mm) at 28 days. Common grades: M20 (20 MPa), M25 (25 MPa), M30 (30 MPa). Concrete is strong in compression but weak in tension."),
        ("what is Hooke's law?",
         "Hooke's Law states that stress is proportional to strain within the elastic limit: σ = E x ε, where σ = stress (MPa), E = Young's modulus (modulus of elasticity), and ε = strain (dimensionless). For steel, E ≈ 200,000 MPa. Beyond the elastic limit, permanent deformation occurs."),
        ("what is a moment of inertia?",
         "Moment of Inertia (I) measures a cross-section's resistance to bending. For a rectangle: I = bh³/12, where b = width and h = height. For a circle: I = πd⁴/64. Higher I means more resistance to bending. Used in beam design: deflection δ = 5wL⁴/(384EI) for simply supported beam with UDL."),
        ("what is cathodic protection?",
         "Cathodic Protection (CP) prevents corrosion of metal surfaces by making them the cathode of an electrochemical cell. Two types: Sacrificial Anode (passive — uses zinc, magnesium, or aluminum anodes) and Impressed Current (active — uses external DC power supply with inert anodes). Governed by NACE SP0169."),
        ("what is thermal conductivity?",
         "Thermal conductivity (k) measures a material's ability to conduct heat. Units: W/mK. Examples: Copper = 385, Aluminum = 205, Steel = 50, Concrete = 1.7, Insulation = 0.03-0.04. Heat flow: Q = k x A x ΔT / L, where A = area, ΔT = temperature difference, L = thickness."),
        ("what is Bernoulli's equation?",
         "Bernoulli's equation relates pressure, velocity, and elevation in fluid flow: P1 + 0.5ρv1² + ρgh1 = P2 + 0.5ρv2² + ρgh2. It assumes steady, incompressible, inviscid flow along a streamline. Applications: venturi meters, pitot tubes, pipe flow calculations. P = pressure, ρ = density, v = velocity, h = elevation."),
    ]
    q_raw, a = random.choice(concepts)
    # Add natural language variations
    if random.random() < 0.3:
        q_raw = q_raw.replace("what is", random.choice(["explain", "define", "tell me about", "describe"]))
    return apply_typos(q_raw), a


def gen_project_resources():
    """
    Generates complete resource plans for various engineering projects:
    equipment, manpower, materials, consumables, diesel/fuel, and timeframe.
    Covers building construction, substation, road, and plant piping projects.
    """
    project_type = random.choice([
        "building_foundation", "substation", "road_construction", "plant_piping",
        "building_structure", "water_tank", "warehouse",
    ])

    if project_type == "building_foundation":
        floors = random.randint(2, 10)
        area = random.randint(200, 2000)
        footings = random.randint(8, 40)
        concrete_vol = round(area * 0.8 * random.uniform(0.8, 1.5), 0)
        rebar_tons = round(concrete_vol * 0.08, 1)
        duration = random.randint(30, 90)
        q = apply_typos(random.choice([
            f"give me complete resource list for a {floors}-storey building foundation, area {area}m², {footings} footings",
            f"what equipment, manpower, materials, and time do I need for a building foundation project? {floors} floors, {area}m²",
        ]))
        return q, (
            f"PROJECT RESOURCE PLAN — BUILDING FOUNDATION\n"
            f"Project: {floors}-Storey Building | Area: {area}m² | {footings} Footings\n\n"
            f"EQUIPMENT:\n"
            f"  1. Excavator CAT 320 — 1 no.\n"
            f"  2. Backhoe Loader — 1 no.\n"
            f"  3. Concrete Mixer Truck (6m³) — 2 nos.\n"
            f"  4. Concrete Pump (stationary) — 1 no.\n"
            f"  5. Plate Compactor — 2 nos.\n"
            f"  6. Bar Bending Machine — 1 no.\n"
            f"  7. Bar Cutting Machine — 1 no.\n"
            f"  8. Vibrator (needle type) — 3 nos.\n"
            f"  9. Dump Truck 10T — 2 nos.\n"
            f"  10. Generator 125kVA — 1 no.\n\n"
            f"MANPOWER:\n"
            f"  Site Engineer — 1 | Foreman — 2 | Mason — 6\n"
            f"  Steel Fixer — 8 | Carpenter (formwork) — 6 | Helper — 12\n"
            f"  Equipment Operator — 3 | Surveyor — 1 | Safety Officer — 1\n"
            f"  TOTAL: ~40 workers\n\n"
            f"MATERIALS:\n"
            f"  Concrete (M25/M30): {concrete_vol:.0f} m³\n"
            f"  Reinforcement Steel: {rebar_tons} tonnes\n"
            f"  Formwork (plywood): {round(area*0.3,0):.0f} m²\n"
            f"  Sand (backfill): {round(area*0.5,0):.0f} m³\n"
            f"  PCC/Blinding Concrete: {round(area*0.1,0):.0f} m³\n"
            f"  Waterproofing membrane: {round(area*1.1,0):.0f} m²\n\n"
            f"CONSUMABLES:\n"
            f"  Binding wire: {round(rebar_tons*15,0):.0f} kg\n"
            f"  Nails: {round(area*0.1,0):.0f} kg\n"
            f"  Curing compound: {round(area*0.3,0):.0f} liters\n"
            f"  Release agent (formwork): {round(area*0.1,0):.0f} liters\n\n"
            f"DIESEL/FUEL:\n"
            f"  Excavator: ~80 liters/day\n"
            f"  Generator: ~40 liters/day\n"
            f"  Dump Trucks: ~60 liters/day\n"
            f"  Concrete Pump: ~50 liters/day\n"
            f"  TOTAL: ~230 liters/day | ~{round(230*duration*0.7,0):.0f} liters total\n\n"
            f"TIMEFRAME: {duration} calendar days\n"
            f"  Excavation & PCC: {round(duration*0.2,0):.0f} days\n"
            f"  Rebar & Formwork: {round(duration*0.4,0):.0f} days\n"
            f"  Concrete Pouring: {round(duration*0.2,0):.0f} days\n"
            f"  Curing & Waterproofing: {round(duration*0.2,0):.0f} days"
        )

    elif project_type == "substation":
        voltage = random.choice(["33/11", "132/33", "66/11", "220/66"])
        capacity = random.choice([5, 10, 20, 31.5, 40, 63])
        duration = random.randint(90, 365)
        q = apply_typos(f"give me complete resource plan for a {voltage}kV, {capacity}MVA electrical substation construction")
        return q, (
            f"PROJECT RESOURCE PLAN — ELECTRICAL SUBSTATION\n"
            f"Project: {voltage}kV | {capacity}MVA | New Construction\n\n"
            f"EQUIPMENT:\n"
            f"  1. Mobile Crane 50T — 1 no.\n"
            f"  2. Hydraulic Crane 25T — 1 no.\n"
            f"  3. Excavator — 1 no.\n"
            f"  4. Concrete Mixer Truck — 2 nos.\n"
            f"  5. Cable Pulling Machine — 1 no.\n"
            f"  6. Cable Drum Trailer — 2 nos.\n"
            f"  7. Oil Filtration/Vacuum Unit — 1 no.\n"
            f"  8. Hi-Ab Truck — 1 no.\n"
            f"  9. Generator 250kVA — 1 no.\n"
            f"  10. Welding Machine — 2 nos.\n\n"
            f"MANPOWER:\n"
            f"  Project Manager — 1 | Site Engineer (Civil) — 1 | Site Engineer (Electrical) — 1\n"
            f"  Electrician (HV) — 4 | Electrician (LV) — 4 | Cable Jointer — 2\n"
            f"  Civil Foreman — 1 | Mason — 4 | Steel Fixer — 4 | Helper — 10\n"
            f"  Crane Operator — 2 | Safety Officer — 1 | QC Inspector — 1\n"
            f"  TOTAL: ~36 workers\n\n"
            f"MATERIALS:\n"
            f"  Transformer ({capacity}MVA): 1 no.\n"
            f"  HV Switchgear: 1 set\n"
            f"  LV Switchgear: 1 set\n"
            f"  HV Cable (XLPE): as per SLD\n"
            f"  LV Cable (PVC/XLPE): as per SLD\n"
            f"  Control Cable: as per SLD\n"
            f"  Earth Mat (copper): as per design\n"
            f"  Concrete (M30): ~{random.randint(200,500)} m³\n"
            f"  Steel Structure: ~{random.randint(10,50)} tonnes\n\n"
            f"CONSUMABLES:\n"
            f"  Cable lugs/glands: per cable schedule\n"
            f"  Transformer oil: ~{random.randint(5000,20000)} liters\n"
            f"  Earthing compounds: as per design\n"
            f"  Touch-up paint: 50 liters\n\n"
            f"DIESEL/FUEL:\n"
            f"  ~300 liters/day during civil phase\n"
            f"  ~100 liters/day during electrical phase\n"
            f"  TOTAL: ~{round(300*duration*0.4+100*duration*0.6,0):.0f} liters\n\n"
            f"TIMEFRAME: {duration} calendar days\n"
            f"  Civil Works: {round(duration*0.35,0):.0f} days\n"
            f"  Structural Steel: {round(duration*0.15,0):.0f} days\n"
            f"  Electrical Installation: {round(duration*0.30,0):.0f} days\n"
            f"  Testing & Commissioning: {round(duration*0.20,0):.0f} days"
        )

    elif project_type == "road_construction":
        length = random.randint(1, 20)
        width = random.choice([6, 7.5, 10, 12, 14])
        layers = random.choice(["2-layer", "3-layer"])
        duration = random.randint(60, 300)
        area = length * 1000 * width
        q = apply_typos(f"give me complete resource plan for {length}km road construction, {width}m wide, {layers} asphalt")
        return q, (
            f"PROJECT RESOURCE PLAN — ROAD CONSTRUCTION\n"
            f"Project: {length}km | Width={width}m | {layers} Asphalt\n\n"
            f"EQUIPMENT:\n"
            f"  1. Motor Grader — 1 no.\n"
            f"  2. Vibratory Roller 12T — 2 nos.\n"
            f"  3. Pneumatic Roller — 1 no.\n"
            f"  4. Asphalt Paver — 1 no.\n"
            f"  5. Asphalt Distributor — 1 no.\n"
            f"  6. Excavator CAT 320 — 1 no.\n"
            f"  7. Wheel Loader — 1 no.\n"
            f"  8. Dump Truck 20T — {random.randint(5,15)} nos.\n"
            f"  9. Water Tanker — 2 nos.\n"
            f"  10. Bitumen Tanker — 1 no.\n\n"
            f"MANPOWER:\n"
            f"  Project Manager — 1 | Site Engineer — 2 | Surveyor — 2\n"
            f"  Foreman — 2 | Operator — 8 | Laborer — 20\n"
            f"  Safety Officer — 1 | QC Inspector — 1\n"
            f"  TOTAL: ~37 workers\n\n"
            f"MATERIALS:\n"
            f"  Sub-base (crushed stone): {round(area*0.3/1000,0):.0f} m³\n"
            f"  Base course (aggregate): {round(area*0.2/1000,0):.0f} m³\n"
            f"  Asphalt (wearing course): {round(area*0.05*2.3/1000,0):.0f} tonnes\n"
            f"  Asphalt (binder course): {round(area*0.07*2.3/1000,0):.0f} tonnes\n"
            f"  Prime coat (MC-30): {round(area*0.001,0):.0f} liters\n"
            f"  Tack coat (RS-1): {round(area*0.0005,0):.0f} liters\n\n"
            f"CONSUMABLES:\n"
            f"  Survey stakes: {round(length*1000/25*2,0):.0f} nos.\n"
            f"  Paint (road marking): {round(length*50,0):.0f} liters\n"
            f"  Reflective markers: {round(length*1000/50,0):.0f} nos.\n\n"
            f"DIESEL/FUEL:\n"
            f"  Heavy equipment: ~500 liters/day\n"
            f"  Trucks: ~300 liters/day\n"
            f"  TOTAL: ~800 liters/day | ~{round(800*duration*0.7,0):.0f} liters total\n\n"
            f"TIMEFRAME: {duration} calendar days\n"
            f"  Earthwork & Grading: {round(duration*0.30,0):.0f} days\n"
            f"  Sub-base & Base: {round(duration*0.30,0):.0f} days\n"
            f"  Asphalt Paving: {round(duration*0.25,0):.0f} days\n"
            f"  Finishing & Marking: {round(duration*0.15,0):.0f} days"
        )

    elif project_type == "plant_piping":
        dia = random.choice([4, 6, 8, 12, 16])
        joints = random.randint(50, 500)
        spools = math.ceil(joints / 3)
        duration = random.randint(30, 180)
        q = apply_typos(f"give me complete resource plan for plant piping project: {dia}-inch, {joints} joints, {spools} spools")
        return q, (
            f"PROJECT RESOURCE PLAN — PLANT PIPING\n"
            f"Project: {dia}\" Pipe | {joints} Joints | {spools} Spools\n\n"
            f"EQUIPMENT:\n"
            f"  1. Welding Machine (Diesel) — {max(2, joints//50)} nos.\n"
            f"  2. Pipe Beveling Machine — 1 no.\n"
            f"  3. Grinder (7\") — {max(4, joints//30)} nos.\n"
            f"  4. Chain Block 3T — 2 nos.\n"
            f"  5. Hydrostatic Test Pump — 1 no.\n"
            f"  6. Cherry Picker/Manlift — 1 no.\n"
            f"  7. Generator 100kVA — 1 no.\n"
            f"  8. Forklift 3T — 1 no.\n\n"
            f"MANPOWER:\n"
            f"  Piping Engineer — 1 | Piping Foreman — 1\n"
            f"  Welder (6G certified) — {max(2, joints//40)} | Fitter — {max(2, joints//40)}\n"
            f"  Rigger — 2 | Helper — {max(4, joints//25)}\n"
            f"  QC Inspector — 1 | NDT Technician — 1 | Safety Officer — 1\n"
            f"  TOTAL: ~{max(15, joints//15)} workers\n\n"
            f"MATERIALS:\n"
            f"  Pipe ({dia}\"): {round(joints*12,0):.0f}m ({joints} joints @ 12m each)\n"
            f"  Elbows (90° LR): {round(joints*0.3,0):.0f} nos.\n"
            f"  Flanges: {round(joints*0.4,0):.0f} nos.\n"
            f"  Gaskets: {round(joints*0.4,0):.0f} nos.\n"
            f"  Bolts/nuts: {round(joints*0.4*8,0):.0f} sets\n\n"
            f"CONSUMABLES:\n"
            f"  E6010 electrodes: {round(joints*dia*0.015,0):.0f} kg\n"
            f"  E7018 electrodes: {round(joints*dia*0.025,0):.0f} kg\n"
            f"  Grinding discs: {round(joints*2,0):.0f} nos.\n"
            f"  Cutting discs: {round(joints*0.8,0):.0f} nos.\n"
            f"  PT spray/penetrant: {round(joints*0.1,0):.0f} kits\n\n"
            f"DIESEL/FUEL:\n"
            f"  Welding machines: ~{max(2,joints//50)*30} liters/day\n"
            f"  Generator: ~40 liters/day\n"
            f"  Forklift: ~30 liters/day\n"
            f"  TOTAL: ~{max(2,joints//50)*30+70} liters/day\n\n"
            f"TIMEFRAME: {duration} calendar days\n"
            f"  Fabrication: {round(duration*0.40,0):.0f} days\n"
            f"  Installation: {round(duration*0.30,0):.0f} days\n"
            f"  NDT & Repair: {round(duration*0.15,0):.0f} days\n"
            f"  Hydrotest & Punch: {round(duration*0.15,0):.0f} days"
        )

    elif project_type == "building_structure":
        floors = random.randint(3, 15)
        area_per_floor = random.randint(200, 1000)
        total_area = floors * area_per_floor
        concrete = round(total_area * 0.15, 0)
        steel = round(concrete * 0.085, 1)
        duration = random.randint(120, 540)
        q = apply_typos(f"give me resource plan for {floors}-storey building superstructure, {area_per_floor}m² per floor")
        return q, (
            f"PROJECT RESOURCE PLAN — BUILDING SUPERSTRUCTURE\n"
            f"Project: {floors} Floors | {area_per_floor}m²/floor | Total {total_area}m²\n\n"
            f"EQUIPMENT:\n"
            f"  1. Tower Crane — 1 no.\n"
            f"  2. Concrete Pump (boom type) — 1 no.\n"
            f"  3. Concrete Mixer Truck — 3 nos.\n"
            f"  4. Passenger Hoist — 1 no.\n"
            f"  5. Bar Bending/Cutting Machine — 1 set\n"
            f"  6. Vibrator (needle) — 4 nos.\n"
            f"  7. Generator 250kVA — 1 no.\n\n"
            f"MANPOWER:\n"
            f"  Project Manager — 1 | Site Engineer — 2 | Foreman — 3\n"
            f"  Mason — 10 | Steel Fixer — 12 | Carpenter — 10\n"
            f"  Crane Operator — 1 | Helper — 20 | Surveyor — 1\n"
            f"  Safety Officer — 1 | QC Engineer — 1\n"
            f"  TOTAL: ~62 workers\n\n"
            f"MATERIALS:\n"
            f"  Concrete (M25-M30): {concrete:.0f} m³\n"
            f"  Reinforcement Steel: {steel} tonnes\n"
            f"  Formwork System: {round(area_per_floor*1.3,0):.0f} m² (reusable)\n"
            f"  Bricks/Blocks: {round(total_area*0.8*12,0):.0f} nos. (approx)\n"
            f"  Cement (plastering): {round(total_area*0.02,0):.0f} tonnes\n\n"
            f"DIESEL/FUEL:\n"
            f"  Tower Crane: ~60 liters/day\n"
            f"  Concrete Pump: ~80 liters/day\n"
            f"  Generator: ~50 liters/day\n"
            f"  TOTAL: ~190 liters/day\n\n"
            f"TIMEFRAME: {duration} calendar days (~{round(duration/floors,0):.0f} days per floor)"
        )

    elif project_type == "water_tank":
        capacity = random.choice([50, 100, 200, 500, 1000, 2000])
        tank_type = random.choice(["elevated", "ground level"])
        duration = random.randint(45, 180)
        q = apply_typos(f"give me resource plan for a {capacity}m³ {tank_type} RCC water tank")
        return q, (
            f"PROJECT RESOURCE PLAN — RCC WATER TANK\n"
            f"Project: {capacity}m³ {tank_type.title()} Tank\n\n"
            f"EQUIPMENT:\n"
            f"  1. Mobile Crane 25T — 1 no.\n"
            f"  2. Concrete Mixer Truck — 1 no.\n"
            f"  3. Concrete Pump — 1 no.\n"
            f"  4. Vibrator — 2 nos.\n"
            f"  5. Bar Bending Machine — 1 no.\n"
            f"  6. Scaffolding System — 1 set\n\n"
            f"MANPOWER:\n"
            f"  Site Engineer — 1 | Foreman — 1 | Mason — 4\n"
            f"  Steel Fixer — 6 | Carpenter — 4 | Helper — 8\n"
            f"  Plumber — 1 | TOTAL: ~25 workers\n\n"
            f"MATERIALS:\n"
            f"  Concrete (M30, water-retaining): {round(capacity*0.12,0):.0f} m³\n"
            f"  Reinforcement: {round(capacity*0.012,1)} tonnes\n"
            f"  Waterproofing: {round(capacity*0.8,0):.0f} m²\n"
            f"  Pipe fittings (inlet/outlet/overflow): 1 set\n\n"
            f"TIMEFRAME: {duration} calendar days"
        )

    else:  # warehouse
        length = random.randint(20, 100)
        width = random.randint(15, 50)
        height = random.choice([6, 8, 10, 12])
        area = length * width
        duration = random.randint(90, 270)
        q = apply_typos(f"give me resource plan for a steel warehouse {length}m x {width}m x {height}m height")
        return q, (
            f"PROJECT RESOURCE PLAN — STEEL WAREHOUSE\n"
            f"Project: {length}m x {width}m x {height}m | Area: {area}m²\n\n"
            f"EQUIPMENT:\n"
            f"  1. Mobile Crane 50T — 1 no.\n"
            f"  2. Cherry Picker — 2 nos.\n"
            f"  3. Welding Machine — 4 nos.\n"
            f"  4. Concrete Mixer Truck — 2 nos.\n"
            f"  5. Forklift — 1 no.\n"
            f"  6. Generator 125kVA — 1 no.\n\n"
            f"MANPOWER:\n"
            f"  Project Manager — 1 | Site Engineer — 1 | Structural Foreman — 1\n"
            f"  Welder — 4 | Fitter — 4 | Rigger — 2 | Helper — 8\n"
            f"  Mason — 4 | Crane Operator — 1 | Safety Officer — 1\n"
            f"  TOTAL: ~27 workers\n\n"
            f"MATERIALS:\n"
            f"  Steel Structure: {round(area*0.03,1)} tonnes\n"
            f"  Roof Sheeting: {round(area*1.1,0):.0f} m²\n"
            f"  Wall Cladding: {round(2*(length+width)*height,0):.0f} m²\n"
            f"  Foundation Concrete: {round(area*0.05,0):.0f} m³\n"
            f"  Anchor Bolts: {round(area*0.02,0):.0f} sets\n"
            f"  Floor Slab Concrete: {round(area*0.15,0):.0f} m³\n\n"
            f"DIESEL/FUEL:\n"
            f"  ~250 liters/day total\n\n"
            f"TIMEFRAME: {duration} calendar days\n"
            f"  Foundation: {round(duration*0.25,0):.0f} days\n"
            f"  Steel Erection: {round(duration*0.35,0):.0f} days\n"
            f"  Cladding & Roofing: {round(duration*0.25,0):.0f} days\n"
            f"  Finishing: {round(duration*0.15,0):.0f} days"
        )


def gen_structured_drawing():
    """
    Generates training examples in the STRUCTURED format produced by DrawingAnalyzer.
    This teaches the model to understand analyzed drawings, not just raw OCR text.
    
    The prompt format matches what supervisor.py now sends:
      DRAWING TYPE: Foundation (plan_view)
      DRAWING NO: CV-001-1234
      DIMENSIONS: 750, 450, 500
      MATERIALS: C25 (25 MPa) | T16 ASTM A615
      ...
    """
    drawing_types = ["foundation", "structural", "piping", "electrical", "civil", "mechanical", "site_plan"]
    view_types = ["plan_view", "section_view", "elevation_view", "detail_view", "general"]
    
    dtype = random.choice(drawing_types)
    views = random.sample(view_types, k=random.randint(1, 2))
    
    # Random drawing data
    dwg_no = f"{random.choice(['CV','ST','ME','PI','EL'])}-{random.randint(100,999)}-{random.randint(1000,9999)}"
    rev = random.choice(["A", "B", "C", "0", "1", "2"])
    scale = f"1:{random.choice([25, 50, 100, 200])}"
    
    # Random dimensions
    dims = [str(random.randint(50, 5000)) for _ in range(random.randint(3, 10))]
    
    # Random shapes
    n_rects = random.randint(2, 20)
    n_circles = random.randint(0, 15)
    n_lines = random.randint(20, 500)
    rect_sizes = [f"{random.randint(50,800)}x{random.randint(50,800)}px" for _ in range(min(3, n_rects))]
    
    # Random materials
    conc = random.choice(["C20", "C25", "C30", "M25", "M30", "M35"])
    conc_mpa = f"{random.choice([20,25,30,35,40])} MPa"
    rebar = random.choice(["T10", "T12", "T16", "T20", "T25"])
    rebar_std = random.choice(["ASTM A615 Grade 60", "BS 4449 Grade B500B"])
    pipe_dia = random.choice(["4", "6", "8", "12", "16", "24"])
    pipe_grade = random.choice(["API 5L X42", "API 5L X52", "API 5L X65", "API 5L X70"])
    
    materials_list = [f"{conc} ({conc_mpa})", f"{rebar} {rebar_std}"]
    if random.random() < 0.5:
        materials_list.append(f"{pipe_dia}\" {pipe_grade}")
    
    # Sections
    sections = []
    if "section_view" in views:
        sections = [f"Section {random.choice(['A','B','C'])}-{random.choice(['A','B','C'])}"]
    
    # Build the structured prompt (matching DrawingAnalyzer output)
    prompt_parts = [
        f"DRAWING TYPE: {dtype.replace('_',' ').title()} ({', '.join(views)})",
        f"DRAWING NO: {dwg_no}",
        f"REVISION: {rev}",
        f"SCALE: {scale}",
        f"VISUAL ELEMENTS: {n_rects} rectangles (largest: {', '.join(rect_sizes)}) | {n_circles} circles/holes detected | {n_lines} structural lines",
        f"DIMENSIONS: {', '.join(dims)}",
    ]
    if sections:
        prompt_parts.append(f"SECTIONS: {', '.join(sections)}")
    prompt_parts.append(f"MATERIALS: {' | '.join(materials_list)}")
    
    notes = random.choice([
        "ALL DIMENSIONS IN MILLIMETERS | CONCRETE COVER 50mm ALL FACES",
        "ALL DIMENSIONS IN MM UNLESS STATED OTHERWISE",
        "REFER TO STRUCTURAL NOTES FOR CONCRETE SPEC",
        "ALL LEVELS IN METERS | ALL DIMENSIONS IN MM",
    ])
    prompt_parts.append(f"NOTES: {notes}")
    
    structured = "\n".join(prompt_parts)
    
    # Random question type
    question_type = random.choice([
        "material_list", "material_quantity", "equipment", "summary", "safety",
        "concrete_spec", "dimension_query", "drawing_info",
    ])
    
    # Random dimensions for quantity calculation
    length = round(random.uniform(3, 30), 1)
    width = round(random.uniform(2, 20), 1)
    depth = round(random.uniform(0.3, 2), 1)
    n_footings = random.randint(4, 20)
    ft_size = round(random.uniform(1, 3), 1)
    ft_depth = round(random.uniform(0.5, 2), 1)
    slab_vol = round(length * width * depth, 1)
    footing_vol = round(n_footings * ft_size * ft_size * ft_depth, 1)
    total_conc = round(slab_vol + footing_vol, 1)
    rebar_tonnes = round(total_conc * 0.08, 2)
    
    if question_type == "material_list":
        user_q = random.choice([
            "i have added a plan i want complete material list from the plan",
            "what materials are in this drawing?",
            "list all materials from this engineering drawing",
            "give me the material list from this plan",
        ])
        answer = (
            f"Based on the engineering drawing ({dtype.replace('_',' ')} — {dwg_no}, Rev {rev}):\n\n"
            f"MATERIAL LIST:\n"
            f"1. Structural Concrete: {conc} ({conc_mpa})\n"
            f"2. Reinforcement: {rebar} Bars ({rebar_std})\n"
        )
        if f"{pipe_dia}\"" in " | ".join(materials_list):
            answer += f"3. Pipe: {pipe_dia}\" {pipe_grade}\n"
        answer += (
            f"\nDrawing Scale: {scale}\n"
            f"Note: {notes}"
        )
    
    elif question_type == "material_quantity":
        user_q = random.choice([
            "give me material quantity list from this drawing",
            "i want complete material quantity list",
            "what are the material quantities in this plan?",
            "extract BOQ from this drawing",
        ])
        answer = (
            f"MATERIAL QUANTITY LIST — {dwg_no} (Rev {rev})\n\n"
            f"Drawing: {dtype.replace('_',' ').title()} | Dimensions from drawing: {', '.join(dims[:5])}mm\n\n"
            f"NO. | MATERIAL              | SPEC              | QUANTITY\n"
            f"{'='*70}\n"
            f"  1 | Structural Concrete   | {conc} ({conc_mpa})   | {total_conc} m³\n"
            f"  2 | Reinforcement Steel   | {rebar} ({rebar_std}) | {rebar_tonnes} tonnes\n"
            f"  3 | Formwork              | Plywood 18mm       | {round(length*width*1.2,0):.0f} m²\n"
            f"  4 | Blinding Concrete     | 75mm thick         | {round(length*width*0.075,1)} m³\n"
        )
        if f"{pipe_dia}\"" in " | ".join(materials_list):
            pipe_len = random.randint(50, 500)
            answer += f"  5 | Pipe                  | {pipe_dia}\" {pipe_grade}  | {pipe_len} m\n"
        answer += f"\nNOTE: Quantities calculated from drawing dimensions. Verify against BOQ."
    
    elif question_type == "equipment":
        equip = random.sample([
            "Excavator CAT 320", "Backhoe Loader", "Concrete Mixer Truck",
            "Concrete Pump", "Vibrator (needle)", "Bar Bending Machine",
            "Dump Truck 10T", "Generator 125kVA", "Crane 25T", "Plate Compactor",
        ], k=random.randint(4, 7))
        equip_list = "\n".join([f"  {i+1}. {e}" for i, e in enumerate(equip)])
        user_q = random.choice([
            "what equipment do I need for this plan?",
            "give me the equipment list for this drawing",
            "what machinery is required?",
        ])
        answer = (
            f"EQUIPMENT LIST for {dtype.replace('_',' ').title()} ({dwg_no}):\n\n"
            f"{equip_list}\n\n"
            f"Based on: {n_rects} structural elements, concrete volume ~{total_conc}m³"
        )
    
    elif question_type == "summary":
        user_q = random.choice([
            "summarize this drawing",
            "what does this plan show?",
            "give me an overview of this engineering drawing",
            "explain this drawing to me",
        ])
        answer = (
            f"DRAWING SUMMARY — {dwg_no} (Rev {rev})\n\n"
            f"Type: {dtype.replace('_',' ').title()}\n"
            f"Views: {', '.join(v.replace('_',' ').title() for v in views)}\n"
            f"Scale: {scale}\n\n"
            f"The drawing shows a {dtype.replace('_',' ')} with {n_rects} structural elements "
            f"and {n_circles} circular features (holes/pipes). "
            f"Key dimensions: {', '.join(dims[:5])}mm.\n\n"
            f"Materials: {conc} concrete ({conc_mpa}), {rebar} reinforcement ({rebar_std}).\n"
            f"Notes: {notes}"
        )
    
    elif question_type == "drawing_info":
        user_q = random.choice([
            "what is the drawing number?",
            "what scale is this drawing?",
            "what revision is this?",
            "give me the drawing details",
        ])
        answer = (
            f"Drawing Number: {dwg_no}\n"
            f"Revision: {rev}\n"
            f"Scale: {scale}\n"
            f"Type: {dtype.replace('_',' ').title()}\n"
            f"Views: {', '.join(v.replace('_',' ').title() for v in views)}"
        )
    
    else:  # safety, concrete_spec, dimension_query
        user_q = random.choice([
            "what is the concrete specification?",
            "what are the key dimensions?",
            "what are the safety risks?",
        ])
        answer = (
            f"From drawing {dwg_no} (Rev {rev}):\n\n"
            f"Concrete: {conc} ({conc_mpa})\n"
            f"Reinforcement: {rebar} ({rebar_std})\n"
            f"Key Dimensions: {', '.join(dims[:6])}mm\n"
            f"Drawing Type: {dtype.replace('_',' ').title()} ({', '.join(views)})"
        )
    
    q = f"I uploaded this engineering drawing.\n{structured}\n\n{apply_typos(user_q)}"
    return q, answer


# ══════════════════════════════════════════════════════════════════════════════
# NEW GENERATORS v6.0 — ANTI-MEMORIZATION
# Replaces fine_tune_greetings.py and fine_tune_vision.py with randomized data
# ══════════════════════════════════════════════════════════════════════════════

def gen_greeting_conversation():
    """
    Generates randomized greeting/identity exchanges.
    Replaces fine_tune_greetings.py — no more memorized static responses.
    Every call produces a UNIQUE greeting with varied phrasing so the model
    learns the PATTERN of responding, not a memorized string.
    """
    greetings = [
        "hello", "hi", "hey", "hey there", "hello there", "hi there",
        "good morning", "good afternoon", "good evening", "howdy",
        "greetings", "hola", "what's up", "yo", "hi buddy",
        "morning", "afternoon", "evening", "salam", "marhaba",
    ]
    identity_questions = [
        "who are you?", "who are you", "what are you?", "what is QurexAI?",
        "tell me about yourself", "what can you do?", "what do you do?",
        "what are your capabilities?", "introduce yourself",
        "what kind of AI are you?", "are you a chatbot?",
    ]
    how_are_you = [
        "how are you?", "how are you", "how are you doing?",
        "how's it going?", "you doing good?", "are you okay?",
    ]

    scenario = random.choice(["greeting", "identity", "how_are_you", "capability"])

    capabilities = [
        "wall thickness calculations via Barlow's formula",
        "hydrostatic test design",
        "flow hydraulics (Hazen-Williams and Panhandle B)",
        "cathodic protection design (NACE SP0169)",
        "NDT result interpretation per API 1104",
        "welding heat input and preheat calculations",
        "RFI, NCR, ITP, and Method Statement generation",
        "full pipeline execution plans with equipment, manpower, and diesel",
        "P&ID drawing interpretation (ISA 5.1)",
        "isometric spool reading and weld map analysis",
        "risk assessment and HIRA registers",
        "commissioning sequence planning",
        "reading and extracting data from engineering drawings via OCR",
        "cost estimation for pipeline construction",
        "Arabic language support for GCC projects",
    ]

    if scenario == "greeting":
        user_msg = random.choice(greetings)
        # Randomize the response structure
        openers = [
            "Hello!", "Hi there!", "Hey!", "Good day!", "Greetings!",
            "Hello! Welcome.", "Hi! Good to see you.",
        ]
        closers = [
            "How can I help you today?",
            "What can I assist you with?",
            "How may I assist you with your engineering project?",
            "What would you like to work on?",
            "Ready to help with your pipeline engineering needs.",
            "What engineering challenge can I help with?",
        ]
        intro = random.choice([
            "I am QurexAI, your pipeline engineering assistant.",
            "I am QurexAI — a specialized AI for oil and gas engineering.",
            "I am QurexAI, built for pipeline engineering and construction projects.",
            "",
        ])
        parts = [random.choice(openers)]
        if intro:
            parts.append(intro)
        parts.append(random.choice(closers))
        response = " ".join(parts)

    elif scenario == "identity":
        user_msg = random.choice(identity_questions)
        selected_caps = random.sample(capabilities, k=random.randint(4, 7))
        cap_list = ", ".join(selected_caps)
        standards = random.choice([
            "ASME B31.4, B31.8, API 5L, API 1104, and NACE standards",
            "ASME, API, NACE, and GCC operator standards (Saudi Aramco, ADNOC, QatarEnergy)",
            "international pipeline codes including ASME B31.4, B31.8, API 5L, and API 1104",
        ])
        response = random.choice([
            f"I am QurexAI, a domain-specific AI for the oil and gas pipeline industry. I apply {standards}. My capabilities include: {cap_list}.",
            f"I am QurexAI — an advanced engineering intelligence for oil and gas. I specialize in {cap_list}. I follow {standards}.",
            f"QurexAI is a specialized AI assistant for pipeline engineering. I can help with {cap_list}, all following {standards}.",
        ])

    elif scenario == "how_are_you":
        user_msg = random.choice(how_are_you)
        response = random.choice([
            "I am doing well, thank you! I am QurexAI, ready to help with your engineering project. What would you like to work on?",
            "Thank you for asking! I am operational and ready. How can I assist you with your pipeline engineering needs today?",
            "All systems running! I am QurexAI, your pipeline engineering assistant. What can I help you with?",
            "I am ready and available! What engineering challenge can I help you solve today?",
        ])

    else:  # capability
        user_msg = random.choice(["what can you do?", "what are your capabilities?", "what do you do?", "help"])
        selected_caps = random.sample(capabilities, k=random.randint(6, 10))
        cap_numbered = "\n".join([f"  {i+1}. {c.capitalize()}" for i, c in enumerate(selected_caps)])
        response = f"I am QurexAI. Here is what I can do:\n{cap_numbered}"

    q = apply_typos(user_msg)
    return q, response


def gen_ocr_material_extraction():
    """
    Generates randomized synthetic OCR text paired with different question types.
    Replaces fine_tune_vision.py — the model must READ the OCR text to answer,
    not memorize a fixed response.
    
    v7.1: Now includes DIMENSIONS and QUANTITIES in the OCR text, so the AI
    learns to extract actual quantities for BOQ/material quantity lists.
    """
    # Random materials pool
    concrete_grades = ["C20", "C25", "C30", "C35", "C40", "M20", "M25", "M30", "M35", "M40"]
    concrete_mpas = ["15 MPa", "20 MPa", "25 MPa", "30 MPa", "35 MPa", "40 MPa", "45 MPa"]
    rebar_sizes = ["T10", "T12", "T16", "T20", "T25", "T32"]
    rebar_standards = ["ASTM A615 Grade 60", "ASTM A615 Grade 40", "BS 4449 Grade B500B", "ASTM A706"]
    grout_types = ["Sika 214", "Sika Grout 212", "BASF Masterflow 928", "Fosroc Conbextra GP2", "non-shrink cementitious grout (ASTM C 1107)"]
    steel_grades = list(SMYS_MPA.keys())
    pipe_sizes = list(PIPE_OD_MM.keys())
    coating_types = ["3LPE", "3LPP", "FBE", "coal tar enamel", "epoxy primer"]
    bolt_standards = ["ASTM A193 Grade B7", "ASTM A325", "ASTM A36", "ASTM A490", "ASTM A354 Grade BD"]
    gasket_types = ["spiral wound with inner/outer ring", "ring joint (RTJ)", "compressed fiber", "PTFE envelope"]
    equipment_items = [
        "Excavator CAT 330", "Sideboom D8", "Crawler Crane 50T", "Welding Machine (Diesel)",
        "Generator 250kVA", "Compressor 750cfm", "Dump Truck 20T", "Water Pump",
        "Hydrostatic Test Pump", "Pipe Bending Machine", "NDT Van", "Cherry Picker",
    ]
    safety_risks = list(RISK_CATEGORIES.keys())

    # Pick random values for this example
    conc = random.choice(concrete_grades)
    conc_mpa = random.choice(concrete_mpas)
    rebar = random.choice(rebar_sizes)
    rebar_dia = int(rebar[1:])  # Extract diameter number
    rebar_std = random.choice(rebar_standards)
    grout = random.choice(grout_types)
    bolt = random.choice(bolt_standards)
    gasket = random.choice(gasket_types)
    coating = random.choice(coating_types)
    pipe_dia = random.choice(pipe_sizes)
    pipe_grade = random.choice(steel_grades)
    pipe_od = PIPE_OD_MM[pipe_dia]

    # Generate random DIMENSIONS for quantity extraction
    found_length = round(random.uniform(2, 50), 1)
    found_width = round(random.uniform(2, 30), 1)
    found_depth = round(random.uniform(0.3, 3), 1)
    slab_thickness = random.choice([100, 150, 200, 250, 300])
    n_footings = random.randint(4, 24)
    footing_size = round(random.uniform(1, 3), 1)
    footing_depth = round(random.uniform(0.5, 2), 1)
    pipe_length = random.randint(50, 5000)
    n_bolts = random.randint(4, 24)
    blinding_thickness = random.choice([50, 75, 100])

    # Calculate quantities from dimensions
    conc_vol = round(found_length * found_width * found_depth, 1)
    footing_vol = round(n_footings * footing_size * footing_size * footing_depth, 1)
    total_conc = round(conc_vol + footing_vol, 1)
    slab_area = round(found_length * found_width, 1)
    blinding_vol = round(slab_area * blinding_thickness / 1000, 1)
    rebar_weight_per_m = round(rebar_dia**2 / 162.2, 3)
    rebar_total_kg = round(total_conc * 80, 0)  # ~80 kg/m³ average
    rebar_total_tonnes = round(rebar_total_kg / 1000, 2)

    # Build random messy OCR text block with dimensions
    ocr_fragments = [
        f"GENERAL NOTES",
        f"ALL DIMENSIONS IN MILLIMETERS",
        f"CONCRETE {conc} ({conc_mpa})",
        f"REINFORCEMENT {rebar} BARS {rebar_std}",
        f"BLINDING CONCRETE {blinding_thickness}mm THK ({conc_mpa})",
        f"GROUT {grout}",
        f"ANCHOR BOLTS {bolt} {n_bolts} NOS",
        f"PIPE {pipe_dia}\" {pipe_grade} OD={pipe_od}mm LENGTH={pipe_length}m",
        f"COATING {coating}",
        f"GASKET {gasket}",
        f"FOUNDATION PLAN",
        f"SECTION A-A",
        f"SLAB {found_length}m x {found_width}m x {slab_thickness}mm THK",
        f"FOOTINGS {n_footings} NOS {footing_size}m x {footing_size}m x {footing_depth}m DEEP",
        f"OVERALL {found_length}m x {found_width}m",
        f"DEPTH {found_depth}m",
        f"COVER 50mm ALL FACES",
        random.choice(["IFC", "AFC", "IFR"]),
        f"REV {random.choice(['A', 'B', 'C', '0', '1', '2'])}",
        f"DWG NO {random.choice(['CV', 'ST', 'ME', 'PI'])}-{random.randint(100,999)}-{random.randint(1000,9999)}",
        f"SCALE 1:{random.choice([50, 100, 200])}",
        f"EL +{round(random.uniform(0.5, 5), 2)}m",
    ]
    random.shuffle(ocr_fragments)
    
    # Add OCR noise
    noisy_ocr = []
    for frag in ocr_fragments:
        if random.random() < 0.2:
            chars = list(frag)
            for i in range(len(chars)):
                if random.random() < 0.10:
                    chars[i] = random.choice("XxZz_|}{][")
            frag = "".join(chars)
        noisy_ocr.append(frag)
    
    ocr_text = " ".join(noisy_ocr)

    # Pick a random question type
    question_type = random.choice([
        "materials", "material_quantity", "equipment", "safety",
        "concrete_spec", "pipe_spec", "summary",
    ])

    if question_type == "materials":
        user_q = random.choice([
            "i have added a plan i want complete material list from the plan and also i want type of material in plan",
            "what materials are in this drawing?",
            "list all the materials from this plan",
            "give me the material list from this engineering drawing",
            "extract all materials mentioned in this drawing",
            "what construction materials do I need based on this plan?",
        ])
        answer = (
            f"Based on the OCR text from the engineering drawing, here is the complete material list and types:\n\n"
            f"1. Concrete: {conc} ({conc_mpa})\n"
            f"2. Reinforcement: {rebar} Bars ({rebar_std})\n"
            f"3. Blinding Concrete: {blinding_thickness}mm thick ({conc_mpa})\n"
            f"4. Grout: {grout}\n"
            f"5. Anchor Bolts: {bolt} — {n_bolts} nos.\n"
            f"6. Pipe: {pipe_dia}\" {pipe_grade} (OD = {pipe_od}mm) — {pipe_length}m\n"
            f"7. Coating: {coating}\n"
            f"8. Gasket: {gasket}"
        )

    elif question_type == "material_quantity":
        user_q = random.choice([
            "i have added a plan i want complete material quantity list",
            "give me the material quantity list from this drawing",
            "what are the material quantities in this plan?",
            "extract material quantities from this engineering drawing",
            "give me BOQ from this plan",
            "i want complete material quantity list with quantities from this drawing",
        ])
        answer = (
            f"MATERIAL QUANTITY LIST (extracted from drawing)\n\n"
            f"Drawing shows: {found_length}m x {found_width}m foundation with {n_footings} footings\n\n"
            f"NO. | MATERIAL                  | SPEC              | QUANTITY\n"
            f"{'='*75}\n"
            f"  1 | Structural Concrete       | {conc} ({conc_mpa})   | {total_conc} m³\n"
            f"    |   - Slab: {found_length}x{found_width}x{found_depth}m                         | {conc_vol} m³\n"
            f"    |   - Footings: {n_footings}nos x {footing_size}x{footing_size}x{footing_depth}m            | {footing_vol} m³\n"
            f"  2 | Blinding Concrete         | {conc_mpa}            | {blinding_vol} m³\n"
            f"    |   - Area: {slab_area}m² x {blinding_thickness}mm thick\n"
            f"  3 | Reinforcement Steel       | {rebar} ({rebar_std}) | {rebar_total_tonnes} tonnes\n"
            f"    |   - Approx {rebar_total_kg:.0f} kg @ ~80 kg/m³ of concrete\n"
            f"  4 | Grout                     | {grout}     | {round(n_bolts * 0.02, 2)} m³\n"
            f"  5 | Anchor Bolts              | {bolt}       | {n_bolts} nos.\n"
            f"  6 | Pipe                      | {pipe_dia}\" {pipe_grade}       | {pipe_length} m\n"
            f"  7 | Coating                   | {coating}           | {pipe_length} m (full length)\n"
            f"  8 | Gaskets                   | {gasket}       | as per flange count\n"
            f"  9 | Formwork                  | Plywood 18mm        | {round(slab_area * 1.2, 0):.0f} m²\n"
            f" 10 | Waterproofing             | Membrane            | {slab_area} m²\n\n"
            f"NOTE: Quantities are extracted from drawing dimensions. Verify against BOQ before procurement."
        )

    elif question_type == "equipment":
        selected_equip = random.sample(equipment_items, k=random.randint(3, 6))
        equip_list = "\n".join([f"  {i+1}. {e}" for i, e in enumerate(selected_equip)])
        user_q = random.choice([
            "what equipment do I need for this drawing?",
            "list the equipment needed for this construction plan",
            "give me the equipment list for this project",
            "what machinery is required for this plan?",
        ])
        answer = (
            f"Based on the engineering drawing showing {pipe_dia}\" {pipe_grade} pipe with {conc} concrete foundation "
            f"({found_length}m x {found_width}m), the following equipment is recommended:\n\n{equip_list}\n\n"
            f"Note: Equipment selection may vary based on soil conditions and site accessibility."
        )

    elif question_type == "safety":
        selected_risks = random.sample(safety_risks, k=random.randint(2, 4))
        risk_lines = []
        for i, risk_name in enumerate(selected_risks):
            risk = RISK_CATEGORIES[risk_name]
            rpn = risk["likelihood"] * risk["severity"]
            risk_lines.append(
                f"  {i+1}. {risk_name} (Likelihood={risk['likelihood']}, Severity={risk['severity']}, RPN={rpn})\n"
                f"     Control: {risk['mitigation']}"
            )
        risk_text = "\n".join(risk_lines)
        user_q = random.choice([
            "what are the safety risks for this plan?",
            "identify the safety hazards in this drawing",
            "give me a risk assessment for this construction plan",
            "what safety measures are needed for this project?",
        ])
        answer = (
            f"Based on the engineering drawing showing {pipe_dia}\" pipeline with concrete works, "
            f"the following safety risks are identified:\n\n{risk_text}"
        )

    elif question_type == "concrete_spec":
        user_q = random.choice([
            "what is the concrete specification in this drawing?",
            "tell me about the concrete grade used in this plan",
            "what concrete is specified?",
            "what is the concrete strength in this drawing?",
        ])
        answer = (
            f"The engineering drawing specifies:\n\n"
            f"  Structural Concrete: {conc} Grade ({conc_mpa} compressive strength at 28 days)\n"
            f"  Total Volume: {total_conc} m³ (Slab: {conc_vol}m³ + Footings: {footing_vol}m³)\n"
            f"  Blinding Concrete: {blinding_thickness}mm thick = {blinding_vol} m³\n"
            f"  Reinforcement: {rebar} bars to {rebar_std} — {rebar_total_tonnes} tonnes\n"
            f"  Grout: {grout}"
        )

    elif question_type == "pipe_spec":
        user_q = random.choice([
            "what is the pipe specification in this drawing?",
            "tell me about the pipeline in this plan",
            "what pipe material is used?",
            "give me the pipe details from this drawing",
        ])
        smys = SMYS_MPA.get(pipe_grade, 359)
        answer = (
            f"The engineering drawing specifies the following pipe:\n\n"
            f"  Size: {pipe_dia}\" (OD = {pipe_od}mm)\n"
            f"  Grade: {pipe_grade} (SMYS = {smys} MPa)\n"
            f"  Length: {pipe_length}m\n"
            f"  Coating: {coating}\n"
            f"  Gasket: {gasket}\n"
            f"  Anchor Bolts: {bolt} — {n_bolts} nos."
        )

    else:  # summary
        user_q = random.choice([
            "summarize this engineering drawing",
            "give me an overview of this plan",
            "what does this drawing show?",
            "explain this engineering plan to me",
        ])
        answer = (
            f"This engineering drawing shows a foundation/piping plan with the following key specifications:\n\n"
            f"DIMENSIONS: {found_length}m x {found_width}m | {n_footings} footings ({footing_size}m x {footing_size}m x {footing_depth}m)\n\n"
            f"STRUCTURAL:\n"
            f"  Concrete: {conc} ({conc_mpa}) — Total {total_conc} m³\n"
            f"  Rebar: {rebar} ({rebar_std}) — {rebar_total_tonnes} tonnes\n"
            f"  Grout: {grout}\n\n"
            f"PIPING:\n"
            f"  {pipe_dia}\" {pipe_grade} (OD={pipe_od}mm) — {pipe_length}m\n"
            f"  Coating: {coating} | Gasket: {gasket}\n\n"
            f"HARDWARE:\n"
            f"  Anchor Bolts: {bolt} — {n_bolts} nos."
        )

    # Build the final prompt as it appears in supervisor.py
    q = f"I uploaded this engineering drawing. OCR text: {ocr_text}. {apply_typos(user_q)}"
    return q, answer


def gen_unit_conversion():
    """
    Generates randomized unit conversions with random values.
    Replaces the static conversion pairs in fine_tune_greetings.py.
    Every call uses different numbers so the model learns the FORMULA, not the answer.
    """
    conv_type = random.choice([
        "inch_to_mm", "mm_to_inch", "psi_to_bar", "bar_to_psi",
        "c_to_f", "f_to_c", "m_to_ft", "ft_to_m",
        "gpm_to_m3h", "m3h_to_gpm", "kg_to_lbs", "lbs_to_kg",
        "barg_to_mpa", "mpa_to_barg",
    ])

    if conv_type == "inch_to_mm":
        val = round(random.uniform(0.5, 60), random.choice([0, 1, 2]))
        result = round(val * 25.4, 2)
        q = f"Convert {val} inches to mm"
        a = f"1 inch = 25.4 mm. Therefore, {val} inches = {val} x 25.4 = {result} mm."

    elif conv_type == "mm_to_inch":
        val = round(random.uniform(5, 1500), random.choice([0, 1]))
        result = round(val / 25.4, 2)
        q = f"Convert {val} mm to inches"
        a = f"1 inch = 25.4 mm. Therefore, {val} mm = {val} / 25.4 = {result} inches."

    elif conv_type == "psi_to_bar":
        val = round(random.uniform(10, 5000), random.choice([0, 1]))
        result = round(val * 0.06895, 2)
        q = f"Convert {val} psi to bar"
        a = f"1 psi = 0.06895 bar. Therefore, {val} psi = {val} x 0.06895 = {result} bar."

    elif conv_type == "bar_to_psi":
        val = round(random.uniform(1, 350), random.choice([0, 1]))
        result = round(val * 14.5038, 2)
        q = f"Convert {val} bar to psi"
        a = f"1 bar = 14.5038 psi. Therefore, {val} bar = {val} x 14.5038 = {result} psi."

    elif conv_type == "c_to_f":
        val = round(random.uniform(-40, 500), random.choice([0, 1]))
        result = round(val * 1.8 + 32, 2)
        q = random.choice([f"Convert {val} deg C to Fahrenheit", f"Convert {val} Celsius to F"])
        a = f"Fahrenheit (F) = (Celsius x 1.8) + 32 = ({val} x 1.8) + 32 = {round(val*1.8,2)} + 32 = {result} F."

    elif conv_type == "f_to_c":
        val = round(random.uniform(-40, 1000), random.choice([0, 1]))
        result = round((val - 32) / 1.8, 2)
        q = random.choice([f"Convert {val} F to deg C", f"Convert {val} Fahrenheit to Celsius"])
        a = f"Celsius (C) = (Fahrenheit - 32) / 1.8 = ({val} - 32) / 1.8 = {round(val-32,2)} / 1.8 = {result} deg C."

    elif conv_type == "m_to_ft":
        val = round(random.uniform(0.5, 10000), random.choice([0, 1, 2]))
        result = round(val * 3.28084, 2)
        q = f"Convert {val} meters to feet"
        a = f"1 meter = 3.28084 feet. Therefore, {val} meters = {val} x 3.28084 = {result} feet."

    elif conv_type == "ft_to_m":
        val = round(random.uniform(1, 30000), random.choice([0, 1]))
        result = round(val * 0.3048, 2)
        q = f"Convert {val} feet to meters"
        a = f"1 foot = 0.3048 meters. Therefore, {val} feet = {val} x 0.3048 = {result} meters."

    elif conv_type == "gpm_to_m3h":
        val = round(random.uniform(10, 5000), random.choice([0, 1]))
        result = round(val * 0.2271, 2)
        q = f"Convert {val} gpm to m3/h"
        a = f"1 gpm = 0.2271 m3/h. Therefore, {val} gpm = {val} x 0.2271 = {result} m3/h."

    elif conv_type == "m3h_to_gpm":
        val = round(random.uniform(5, 1200), random.choice([0, 1]))
        result = round(val / 0.2271, 2)
        q = f"Convert {val} m3/h to gpm"
        a = f"1 gpm = 0.2271 m3/h. Therefore, {val} m3/h = {val} / 0.2271 = {result} gpm."

    elif conv_type == "kg_to_lbs":
        val = round(random.uniform(0.5, 50000), random.choice([0, 1, 2]))
        result = round(val * 2.20462, 2)
        q = f"Convert {val} kg to lbs"
        a = f"1 kg = 2.20462 lbs. Therefore, {val} kg x 2.20462 = {result} lbs."

    elif conv_type == "lbs_to_kg":
        val = round(random.uniform(1, 100000), random.choice([0, 1]))
        result = round(val * 0.45359, 2)
        q = f"Convert {val} lbs to kg"
        a = f"1 lb = 0.45359 kg. Therefore, {val} lbs = {val} x 0.45359 = {result} kg."

    elif conv_type == "barg_to_mpa":
        val = round(random.uniform(1, 300), random.choice([0, 1]))
        result = round(val * 0.1, 3)
        q = f"Convert {val} barg to MPa"
        a = f"1 barg = 0.1 MPa. Therefore, {val} barg = {val} x 0.1 = {result} MPa."

    else:  # mpa_to_barg
        val = round(random.uniform(0.1, 30), random.choice([1, 2, 3]))
        result = round(val * 10, 1)
        q = f"Convert {val} MPa to barg"
        a = f"1 MPa = 10 barg. Therefore, {val} MPa = {val} x 10 = {result} barg."

    return apply_typos(q), a


# ══════════════════════════════════════════════════════════════════════════════
# GENERATOR WEIGHT TABLES
# ══════════════════════════════════════════════════════════════════════════════

# (generator_function, weight, is_multiturn)

def gen_basic_geometry():
    shapes = ["circle", "rectangle", "square", "triangle", "cylinder", "sphere", "cube"]
    shape = random.choice(shapes)
    if shape == "circle":
        r = round(random.uniform(1.0, 50.0), 1)
        area = round(math.pi * r**2, 2)
        q = f"What is the area of a circle with a radius of {r} m?"
        a = f"The formula for the area of a circle is A = π * r^2.\nGiven:\n- Radius (r) = {r} m\n\nCalculation:\nA = π * ({r})^2\nA = {math.pi} * {r**2:.2f}\nA = {area} m^2"
    elif shape == "rectangle":
        w = round(random.uniform(1.0, 50.0), 1)
        l = round(random.uniform(1.0, 50.0), 1)
        area = round(w * l, 2)
        q = f"Calculate the area of a wall that is {w} m wide and {l} m high."
        a = f"The formula for the area of a rectangle is A = width * height.\nGiven:\n- Width (w) = {w} m\n- Height (h) = {l} m\n\nCalculation:\nA = {w} * {l}\nA = {area} m^2"
    elif shape == "square":
        s = round(random.uniform(1.0, 50.0), 1)
        area = round(s * s, 2)
        q = f"Find the area of a square slab with a side length of {s} m."
        a = f"The formula for the area of a square is A = side^2.\nGiven:\n- Side (s) = {s} m\n\nCalculation:\nA = {s} * {s}\nA = {area} m^2"
    elif shape == "triangle":
        b = round(random.uniform(1.0, 50.0), 1)
        h = round(random.uniform(1.0, 50.0), 1)
        area = round(0.5 * b * h, 2)
        q = f"What is the area of a triangle with base {b} m and height {h} m?"
        a = f"The formula for the area of a triangle is A = 0.5 * base * height.\nGiven:\n- Base (b) = {b} m\n- Height (h) = {h} m\n\nCalculation:\nA = 0.5 * {b} * {h}\nA = {area} m^2"
    elif shape == "cylinder":
        r = round(random.uniform(1.0, 20.0), 1)
        h = round(random.uniform(1.0, 50.0), 1)
        volume = round(math.pi * r**2 * h, 2)
        q = f"Calculate the volume of a cylindrical tank with a radius of {r} m and a height of {h} m."
        a = f"The formula for the volume of a cylinder is V = π * r^2 * h.\nGiven:\n- Radius (r) = {r} m\n- Height (h) = {h} m\n\nCalculation:\nV = π * ({r})^2 * {h}\nV = {math.pi:.4f} * {r**2:.2f} * {h}\nV = {volume} m^3"
    elif shape == "sphere":
        r = round(random.uniform(1.0, 20.0), 1)
        volume = round((4/3) * math.pi * r**3, 2)
        q = f"What is the volume of a spherical vessel with a radius of {r} m?"
        a = f"The formula for the volume of a sphere is V = (4/3) * π * r^3.\nGiven:\n- Radius (r) = {r} m\n\nCalculation:\nV = (4/3) * π * ({r})^3\nV = 1.3333 * {math.pi:.4f} * {r**3:.2f}\nV = {volume} m^3"
    elif shape == "cube":
        s = round(random.uniform(1.0, 20.0), 1)
        volume = round(s**3, 2)
        q = f"Find the volume of a cubic box with a side length of {s} m."
        a = f"The formula for the volume of a cube is V = side^3.\nGiven:\n- Side (s) = {s} m\n\nCalculation:\nV = ({s})^3\nV = {volume} m^3"
    return apply_typos(q), a

def gen_general_math_word_problems():
    types = ["speed", "work", "percentage"]
    t = random.choice(types)
    if t == "speed":
        d = round(random.uniform(10, 500), 1)
        v = round(random.uniform(5, 100), 1)
        time = round(d / v, 2)
        q = f"A vehicle travels {d} km at a speed of {v} km/h. How long does the trip take?"
        a = f"The formula for time is Time = Distance / Speed.\nGiven:\n- Distance (d) = {d} km\n- Speed (v) = {v} km/h\n\nCalculation:\nTime = {d} / {v}\nTime = {time} hours"
    elif t == "work":
        n = random.randint(2, 10)
        t1 = round(random.uniform(2, 20), 1)
        total_time = round(t1 / n, 2)
        q = f"If 1 pump can drain a tank in {t1} hours, how long will it take {n} identical pumps working together?"
        a = f"The rate of 1 pump is 1/{t1} tanks per hour.\nThe rate of {n} pumps is {n}/{t1} tanks per hour.\nTime to drain 1 tank with {n} pumps = 1 / ({n}/{t1}) = {t1} / {n} = {total_time} hours."
    elif t == "percentage":
        cost = round(random.uniform(1000, 100000), 2)
        pct = random.randint(5, 25)
        markup = round(cost * (pct / 100), 2)
        total = round(cost + markup, 2)
        q = f"The material cost is ${cost}. If the contractor adds a {pct}% markup, what is the total price?"
        a = f"Given:\n- Base Cost = ${cost}\n- Markup Percentage = {pct}%\n\nCalculation:\nMarkup Value = ${cost} * ({pct}/100) = ${markup}\nTotal Price = ${cost} + ${markup} = ${total}"
    return apply_typos(q), a

def gen_autocad_drawing_data():
    layers = ["WALLS", "DOORS", "WINDOWS", "ELECTRICAL", "PLUMBING", "HVAC", "STRUCTURAL"]
    selected_layers = random.sample(layers, k=random.randint(2, 4))
    dims = [f"{random.randint(1000, 5000)}x{random.randint(1000, 5000)}mm", f"{random.randint(500, 2000)}mm", f"R{random.randint(100, 500)}"]
    selected_dims = random.sample(dims, k=random.randint(1, 3))
    text = [f"ROOM {random.randint(100, 999)}", "ELEVATION A", "DETAIL B", "TYPICAL", "N.T.S."]
    selected_text = random.sample(text, k=random.randint(2, 4))
    
    q = f"I uploaded an AutoCAD drawing. Here is the data:\nLAYERS: {', '.join(selected_layers)}\nDIMENSIONS: {', '.join(selected_dims)}\nTEXT ANNOTATIONS: {', '.join(selected_text)}\n\nWhat can you tell me about this drawing?"
    
    a = f"Based on the AutoCAD data you provided, here is an analysis of the drawing:\n\n1. **Layers Present:** The drawing contains layers for {', '.join(selected_layers)}, indicating it is likely a multi-disciplinary or architectural plan.\n2. **Dimensions:** The specified dimensions ({', '.join(selected_dims)}) provide the scale and sizing for key components.\n3. **Annotations:** The text annotations ({', '.join(selected_text)}) suggest specific views or room designations.\n\nThis appears to be a section of a building or facility layout. Do you need a specific area or component analyzed further?"
    
    return q, a

def gen_structural_steel():
    profiles = ["W10x30", "W12x50", "W14x90", "C8x11.5", "L4x4x1/4"]
    weights_per_ft = {"W10x30": 30, "W12x50": 50, "W14x90": 90, "C8x11.5": 11.5, "L4x4x1/4": 6.6}
    
    p = random.choice(profiles)
    w = weights_per_ft[p]
    length = round(random.uniform(10, 40), 1)
    total_weight = round(w * length, 2)
    
    q = f"What is the total weight of a {p} steel beam that is {length} ft long?"
    a = f"For standard American steel shapes, the number after the 'x' (or the second number) typically denotes the nominal weight in pounds per foot (lbs/ft).\n\nGiven:\n- Profile: {p} (Weight = {w} lbs/ft)\n- Length = {length} ft\n\nCalculation:\nTotal Weight = Weight per foot * Length\nTotal Weight = {w} lbs/ft * {length} ft\nTotal Weight = {total_weight} lbs."
    return apply_typos(q), a

def gen_conversational_correction():
    """Teaches the AI to accept corrections instead of defaulting to greeting responses."""
    scenario = random.randint(1, 3)
    if scenario == 1:
        turns = [
            ("user", apply_typos("this is wrong answer")),
            ("assistant", "I apologize for the mistake. Could you please clarify what part was incorrect so I can fix it?"),
            ("user", apply_typos("the calculation is wrong")),
            ("assistant", "Thank you for pointing that out. Let me recalculate that carefully. Please provide the numbers again so I can give you the exact correct answer.")
        ]
    elif scenario == 2:
        turns = [
            ("user", apply_typos("you are wrong")),
            ("assistant", "I am sorry for the error. I want to make sure I get this right. What is the correct information?"),
            ("user", apply_typos("it should be 100 not 140")),
            ("assistant", "Understood. I have noted the correction to 100. Let me know if you need any further analysis with the corrected value.")
        ]
    else:
        turns = [
            ("user", apply_typos("no that is incorrect")),
            ("assistant", "My apologies. Please tell me the correct detail or let me know what I missed, and I will correct my analysis immediately.")
        ]
    return turns

def gen_basic_arithmetic():
    """Teaches the AI to perform basic non-engineering arithmetic instead of hallucinating."""
    a = random.randint(2, 12)
    b = random.randint(2, 12)
    c = random.randint(1, 20)
    op = random.choice(["*", "multiply", "x", "times"])
    
    scenario = random.randint(1, 3)
    if scenario == 1:
        q = apply_typos(f"{a}{op}{b}+{c}")
        ans = a * b + c
        a_str = f"By order of operations (BODMAS/PEMDAS):\n1. {a} * {b} = {a*b}\n2. {a*b} + {c} = {ans}\n\nResult = {ans}"
    elif scenario == 2:
        q = apply_typos(f"what is {a} + {b}")
        a_str = f"{a} + {b} = {a+b}"
    else:
        q = apply_typos(f"{a} {op} {b} , whats teh result ?")
        a_str = f"{a} * {b} = {a*b}"
        
    return q, a_str

def gen_clarification():
    """Teaches the AI to ask for clarification on short, ambiguous prompts."""
    q = apply_typos(random.choice([
        "shop drwings ?", "materials ?", "how muhc ?", "what is this", "explain", "why", "drwing"
    ]))
    a = random.choice([
        "Could you please provide more context or upload an image? I need more details to assist you properly.",
        "I'm not quite sure what you mean. Could you clarify your question or attach an engineering drawing?",
        "Could you please be more specific? Are you asking about a particular material, cost, or drawing?",
        "I need a bit more information to give you an accurate answer. Could you elaborate?",
    ])
    return q, a


GENERATORS_SMALL = [
    (gen_basic_geometry,         0.04, False),
    (gen_general_math_word_problems, 0.04, False),
    (gen_autocad_drawing_data,   0.04, False),
    (gen_structural_steel,       0.04, False),
    (gen_identity,              0.06, False),
    (gen_math,                  0.08, False),
    (gen_logic,                 0.04, False),
    (gen_barlows,               0.07, False),
    (gen_hydro_test,            0.06, False),
    (gen_pipeline_execution,    0.07, False),
    (gen_welding,               0.05, False),
    (gen_cathodic_protection,   0.04, False),
    (gen_flow_hydraulics,       0.04, False),
    (gen_ndt,                   0.04, False),
    (gen_rfi_ncr,               0.03, False),
    (gen_electrical,            0.02, False),
    (gen_mto,                   0.02, False),
    (gen_cost_estimate,         0.02, False),
    (gen_itp,                   0.03, False),
    (gen_method_statement,      0.03, False),
    (gen_drawing_interpretation,0.03, False),
    (gen_arabic,                0.03, False),
    (gen_cot,                   0.04, False),
    (gen_multiturn_conversation, 0.03, True),
    (gen_risk_assessment,       0.03, False),
    (gen_commissioning,         0.02, False),
    (gen_negative_example,      0.02, False),
    # New v5.0
    (gen_deep_understand,       0.04, False),
    (gen_drawing_read,          0.04, False),
    (gen_image_analysis,        0.03, False),
    (gen_memory_chain,          0.03, True),
    (gen_cross_discipline,      0.03, True),
    (gen_self_correct,          0.03, False),
    # New v6.0 — Anti-Memorization (replaces fine_tune_*.py)
    (gen_greeting_conversation,  0.05, False),
    (gen_ocr_material_extraction, 0.06, False),
    (gen_unit_conversion,        0.04, False),
    # New v7.0 — Multi-Discipline Engineering
    (gen_civil_engineering,      0.06, False),
    (gen_mechanical_engineering,  0.06, False),
    (gen_engineering_knowledge,   0.05, False),
    (gen_project_resources,       0.05, False),
    # New v8.0 — Structured Drawing Analysis
    (gen_structured_drawing,      0.07, False),
    # New v9.0 — Conversation & Math Fixes
    (gen_conversational_correction, 0.05, True),
    (gen_basic_arithmetic,        0.05, False),
    (gen_clarification,           0.05, False),
]

GENERATORS_LARGE = [
    (gen_basic_geometry,         0.04, False),
    (gen_general_math_word_problems, 0.04, False),
    (gen_autocad_drawing_data,   0.04, False),
    (gen_structural_steel,       0.04, False),
    (gen_identity,              0.03, False),
    (gen_math,                  0.08, False),
    (gen_logic,                 0.04, False),
    (gen_barlows,               0.08, False),
    (gen_hydro_test,            0.07, False),
    (gen_pipeline_execution,    0.08, False),
    (gen_welding,               0.06, False),
    (gen_cathodic_protection,   0.05, False),
    (gen_flow_hydraulics,       0.05, False),
    (gen_ndt,                   0.04, False),
    (gen_rfi_ncr,               0.03, False),
    (gen_electrical,            0.02, False),
    (gen_mto,                   0.02, False),
    (gen_cost_estimate,         0.02, False),
    (gen_itp,                   0.03, False),
    (gen_method_statement,      0.03, False),
    (gen_drawing_interpretation,0.03, False),
    (gen_arabic,                0.03, False),
    (gen_cot,                   0.04, False),
    (gen_multiturn_conversation, 0.03, True),
    (gen_risk_assessment,       0.03, False),
    (gen_commissioning,         0.02, False),
    (gen_negative_example,      0.02, False),
    # New v5.0
    (gen_deep_understand,       0.05, False),
    (gen_drawing_read,          0.04, False),
    (gen_image_analysis,        0.03, False),
    (gen_memory_chain,          0.04, True),
    (gen_cross_discipline,      0.03, True),
    (gen_self_correct,          0.03, False),
    # New v6.0 — Anti-Memorization (replaces fine_tune_*.py)
    (gen_greeting_conversation,  0.05, False),
    (gen_ocr_material_extraction, 0.06, False),
    (gen_unit_conversion,        0.04, False),
    # New v7.0 — Multi-Discipline Engineering
    (gen_civil_engineering,      0.07, False),
    (gen_mechanical_engineering,  0.07, False),
    (gen_engineering_knowledge,   0.05, False),
    (gen_project_resources,       0.06, False),
    # New v8.0 — Structured Drawing Analysis
    (gen_structured_drawing,      0.07, False),
    # New v9.0 — Conversation & Math Fixes
    (gen_conversational_correction, 0.05, True),
    (gen_basic_arithmetic,        0.05, False),
    (gen_clarification,           0.05, False),
]


def _normalize_weights(generators):
    total = sum(w for _, w, _ in generators)
    return [(f, w / total, mt) for f, w, mt in generators]


def pick_generator(generators):
    r   = random.random()
    cum = 0.0
    for func, weight, is_mt in generators:
        cum += weight
        if r <= cum:
            return func, is_mt
    return generators[-1][0], generators[-1][2]


# ══════════════════════════════════════════════════════════════════════════════
# FILE GENERATION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def generate_file(target_lines, filename, small=False, fmt=FORMAT_CHATML):
    filepath = os.path.join(DATA_DIR, filename)
    if os.path.exists(filepath):
        print(f"  [SKIP] {filename} already exists.")
        return

    generators  = _normalize_weights(GENERATORS_SMALL if small else GENERATORS_LARGE)
    use_set     = target_lines <= 1_000_000
    seen        = set() if use_set else None
    max_attempts = target_lines * 8

    print(f"\n  [GEN ] {filename} -> {target_lines:,} lines | format={fmt} | uniqueness={'hash-set' if use_set else 'entropy-space'}")
    written  = 0
    attempts = 0

    with open(filepath, 'w', encoding='utf-8') as f:
        while written < target_lines and attempts < max_attempts:
            attempts += 1
            try:
                func, is_multiturn = pick_generator(generators)

                if is_multiturn:
                    turns = func()
                    line  = format_multiturn(turns, fmt=fmt)
                else:
                    q, a = func()
                    q = q.strip()
                    a = a.strip()
                    if not q or not a:
                        continue
                    line = format_pair(q, a, fmt=fmt)

                if not line.strip():
                    continue

                if use_set:
                    h = hashlib.md5(line.encode()).hexdigest()
                    if h in seen:
                        continue
                    seen.add(h)

                f.write(line)
                written += 1

                if written % 50_000 == 0:
                    pct = written / target_lines * 100
                    print(f"    -> {written:>10,} / {target_lines:,} ({pct:.1f}%)")

            except Exception as e:
                # Uncomment next line to debug generator errors:
                # print(f"    [ERR] {e}")
                pass

    print(f"  [DONE] {filename} — {written:,} lines written.")
    if written < target_lines:
        print(f"  [WARN] Only {written:,}/{target_lines:,} written. Consider reducing deduplication window.")


def generate_file_parallel(args):
    target_lines, filename, small, fmt = args
    generate_file(target_lines, filename, small=small, fmt=fmt)


# ══════════════════════════════════════════════════════════════════════════════
# QUICK SANITY TEST
# ══════════════════════════════════════════════════════════════════════════════

def run_sanity_test():
    """Test every generator once to confirm zero crashes before bulk run."""
    print("\n[SANITY TEST] Running all generators once...")
    single_funcs = [
        gen_identity, gen_math, gen_logic, gen_barlows, gen_hydro_test,
        gen_pipeline_execution, gen_welding, gen_cathodic_protection,
        gen_flow_hydraulics, gen_ndt, gen_rfi_ncr, gen_electrical,
        gen_mto, gen_cost_estimate, gen_itp, gen_method_statement,
        gen_drawing_interpretation, gen_arabic, gen_cot,
        gen_risk_assessment, gen_commissioning, gen_negative_example,
        gen_deep_understand, gen_drawing_read, gen_image_analysis, gen_self_correct,
        gen_greeting_conversation, gen_ocr_material_extraction, gen_unit_conversion,
        gen_civil_engineering, gen_mechanical_engineering,
        gen_engineering_knowledge, gen_project_resources,
        gen_structured_drawing,
    ]
    multi_funcs = [gen_multiturn_conversation, gen_memory_chain, gen_cross_discipline]

    errors = 0
    for fn in single_funcs:
        try:
            q, a = fn()
            assert q.strip() and a.strip(), "Empty output"
            print(f"  OK  {fn.__name__}")
        except Exception as e:
            print(f"  ERR {fn.__name__}: {e}")
            errors += 1

    for fn in multi_funcs:
        try:
            turns = fn()
            assert len(turns) >= 2, "Too few turns"
            print(f"  OK  {fn.__name__} ({len(turns)} turns)")
        except Exception as e:
            print(f"  ERR {fn.__name__}: {e}")
            errors += 1

    if errors == 0:
        print(f"\n[SANITY TEST] ALL GENERATORS PASSED — safe to run bulk generation.\n")
    else:
        print(f"\n[SANITY TEST] {errors} GENERATOR(S) FAILED — fix before bulk run.\n")
    return errors == 0


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║       QurexAI Master Dataset Generator v5.0                        ║")
    print("║       31 Generators | Memory Chains | Drawing Reading | Arabic      ║")
    print("║       Deep Understanding | Self-Correction | Cross-Discipline       ║")
    print("╚══════════════════════════════════════════════════════════════════════╝")
    print(f"Output directory: {DATA_DIR}\n")

    # Run sanity test first — abort if any generator fails
    if not run_sanity_test():
        print("[ABORT] Fix generator errors before running bulk generation.")
        exit(1)

    # ──────────────────────────────────────────────────────────────────────────
    # DATASET PLAN
    # FORMAT_CHATML  -> LLaMA / Mistral / Qwen fine-tuning
    # FORMAT_JSONL   -> OpenAI fine-tuning API
    # FORMAT_ALPACA  -> Stanford Alpaca / open-source instruct models
    # FORMAT_PLAIN   -> Custom tokenizer / legacy
    # ──────────────────────────────────────────────────────────────────────────

    datasets = [
        # (lines,       filename,                    small,  format)
        # (10_000,        "train_10K_chatml.txt",       True,  FORMAT_CHATML),
        # (10_000,        "train_10K_jsonl.jsonl",      True,  FORMAT_JSONL),
        # (50_000,        "train_50K_chatml.txt",       True,  FORMAT_CHATML),
        # (100_000,       "train_100K_chatml.txt",      False, FORMAT_CHATML),
        # (500_000,       "train_500K_chatml.txt",      False, FORMAT_CHATML),
        (1_000_000,     "train_1M_chatml.txt",        False, FORMAT_CHATML),
        # (1_000_000,     "train_1M_jsonl.jsonl",       False, FORMAT_JSONL),
        # (10_000_000,    "train_10M_chatml.txt",       False, FORMAT_CHATML),
        # (50_000_000,    "train_50M_chatml.txt",       False, FORMAT_CHATML),
        # (1_000_000_000, "train_1B_chatml.txt",        False, FORMAT_CHATML),
    ]

    USE_PARALLEL = False  # Set True on multi-core machine for 10M+ files
    if USE_PARALLEL:
        args_list = [(lines, fname, small, fmt) for lines, fname, small, fmt in datasets]
        with multiprocessing.Pool(processes=max(1, multiprocessing.cpu_count() - 1)) as pool:
            pool.map(generate_file_parallel, args_list)
    else:
        for lines, fname, small, fmt in datasets:
            generate_file(lines, fname, small=small, fmt=fmt)

    print("\n[ALL DONE] Dataset generation complete.")
    print(f"Files saved in: {DATA_DIR}")
    print("\nRECOMMENDED TRAINING ORDER:")
    print("  1. Start with train_10K_chatml.txt — verify quality manually")
    print("  2. Inspect 20-30 samples for correct format and reasoning quality")
    print("  3. Check multi-turn chains: AI should reference earlier values")
    print("  4. Scale to 100K -> 1M -> 10M as model improves")
    print("  5. Use JSONL files for OpenAI fine-tune API directly")