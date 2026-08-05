import os
import random
from PIL import Image, ImageDraw, ImageFont
import json

base_dir = os.path.dirname(os.path.abspath(__file__))
vision_dir = os.path.join(base_dir, "data", "vision_dataset")
os.makedirs(vision_dir, exist_ok=True)

# Try to use a default font
try:
    font = ImageFont.truetype("arial.ttf", 20)
    large_font = ImageFont.truetype("arial.ttf", 30)
except IOError:
    font = ImageFont.load_default()
    large_font = font

PIPE_OD_MAP = {
    10: 273.0,
    12: 323.9,
    16: 406.4,
    24: 609.6
}

def generate_blueprint(image_id: int):
    # Create a white canvas (1024x1024)
    img = Image.new('RGB', (1024, 1024), color='white')
    draw = ImageDraw.Draw(img)
    
    # Draw a grid
    for x in range(0, 1024, 100):
        draw.line([(x, 0), (x, 1024)], fill=(220, 220, 220), width=1)
    for y in range(0, 1024, 100):
        draw.line([(0, y), (1024, y)], fill=(220, 220, 220), width=1)
        
    scenario = random.choice(["footing", "pipeline", "electrical", "mechanical"])
    query_type = random.choice(["basic", "qs", "resource", "qa_standards", "cost"])
    
    prompt = ""
    response = ""
    ocr_text = ""
    
    if scenario == "footing":
        # Draw a foundation layout
        draw.text((50, 50), "FOUNDATION PLAN", fill="black", font=large_font)
        
        footing_size_x = random.choice([2.0, 2.5, 3.0])
        footing_size_y = random.choice([2.0, 2.5, 3.0])
        rebar = random.choice(["T16", "T20", "T25"])
        concrete = random.choice(["C30", "C40"])
        
        # Draw footings
        n_footings = random.randint(2, 4)
        for i in range(n_footings):
            x0 = random.randint(100, 700)
            y0 = random.randint(150, 700)
            width = int(footing_size_x * 40)
            height = int(footing_size_y * 40)
            
            # Box
            draw.rectangle([x0, y0, x0+width, y0+height], outline="blue", width=3)
            # Cross lines
            draw.line([x0, y0, x0+width, y0+height], fill="blue", width=1)
            draw.line([x0, y0+height, x0+width, y0], fill="blue", width=1)
            
            draw.text((x0, y0 - 30), f"F{i+1}", fill="black", font=font)
            
        # Draw legend
        draw.rectangle([700, 800, 950, 950], outline="black", width=2)
        draw.text((710, 810), "NOTES:", fill="black", font=font)
        draw.text((710, 840), f"1. CONCRETE: {concrete}", fill="black", font=font)
        draw.text((710, 870), f"2. REBAR: {rebar}", fill="black", font=font)
        draw.text((710, 900), f"3. SIZE: {footing_size_x}m x {footing_size_y}m", fill="black", font=font)
        
        # Compute QS numbers
        footing_area = footing_size_x * footing_size_y
        footing_vol = footing_area * 0.6  # Assuming 0.6m depth
        total_vol = round(n_footings * footing_vol, 2)
        rebar_weight = round(total_vol * 120 / 1000, 3) # 120kg/m3 steel, in tons
        est_cost = round(total_vol * 850, 0)
        
        ocr_text = f"FOUNDATION PLAN NOTES: 1. CONCRETE: {concrete} 2. REBAR: {rebar} 3. SIZE: {footing_size_x}m x {footing_size_y}m " + " ".join([f"F{i+1}" for i in range(n_footings)])
        
        if query_type == "basic":
            prompts = [
                "Analyze this foundation plan. How many footings are there, what is their size, and what materials are used?",
                "What materials are specified in this drawing?",
                "Can you give me the dimensions and materials of the footings?"
            ]
            prompt = random.choice(prompts)
            response = f"Based on the visual layout, there are {n_footings} footings marked (F1 to F{n_footings}). According to the notes, the footings are {footing_size_x}m x {footing_size_y}m. The materials specified are {concrete} concrete and {rebar} reinforcement bars."
        
        elif query_type == "qs":
            prompt = "Can you calculate the concrete volume and rebar weight required for the footings in this plan?"
            response = (
                f"QUANTITY SURVEY (QS) CALCULATION:\n"
                f"- Footing Count: {n_footings} units\n"
                f"- Size: {footing_size_x}m x {footing_size_y}m x 0.6m (assumed depth)\n"
                f"- Concrete Grade: {concrete}\n"
                f"- Volume per Footing: {footing_size_x} x {footing_size_y} x 0.6 = {footing_vol:.2f} m3\n"
                f"- Total Concrete Volume: {n_footings} x {footing_vol:.2f} = {total_vol:.2f} m3\n"
                f"- Total Rebar Tonnage (assuming 120 kg/m3 steel density): {total_vol:.2f} m3 x 120 kg/m3 = {rebar_weight:.3f} Tons of {rebar} steel."
            )
            
        elif query_type == "resource":
            prompt = "Provide the total manpower, equipment, and timeframe required to execute the footing pouring job shown in the layout."
            response = (
                f"RESOURCE EXECUTION PLAN:\n"
                f"- MANPOWER:\n"
                f"  * 1x Construction Engineer\n"
                f"  * 1x QC Inspector (Civil)\n"
                f"  * 2x Carpenters (for formwork)\n"
                f"  * 2x Steel Fixers (for rebar cage fabrication)\n"
                f"  * 4x Helpers / Laborers\n"
                f"- EQUIPMENT:\n"
                f"  * 1x Excavator CAT 320 (for trench preparation)\n"
                f"  * 1x Transit Mixer (concrete delivery)\n"
                f"  * 1x Concrete Pump\n"
                f"  * 2x Concrete Vibrators\n"
                f"- CONSUMABLE ITEMS:\n"
                f"  * Plywood formwork boards (standard size)\n"
                f"  * Spacer blocks (50mm cover)\n"
                f"  * Curing compound / Hessians\n"
                f"  * Rebar tie wire\n"
                f"- DIESEL / FUEL CONSUMPTION: Approximately 90 Liters for excavator and pumping operations.\n"
                f"- TIMEFRAME: Total duration is 4 working days (1 day excavation & layout, 2 days steel fixing & formwork, 1 day pouring & curing)."
            )
            
        elif query_type == "qa_standards":
            prompt = "What Saudi Aramco standards apply to this footing foundation, and what are the QA testing requirements?"
            response = (
                f"QUALITY ASSURANCE & COMPLIANCE PLAN:\n"
                f"- APPLICABLE SAUDI ARAMCO STANDARDS:\n"
                f"  * SAES-Q-001 (Criteria for Design and Construction of Concrete Foundations)\n"
                f"  * SAES-A-114 (Concrete Materials and Structural Concrete)\n"
                f"- QA/QC INSPECTION & TESTING REQUIREMENTS:\n"
                f"  1. Pre-Pour Inspection: Verify excavation compaction, formwork alignment, and rebar spacing/cover clearances.\n"
                f"  2. Slump Test: Slump must be between 75mm and 125mm per Aramco specs.\n"
                f"  3. Concrete Temperature: Must be monitored and maintained below 32°C during placement.\n"
                f"  4. Compressive Strength Cylinder Casting: Cast 1 set of 3 cylinders for compressive strength testing at 7 days and 28 days.\n"
                f"  5. Curing: Continuous wet curing using wet hessian cover for a minimum of 7 days."
            )
            
        elif query_type == "cost":
            prompt = "What is the estimated cost and cost control plan for the foundation work in this drawing?"
            response = (
                f"COST CONTROL & ESTIMATION ANALYSIS:\n"
                f"- Theoretical Concrete Volume: {total_vol:.2f} m3\n"
                f"- Estimated Concrete Unit Rate (including materials, labor, formwork, and pumping): 850 SAR / m3\n"
                f"- Indicative Direct Cost: {total_vol:.2f} m3 x 850 SAR = {est_cost:,.0f} SAR\n"
                f"- COST CONTROL MEASURES:\n"
                f"  1. Concrete Waste Management: Limit concrete wastage to a maximum of 3% during pouring operations.\n"
                f"  2. Material Reconciliations: Reconcile bulk deliveries against theoretical drawing volumes daily.\n"
                f"  3. Cycle-time monitoring: Prevent transit mixer standby charges by scheduling concrete deliveries at precise 30-minute intervals."
            )
            
    elif scenario == "pipeline":
        # Draw a pipeline section
        draw.text((50, 50), "PIPELINE TIE-IN SECTION", fill="black", font=large_font)
        
        pipe_dia = random.choice([10, 12, 16, 24])
        weld_type = random.choice(["GTAW", "SMAW", "FCAW"])
        flange = random.choice(["Class 150", "Class 300", "Class 600"])
        
        # Draw Pipe 1
        draw.rectangle([100, 400, 450, 600], outline="black", width=5, fill=(240, 240, 240))
        # Draw Weld Joint
        draw.rectangle([450, 380, 480, 620], outline="red", width=3, fill=(255, 200, 200))
        # Draw Pipe 2
        draw.rectangle([480, 400, 830, 600], outline="black", width=5, fill=(240, 240, 240))
        # Draw Flange
        draw.rectangle([830, 350, 880, 650], outline="blue", width=4, fill=(200, 200, 255))
        
        # Draw annotations
        draw.line([465, 380, 465, 250], fill="black", width=2)
        draw.text((475, 230), f"WELD: {weld_type}", fill="black", font=font)
        
        draw.line([275, 400, 275, 300], fill="black", width=2)
        draw.text((285, 280), f"{pipe_dia}\" API 5L", fill="black", font=font)
        
        draw.line([855, 350, 855, 200], fill="black", width=2)
        draw.text((865, 180), f"FLANGE: {flange}", fill="black", font=font)
        
        # Compute pipeline stats
        pipe_od_mm = PIPE_OD_MAP[pipe_dia]
        weld_hours = 4 if pipe_dia < 16 else 8
        diesel_need = 30 if pipe_dia < 16 else 60
        est_cost = 8000 if pipe_dia < 16 else 15000
        
        ocr_text = f"PIPELINE TIE-IN SECTION WELD: {weld_type} {pipe_dia}\" API 5L FLANGE: {flange}"
        
        if query_type == "basic":
            prompts = [
                "Review this pipeline schematic. What is the pipe size, welding method, and flange rating shown in the diagram?",
                "What materials and equipment are shown in this tie-in plan?",
                "Identify the weld type and flange class."
            ]
            prompt = random.choice(prompts)
            response = f"Visually inspecting the diagram, it shows a {pipe_dia}\" API 5L pipe joined using a {weld_type} weld, connected to a {flange} rating flange."
            
        elif query_type == "qs":
            prompt = "What is the material quantity (pipes, flanges, welds) and dimensions specified in this pipeline tie-in layout?"
            response = (
                f"MATERIAL QUANTITIES & PIPELINE SPECS:\n"
                f"- Pipeline Size: {pipe_dia}-inch NPS\n"
                f"- Outside Diameter (OD): {pipe_od_mm} mm\n"
                f"- Material Grade: API 5L carbon steel\n"
                f"- Flange Count: 1x {pipe_dia}\" Flange (Rating: {flange})\n"
                f"- Weld Joint count: 1x Butt-Weld (Welding Method: {weld_type})\n"
                f"- Quantity of Pipe Sections: 2x API 5L pipe spools shown."
            )
            
        elif query_type == "resource":
            prompt = "Provide the execution resource requirements (manpower, equipment, consumables, fuel, and timeframe) for this pipeline tie-in section."
            response = (
                f"PIPELINE EXECUTION RESOURCE DETAILED LIST:\n"
                f"- MANPOWER:\n"
                f"  * 1x Piping / Welding Engineer\n"
                f"  * 1x QC Welding Inspector (AWS/CSWIP qualified)\n"
                f"  * 1x Qualified 6G Welder (Aramco certified)\n"
                f"  * 2x Pipe Fitters / Riggers\n"
                f"  * 2x Helpers\n"
                f"- EQUIPMENT:\n"
                f"  * 1x Diesel-driven Welding Machine (Miller 400 or equivalent)\n"
                f"  * 1x Portable Air Compressor (for pre-weld wire brushing & cleaning)\n"
                f"  * 1x Oxy-Acetylene cutting set (for bevel preparation)\n"
                f"- CONSUMABLE ITEMS:\n"
                f"  * E6010 / E7018 welding electrodes (approx. 5 kg total)\n"
                f"  * Grinding and cutting discs (4.5\")\n"
                f"  * Argon gas bottle (if root pass is GTAW)\n"
                f"  * Flange gasket and studs/bolts\n"
                f"- DIESEL / FUEL CONSUMPTION: {diesel_need} Liters of diesel for welding machine operations.\n"
                f"- TIMEFRAME: 2 working days (Day 1: Pipe beveling, alignment, fit-up, and root pass; Day 2: Filling, capping, visual check, and NDT clearance)."
            )
            
        elif query_type == "qa_standards":
            prompt = "Specify the Saudi Aramco standards and QA inspection requirements for the welding and flanges in this piping plan."
            response = (
                f"QUALITY ASSURANCE & QUALITY CONTROL SPECIFICATIONS:\n"
                f"- APPLICABLE SAUDI ARAMCO STANDARDS:\n"
                f"  * SAES-W-011 (Welding Requirements for Onplot Piping)\n"
                f"  * SAES-W-012 (Welding Requirements for Pipelines)\n"
                f"  * SAES-L-100 (Applicable Codes and Standards for Pressure Piping)\n"
                f"  * SAES-L-109 (Selection of Flanges, Studs, and Gaskets)\n"
                f"- QA/QC INSPECTION & NDT REQUIREMENTS:\n"
                f"  1. Fit-up Inspection: Verification of bevel angle (37.5°), root gap (1.6-3.2mm), and pipe misalignment (hi-lo < 1.6mm).\n"
                f"  2. Non-Destructive Testing (NDT): 100% Visual Testing (VT) + 100% Radiographic Testing (RT) or Phased Array UT (PAUT) of the butt weld.\n"
                f"  3. Hardness Testing: Required if pipeline service is sour (wet H2S) to ensure hardness stays below 22 HRC.\n"
                f"  4. Flange Bolt Tensioning: Cross-pattern torque tightening to SAES-L-109 specifications."
            )
            
        elif query_type == "cost":
            prompt = "What is the estimated cost and cost control approach for this pipeline tie-in job?"
            response = (
                f"PIPELINE TIE-IN COST CONTROL & BUDGET ANALYSIS:\n"
                f"- Fabrication & Installation Estimate: {est_cost:,.0f} SAR (including piping labor, fit-up, and welding)\n"
                f"- Consumables & NDT Testing Cost: 2,500 SAR\n"
                f"- Total Indicative Cost: {est_cost + 2500:,.0f} SAR\n"
                f"- COST CONTROL MEASURES:\n"
                f"  1. Welder Repair Rate Control: Monitor welder repair rate. If it exceeds 3% under SAES-W-011, the welder is suspended from production welding.\n"
                f"  2. Fit-up Pre-verification: Implement strict pre-weld fit-up sign-off to eliminate cut-outs and re-welds.\n"
                f"  3. Preheating control: Maintain preheat temperature above 10°C (or per WPS) to prevent hydrogen cracking, avoiding expensive repair cycles."
            )
            
    elif scenario == "electrical":
        draw.text((50, 50), "SINGLE LINE DIAGRAM (SLD)", fill="black", font=large_font)
        
        transformer_kva = random.choice(["500 kVA", "1000 kVA", "1500 kVA"])
        voltage = random.choice(["11kV / 415V", "33kV / 415V"])
        cable = random.choice(["3C x 185 sqmm XLPE", "4C x 240 sqmm XLPE"])
        
        # Draw high voltage line
        draw.line([(500, 150), (500, 300)], fill="black", width=5)
        # Draw transformer (overlapping circles)
        draw.ellipse([450, 300, 550, 400], outline="black", width=4)
        # Offset second circle
        draw.ellipse([450, 370, 550, 470], outline="black", width=4)
        # Draw low voltage line
        draw.line([(500, 470), (500, 600)], fill="black", width=5)
        # Draw switchgear busbar
        draw.line([(300, 600), (700, 600)], fill="black", width=8)
        
        draw.text((570, 370), f"TRANSFORMER: {transformer_kva}", fill="black", font=font)
        draw.text((570, 400), f"RATIO: {voltage}", fill="black", font=font)
        draw.text((520, 530), f"CABLE: {cable}", fill="black", font=font)
        
        # Compute electrical stats
        cable_m = random.randint(150, 500)
        est_cost = 35000 if "500 kVA" in transformer_kva else 55000
        
        ocr_text = f"SINGLE LINE DIAGRAM (SLD) TRANSFORMER: {transformer_kva} RATIO: {voltage} CABLE: {cable}"
        
        if query_type == "basic":
            prompts = [
                "What electrical equipment is shown in this SLD?",
                "List the transformer rating and cable specs from this diagram.",
                "Can you identify the components in this electrical layout?"
            ]
            prompt = random.choice(prompts)
            response = f"The diagram shows a {transformer_kva} transformer with a voltage ratio of {voltage}, connected via {cable} cables to the switchgear."
            
        elif query_type == "qs":
            prompt = "Provide the material list and quantities required for this electrical Single Line Diagram (SLD)."
            response = (
                f"ELECTRICAL QUANTITIES & MATERIAL LIST:\n"
                f"- Transformer unit: 1x {transformer_kva} Step-down Transformer (voltage ratio: {voltage})\n"
                f"- Feeder cable length: {cable_m} meters of {cable} copper conductor cable\n"
                f"- Switchgear section: 1x Switchgear busbar terminal connection\n"
                f"- Cable routing accessories: 150 meters of galvanized steel cable trays (450mm width) and 10x cable gland kits."
            )
            
        elif query_type == "resource":
            prompt = "Provide the manpower, equipment, consumables, and timeframe required to install and hook up the transformer and cable in this SLD."
            response = (
                f"ELECTRICAL EXECUTION RESOURCE PLAN:\n"
                f"- MANPOWER:\n"
                f"  * 1x Electrical Site Engineer\n"
                f"  * 1x QC Inspector (Electrical, Aramco SAP approved)\n"
                f"  * 3x Certified HV/LV Electricians\n"
                f"  * 4x Electrician Helpers / Riggers\n"
                f"- EQUIPMENT:\n"
                f"  * 1x Crane 25T (for lifting and positioning transformer)\n"
                f"  * 1x Hydraulic Cable Puller (winch)\n"
                f"  * 1x Insulation Tester (Megger 5kV)\n"
                f"- CONSUMABLE ITEMS:\n"
                f"  * Compression lugs and termination kits\n"
                f"  * Brass cable glands (IP66 rated)\n"
                f"  * Cable tray support channels (unistruts) and bolts\n"
                f"- DIESEL / FUEL CONSUMPTION: 50 Liters of diesel for crane and winch operations.\n"
                f"- TIMEFRAME: 3 working days (Day 1: Transformer erection & foundation anchoring; Day 2: Cable tray installation & cable pulling; Day 3: Termination, Megger testing, & loop checks)."
            )
            
        elif query_type == "qa_standards":
            prompt = "What Saudi Aramco electrical standards and QA/QC verification tests apply to this transformer and cable installation?"
            response = (
                f"ELECTRICAL QA/QC & COMPLIANCE PLAN:\n"
                f"- APPLICABLE SAUDI ARAMCO STANDARDS:\n"
                f"  * SAES-P-100 (Basic Electrical Requirements)\n"
                f"  * SAES-P-104 (Wiring Methods and Cable Sizing Specs)\n"
                f"  * SAES-P-114 (Power Transformers and Reactor Installations)\n"
                f"- QA/QC VERIFICATION TESTS:\n"
                f"  1. Insulation Resistance (Megger Test): Perform 5kV insulation test on the {cable} cable to ensure readings are > 1000 Megohms.\n"
                f"  2. Continuity Test: Perform conductor continuity checks on all cores.\n"
                f"  3. Transformer testing: Turns ratio (TTR), winding resistance, insulation resistance, and dielectric oil breakdown voltage tests.\n"
                f"  4. Earthing Check: Transformer body and cable tray system must be grounded with resistance to ground < 5 Ohms per SAES-P-100."
            )
            
        elif query_type == "cost":
            prompt = "What is the cost estimate and cost control plan for the electrical installation in this diagram?"
            response = (
                f"ELECTRICAL COST CONTROL ANALYSIS:\n"
                f"- Erection and Hookup Cost: {est_cost:,.0f} SAR (labor, engineering and tools)\n"
                f"- Cable laying & termination cost: 15,000 SAR\n"
                f"- Total Indicative Cost: {est_cost + 15000:,.0f} SAR\n"
                f"- COST CONTROL MEASURES:\n"
                f"  1. Cable Pulling Tension Limits: Monitor pulling tension to prevent cable stretch and internal core damage, avoiding high-cost replacements.\n"
                f"  2. Tray Routing Clash Detection: Pre-verify cable tray pathways to avoid routing conflicts with mechanical piping, minimizing design modification costs.\n"
                f"  3. Termination jointing control: Use certified jointing technicians to avoid termination blowouts and subsequent system outage costs."
            )
            
    elif scenario == "mechanical":
        draw.text((50, 50), "MECHANICAL EQUIPMENT LAYOUT", fill="black", font=large_font)
        
        pump_tag = random.choice(["P-101A", "P-205B", "P-3001"])
        capacity = random.choice(["500 GPM", "1000 GPM", "2500 GPM"])
        motor_kw = random.choice(["50 kW", "75 kW", "110 kW"])
        
        # Draw motor
        draw.rectangle([200, 400, 400, 600], outline="black", width=4, fill=(220, 220, 220))
        draw.text((250, 480), "MOTOR", fill="black", font=large_font)
        # Draw coupling
        draw.rectangle([400, 480, 450, 520], outline="black", width=3, fill="gray")
        # Draw pump (circle)
        draw.ellipse([450, 350, 700, 600], outline="black", width=4, fill=(200, 230, 255))
        draw.text((520, 460), "PUMP", fill="black", font=large_font)
        
        draw.line([300, 400, 300, 250], fill="black", width=2)
        draw.text((310, 230), f"RATING: {motor_kw}", fill="black", font=font)
        
        draw.line([575, 350, 575, 200], fill="black", width=2)
        draw.text((585, 180), f"TAG: {pump_tag}", fill="black", font=font)
        draw.text((585, 210), f"CAPACITY: {capacity}", fill="black", font=font)
        
        # Compute mechanical stats
        est_cost = 25000 if "50 kW" in motor_kw else 40000
        
        ocr_text = f"MECHANICAL EQUIPMENT LAYOUT MOTOR PUMP RATING: {motor_kw} TAG: {pump_tag} CAPACITY: {capacity}"
        
        if query_type == "basic":
            prompts = [
                "What mechanical equipment is shown in this layout?",
                "Extract the pump tag and motor rating from the drawing.",
                "List the mechanical specifications for this unit."
            ]
            prompt = random.choice(prompts)
            response = f"The layout displays a pump unit tagged {pump_tag} with a capacity of {capacity}. It is driven by a {motor_kw} motor."
            
        elif query_type == "qs":
            prompt = "What mechanical equipment, materials, and quantities are indicated on this equipment layout?"
            response = (
                f"MECHANICAL QUANTITIES & SPECIFICATIONS:\n"
                f"- Centrifugal Pump: 1x unit (Tag: {pump_tag}, Flow Capacity: {capacity})\n"
                f"- Driver Motor: 1x Electric Motor (Rating: {motor_kw})\n"
                f"- Shaft Coupling: 1x Flexible Spacer Coupling unit\n"
                f"- Supporting Skids: 1x Heavy-duty structural steel common baseplate."
            )
            
        elif query_type == "resource":
            prompt = "Provide the resource plan (manpower, equipment, consumables, diesel, and timeframe) for the installation and pre-commissioning of this pump unit."
            response = (
                f"MECHANICAL INSTALLATION RESOURCE PLAN:\n"
                f"- MANPOWER:\n"
                f"  * 1x Mechanical Engineer\n"
                f"  * 1x QC Inspector (Mechanical, Aramco certified)\n"
                f"  * 1x Lead Millwright Technician\n"
                f"  * 2x Rigging Technicians\n"
                f"  * 2x Mechanical Helpers\n"
                f"- EQUIPMENT:\n"
                f"  * 1x Mobile Crane 20T (for skid erection)\n"
                f"  * 1x Laser Shaft Alignment tool (Fixturlaser/Pruftechnik)\n"
                f"  * 1x Torque wrench kit\n"
                f"- CONSUMABLE ITEMS:\n"
                f"  * Precision stainless steel shims (various thicknesses)\n"
                f"  * Epoxy grout (non-shrink, Masterflow/Sikadur)\n"
                f"  * Coupling lubrication grease\n"
                f"- DIESEL / FUEL CONSUMPTION: 40 Liters of diesel for crane operations.\n"
                f"- TIMEFRAME: 3 working days (Day 1: Grouting & baseplate placement; Day 2: Pump & motor alignment; Day 3: Flange hook-up & pre-commissioning dry runs)."
            )
            
        elif query_type == "qa_standards":
            prompt = "Which Saudi Aramco standards apply to this pump installation, and what are the QA alignment check requirements?"
            response = (
                f"MECHANICAL QA/QC COMPLIANCE & STANDARDS PLAN:\n"
                f"- APPLICABLE SAUDI ARAMCO STANDARDS:\n"
                f"  * SAES-G-005 (Centrifugal Pumps Specification)\n"
                f"  * SAES-M-001 (Structural Design of Machinery Foundations)\n"
                f"  * Aramco Engineering Procedure SAEP-351 (Shaft Alignment Checks)\n"
                f"- QA/QC INSPECTION ALIGNMENT REQUIREMENTS:\n"
                f"  1. Grouting: Ensure baseplate void-free epoxy grouting per manufacturer specifications.\n"
                f"  2. Shaft Alignment: Laser alignment must achieve angular offset < 0.05 mm and parallel offset < 0.05 mm.\n"
                f"  3. Pipe Strain Verification: Dial indicators placed on coupling hubs must not show movement exceeding 0.05 mm in any direction when piping flanges are fully bolted to pump nozzles.\n"
                f"  4. Rotation Check: Verify direction of motor rotation before coupling the pump."
            )
            
        elif query_type == "cost":
            prompt = "Detail the installation cost estimate and cost control measures for this mechanical pump package."
            response = (
                f"MECHANICAL ERECTION COST & BUDGET CONTROL:\n"
                f"- Installation & Grouting Cost: {est_cost:,.0f} SAR (labor, crane, and grout materials)\n"
                f"- Precision alignment and pre-commissioning cost: 8,000 SAR\n"
                f"- Total Indicative Cost: {est_cost + 8000:,.0f} SAR\n"
                f"- COST CONTROL MEASURES:\n"
                f"  1. Pipe Strain Prevention: Avoid piping stress by performing nozzle fit-up check prior to bolting. Neglecting this causes bearing damage, leading to massive breakdown costs.\n"
                f"  2. Baseplate Leveling: Ensure precise leveling using jackscrews before grouting to prevent grout crack repair expenses.\n"
                f"  3. Alignment Tolerance Verification: Perform alignment accurately to avoid premature seal failure costs."
            )
            
    # Add random noise lines to simulate messy drawings
    for _ in range(5):
        x1, y1 = random.randint(0, 1024), random.randint(0, 1024)
        x2, y2 = random.randint(0, 1024), random.randint(0, 1024)
        draw.line([(x1, y1), (x2, y2)], fill=(200, 200, 200), width=1)
        
    filename = f"image_{image_id:05d}.jpg"
    img_path = os.path.join(vision_dir, filename)
    img.save(img_path, quality=85)
    
    prompt = f"I uploaded this engineering drawing. OCR text: {ocr_text}. {prompt}"
    
    return filename, prompt, response

def main():
    print("Generating 1,000 synthetic vision training images...")
    
    num_samples = 1000
    dataset_file = os.path.join(base_dir, "data", "train_vision_chatml.txt")
    
    with open(dataset_file, "w", encoding="utf-8") as f:
        for i in range(num_samples):
            filename, prompt, response = generate_blueprint(i)
            
            # Format as ChatML with the image tag
            f.write("<|im_start|>system\n")
            f.write("You are QurexAI, an expert engineering assistant with deep visual layout understanding. You can visually analyze 2D blueprints.<|im_end|>\n")
            
            f.write("<|im_start|>user\n")
            f.write(f"<image: {filename}>\n{prompt}<|im_end|>\n")
            
            f.write("<|im_start|>assistant\n")
            f.write(f"{response}<|im_end|>\n\n")
            
            if (i+1) % 100 == 0:
                print(f"Generated {i+1} images...")
                
    print(f"\n[DONE] Generated {num_samples} images and saved text to {dataset_file}")
    print("You can use this dataset to train the Vision Encoder!")

if __name__ == "__main__":
    main()
