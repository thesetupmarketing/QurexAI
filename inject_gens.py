import sys
import os
import re

file_path = r'd:\OWN AI\JunaidAI\generate_master_datasets.py'
with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

new_funcs = '''
def gen_basic_geometry():
    shapes = ["circle", "rectangle", "square", "triangle", "cylinder", "sphere", "cube"]
    shape = random.choice(shapes)
    if shape == "circle":
        r = round(random.uniform(1.0, 50.0), 1)
        area = round(math.pi * r**2, 2)
        q = f"What is the area of a circle with a radius of {r} m?"
        a = f"The formula for the area of a circle is A = π * r^2.\\nGiven:\\n- Radius (r) = {r} m\\n\\nCalculation:\\nA = π * ({r})^2\\nA = {math.pi} * {r**2:.2f}\\nA = {area} m^2"
    elif shape == "rectangle":
        w = round(random.uniform(1.0, 50.0), 1)
        l = round(random.uniform(1.0, 50.0), 1)
        area = round(w * l, 2)
        q = f"Calculate the area of a wall that is {w} m wide and {l} m high."
        a = f"The formula for the area of a rectangle is A = width * height.\\nGiven:\\n- Width (w) = {w} m\\n- Height (h) = {l} m\\n\\nCalculation:\\nA = {w} * {l}\\nA = {area} m^2"
    elif shape == "square":
        s = round(random.uniform(1.0, 50.0), 1)
        area = round(s * s, 2)
        q = f"Find the area of a square slab with a side length of {s} m."
        a = f"The formula for the area of a square is A = side^2.\\nGiven:\\n- Side (s) = {s} m\\n\\nCalculation:\\nA = {s} * {s}\\nA = {area} m^2"
    elif shape == "triangle":
        b = round(random.uniform(1.0, 50.0), 1)
        h = round(random.uniform(1.0, 50.0), 1)
        area = round(0.5 * b * h, 2)
        q = f"What is the area of a triangle with base {b} m and height {h} m?"
        a = f"The formula for the area of a triangle is A = 0.5 * base * height.\\nGiven:\\n- Base (b) = {b} m\\n- Height (h) = {h} m\\n\\nCalculation:\\nA = 0.5 * {b} * {h}\\nA = {area} m^2"
    elif shape == "cylinder":
        r = round(random.uniform(1.0, 20.0), 1)
        h = round(random.uniform(1.0, 50.0), 1)
        volume = round(math.pi * r**2 * h, 2)
        q = f"Calculate the volume of a cylindrical tank with a radius of {r} m and a height of {h} m."
        a = f"The formula for the volume of a cylinder is V = π * r^2 * h.\\nGiven:\\n- Radius (r) = {r} m\\n- Height (h) = {h} m\\n\\nCalculation:\\nV = π * ({r})^2 * {h}\\nV = {math.pi:.4f} * {r**2:.2f} * {h}\\nV = {volume} m^3"
    elif shape == "sphere":
        r = round(random.uniform(1.0, 20.0), 1)
        volume = round((4/3) * math.pi * r**3, 2)
        q = f"What is the volume of a spherical vessel with a radius of {r} m?"
        a = f"The formula for the volume of a sphere is V = (4/3) * π * r^3.\\nGiven:\\n- Radius (r) = {r} m\\n\\nCalculation:\\nV = (4/3) * π * ({r})^3\\nV = 1.3333 * {math.pi:.4f} * {r**3:.2f}\\nV = {volume} m^3"
    elif shape == "cube":
        s = round(random.uniform(1.0, 20.0), 1)
        volume = round(s**3, 2)
        q = f"Find the volume of a cubic box with a side length of {s} m."
        a = f"The formula for the volume of a cube is V = side^3.\\nGiven:\\n- Side (s) = {s} m\\n\\nCalculation:\\nV = ({s})^3\\nV = {volume} m^3"
    return apply_typos(q), a

def gen_general_math_word_problems():
    types = ["speed", "work", "percentage"]
    t = random.choice(types)
    if t == "speed":
        d = round(random.uniform(10, 500), 1)
        v = round(random.uniform(5, 100), 1)
        time = round(d / v, 2)
        q = f"A vehicle travels {d} km at a speed of {v} km/h. How long does the trip take?"
        a = f"The formula for time is Time = Distance / Speed.\\nGiven:\\n- Distance (d) = {d} km\\n- Speed (v) = {v} km/h\\n\\nCalculation:\\nTime = {d} / {v}\\nTime = {time} hours"
    elif t == "work":
        n = random.randint(2, 10)
        t1 = round(random.uniform(2, 20), 1)
        total_time = round(t1 / n, 2)
        q = f"If 1 pump can drain a tank in {t1} hours, how long will it take {n} identical pumps working together?"
        a = f"The rate of 1 pump is 1/{t1} tanks per hour.\\nThe rate of {n} pumps is {n}/{t1} tanks per hour.\\nTime to drain 1 tank with {n} pumps = 1 / ({n}/{t1}) = {t1} / {n} = {total_time} hours."
    elif t == "percentage":
        cost = round(random.uniform(1000, 100000), 2)
        pct = random.randint(5, 25)
        markup = round(cost * (pct / 100), 2)
        total = round(cost + markup, 2)
        q = f"The material cost is ${cost}. If the contractor adds a {pct}% markup, what is the total price?"
        a = f"Given:\\n- Base Cost = ${cost}\\n- Markup Percentage = {pct}%\\n\\nCalculation:\\nMarkup Value = ${cost} * ({pct}/100) = ${markup}\\nTotal Price = ${cost} + ${markup} = ${total}"
    return apply_typos(q), a

def gen_autocad_drawing_data():
    layers = ["WALLS", "DOORS", "WINDOWS", "ELECTRICAL", "PLUMBING", "HVAC", "STRUCTURAL"]
    selected_layers = random.sample(layers, k=random.randint(2, 4))
    dims = [f"{random.randint(1000, 5000)}x{random.randint(1000, 5000)}mm", f"{random.randint(500, 2000)}mm", f"R{random.randint(100, 500)}"]
    selected_dims = random.sample(dims, k=random.randint(1, 3))
    text = [f"ROOM {random.randint(100, 999)}", "ELEVATION A", "DETAIL B", "TYPICAL", "N.T.S."]
    selected_text = random.sample(text, k=random.randint(2, 4))
    
    q = f"I uploaded an AutoCAD drawing. Here is the data:\\nLAYERS: {', '.join(selected_layers)}\\nDIMENSIONS: {', '.join(selected_dims)}\\nTEXT ANNOTATIONS: {', '.join(selected_text)}\\n\\nWhat can you tell me about this drawing?"
    
    a = f"Based on the AutoCAD data you provided, here is an analysis of the drawing:\\n\\n1. **Layers Present:** The drawing contains layers for {', '.join(selected_layers)}, indicating it is likely a multi-disciplinary or architectural plan.\\n2. **Dimensions:** The specified dimensions ({', '.join(selected_dims)}) provide the scale and sizing for key components.\\n3. **Annotations:** The text annotations ({', '.join(selected_text)}) suggest specific views or room designations.\\n\\nThis appears to be a section of a building or facility layout. Do you need a specific area or component analyzed further?"
    
    return q, a

def gen_structural_steel():
    profiles = ["W10x30", "W12x50", "W14x90", "C8x11.5", "L4x4x1/4"]
    weights_per_ft = {"W10x30": 30, "W12x50": 50, "W14x90": 90, "C8x11.5": 11.5, "L4x4x1/4": 6.6}
    
    p = random.choice(profiles)
    w = weights_per_ft[p]
    length = round(random.uniform(10, 40), 1)
    total_weight = round(w * length, 2)
    
    q = f"What is the total weight of a {p} steel beam that is {length} ft long?"
    a = f"For standard American steel shapes, the number after the 'x' (or the second number) typically denotes the nominal weight in pounds per foot (lbs/ft).\\n\\nGiven:\\n- Profile: {p} (Weight = {w} lbs/ft)\\n- Length = {length} ft\\n\\nCalculation:\\nTotal Weight = Weight per foot * Length\\nTotal Weight = {w} lbs/ft * {length} ft\\nTotal Weight = {total_weight} lbs."
    return apply_typos(q), a

'''

content = content.replace('GENERATORS_SMALL = [', new_funcs + '\nGENERATORS_SMALL = [')

# Update lists
injections = '''    (gen_basic_geometry,         0.04, False),
    (gen_general_math_word_problems, 0.04, False),
    (gen_autocad_drawing_data,   0.04, False),
    (gen_structural_steel,       0.04, False),
'''

content = content.replace('GENERATORS_SMALL = [\n', 'GENERATORS_SMALL = [\n' + injections)
content = content.replace('GENERATORS_LARGE = [\n', 'GENERATORS_LARGE = [\n' + injections)

with open(file_path, 'w', encoding='utf-8') as f:
    f.write(content)
print('Generators injected successfully!')
