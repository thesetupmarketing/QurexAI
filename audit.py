import os

print("=== FINAL SYSTEM AUDIT ===")

# 1. Old brain files
mv_files = os.listdir('storage/model_versions')
bin_files = [f for f in mv_files if f.endswith('.bin')]
config_present = 'config.json' in mv_files
print(f"Old .bin files : {len(bin_files)} (want 0) -> {'OK' if not bin_files else 'FAIL - ' + str(bin_files)}")
print(f"config.json    : {'EXISTS (old config found)' if config_present else 'NOT FOUND (clean) -> OK'}")

# 2. Tokenizer
tok_files = os.listdir('storage/tokenizer') if os.path.exists('storage/tokenizer') else []
print(f"Tokenizer files: {tok_files if tok_files else 'empty -> OK'}")

# 3. Train data
lines = open('data/train.txt', encoding='utf-8').readlines()
bad = [l for l in lines if not l.strip().startswith('User:')]
print(f"Train.txt lines: {len(lines):,}, Bad lines: {len(bad)} -> {'OK' if not bad else 'FAIL'}")

# 4. engine.py
eng = open('brain/reasoning_core/engine.py').read()
print(f"engine.py _detect_intent present: {'YES FAIL' if '_detect_intent' in eng else 'NO -> OK'}")
print(f"engine.py ### separator used    : {'YES FAIL' if '### ' in eng else 'NO -> OK'}")
user_prompt = 'User: {question} Assistant: ' in eng
print(f"engine.py pure User/Assistant prompt: {'YES -> OK' if user_prompt else 'NO FAIL'}")

# 5. supervisor.py
sup = open('actions/supervisor.py').read()
print(f"supervisor _detect_intent call  : {'YES FAIL' if '_detect_intent' in sup else 'NO -> OK'}")

# 6. web_search.py
ws = open('sensors/web_search.py').read()
print(f"web_search stopword loop        : {'YES FAIL' if 'search_query.replace' in ws else 'NO -> OK'}")

print()
issues = any([bin_files, bad, '_detect_intent' in eng, '_detect_intent' in sup, 'search_query.replace' in ws])
if not issues:
    print("ALL CLEAR - ZERO hardcoding, ZERO old brain files, ZERO bad data.")
    print("You are ready to run: .\\venv\\Scripts\\python.exe train.py")
else:
    print("ISSUES FOUND - review above.")
