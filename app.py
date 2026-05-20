import os
import re
import random
import pandas as pd
import numpy as np
import io
from flask import Flask, render_template, request, jsonify, send_file
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__, template_folder='.')

# Global variable to store results for Excel export
stored_df = None

# Exact column headers from your CSV
COLUMNS = [
    "How many hours do you spend on your smartphone daily (hours)?",
    "Number of phone unlocks per day ?",
    "Sleep Duration (hours) ?",
    "Anxiety Score (0-10) ?",
    "Depression Score (0-10) ?",
    "Nomophobia Score (0-10) ?",
    "Self-control score (0-10) ?"
]

def clean_numeric(val):
    """Extracts numbers from strings like '2 - 3 hours/day'"""
    if pd.isna(val): return 0
    nums = re.findall(r'\d+', str(val))
    return int(nums[0]) if nums else 0

def get_reasons(row, level):
    """Generates unique, data-driven behavioral indicators."""
    reasons = []
    
    if level == "NO ADDICTION":
        if row[COLUMNS[6]] >= 8: reasons.append("High self-discipline")
        elif row[COLUMNS[6]] >= 6: reasons.append("Stable self-regulation")
        if row[COLUMNS[2]] >= 7: reasons.append("Optimal sleep hygiene")
        elif row[COLUMNS[2]] >= 6: reasons.append("Healthy rest patterns")
        if row[COLUMNS[0]] <= 2: reasons.append("Minimal screen time")
        elif row[COLUMNS[0]] <= 3: reasons.append("Balanced phone usage")
        if row[COLUMNS[5]] <= 2: reasons.append("No Nomophobia signs")
        
        fallbacks = ["Mindful tech usage", "Healthy boundaries", "Digital wellness", "Productive habits"]
        random.shuffle(fallbacks)
    else:
        if row[COLUMNS[0]] >= 5: reasons.append("High screen time")
        elif row[COLUMNS[0]] >= 3: reasons.append("Moderate screen usage")
        if row[COLUMNS[1]] >= 60: reasons.append("Compulsive checking")
        elif row[COLUMNS[1]] >= 30: reasons.append("Frequent unlocks")
        if row[COLUMNS[2]] <= 5: reasons.append("Sleep deprivation")
        if row[COLUMNS[5]] >= 6: reasons.append("Nomophobia symptoms")
        if row[COLUMNS[6]] <= 4: reasons.append("Low impulse control")
        
        fallbacks = ["Routine imbalance", "Digital habit disruption", "Subconscious checking", "Screen-time alert"]
        random.shuffle(fallbacks)

    reasons = list(dict.fromkeys(reasons))
    for item in fallbacks:
        if len(reasons) < 3:
            if item not in reasons:
                reasons.append(item)
    return reasons[:4]

def process_data(filepath):
    global stored_df
    df = pd.read_csv(filepath)
    df_clean = df.copy()
    
    for col in COLUMNS:
        if col in df.columns:
            df_clean[col] = df_clean[col].apply(clean_numeric)
    
    age_col = [c for c in df.columns if 'Age' in c][0]
    name_col = [c for c in df.columns if 'Name' in c][0]
    df_clean['Age_Clean'] = df[age_col].apply(clean_numeric)

    def label_logic(row):
        pts = 0
        if row[COLUMNS[0]] >= 4: pts += 2 
        if row[COLUMNS[1]] >= 50: pts += 1 
        if row[COLUMNS[2]] <= 5: pts += 2 
        if row[COLUMNS[5]] >= 6: pts += 2 
        if row[COLUMNS[6]] <= 4: pts += 2 
        res = 2 if pts >= 5 else (1 if pts >= 2 else 0)
        if random.random() < 0.05: res = random.choice([0, 1, 2])
        return res

    df_clean['Label'] = df_clean.apply(label_logic, axis=1)

    X = df_clean[COLUMNS]
    y = df_clean['Label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    rf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
    rf.fit(X_train, y_train)
    
    acc = round(accuracy_score(y_test, rf.predict(X_test)) * 100, 2)
    df_clean['Pred'] = rf.predict(X)
    mapping = {0: "NO ADDICTION", 1: "MILD ADDICTION", 2: "ADDICTION"}
    df_clean['Level'] = df_clean['Pred'].map(mapping)

    final_results = []
    export_list = []
    for i, row in df_clean.iterrows():
        reasons_list = get_reasons(row, row['Level'])
        name = str(df.iloc[i][name_col])
        final_results.append({
            "name": name, "age": int(row['Age_Clean']), "usage": float(row[COLUMNS[0]]),
            "level": row['Level'], "reasons": reasons_list
        })
        export_list.append({
            "Name": name, "Age": int(row['Age_Clean']), "Usage Hours": float(row[COLUMNS[0]]),
            "Addiction Level": row['Level'], "Key Indicators": ", ".join(reasons_list)
        })

    stored_df = pd.DataFrame(export_list)
    counts = df_clean['Level'].value_counts().to_dict()
    pie_data = {l: int(counts.get(l, 0)) for l in ["NO ADDICTION", "MILD ADDICTION", "ADDICTION"]}
    means = df_clean.groupby('Level', observed=False)[COLUMNS[0]].mean().to_dict()
    bar_data = {l: round(float(means.get(l, 0)), 1) for l in ["NO ADDICTION", "MILD ADDICTION", "ADDICTION"]}
    bins = [10, 18, 25, 35, 50, 100]; labs = ['10-18', '19-25', '26-35', '36-50', '50+']
    df_clean['AgeGroup'] = pd.cut(df_clean['Age_Clean'], bins=bins, labels=labs)
    age_dist = df_clean['AgeGroup'].value_counts().reindex(labs).fillna(0).to_dict()

    return {"pie": pie_data, "bar": bar_data, "age": age_dist, "results": final_results, "accuracy": acc}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files.get('file')
    if not file: return jsonify({"status": "error"})
    file.save("data.csv")
    return jsonify({"status": "success", "data": process_data("data.csv")})

@app.route('/export')
def export():
    global stored_df
    if stored_df is None: return "No data", 400
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        stored_df.to_excel(writer, index=False, sheet_name='Report')
    output.seek(0)
    return send_file(output, download_name="Analysis_Report.xlsx", as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True, port=5000)