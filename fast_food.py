"""Section 3: Fast Food - answers to 10 questions.
Needs: pip install pandas
Run:   python fast_food.py   (keep fastfood.csv in the same folder)
"""
import numpy as np
import pandas as pd

FILE = "fastfood.csv"
pd.set_option("display.width", 220)

def show(title, table):
    print(f"\n=== {title} ===")
    print(table.round(2).to_string())

def scale(s):                       # 0 = lowest, 1 = highest
    return (s - s.min()) / (s.max() - s.min())

# ---------------- Cleaning ----------------
d = pd.read_csv(FILE).drop_duplicates().copy()
for c in ["restaurant", "item"]:
    d[c] = d[c].str.strip().str.replace(r"\s+", " ", regex=True)

# Calories cannot be lower than calories from fat
d.loc[d.calories < d.cal_fat, "calories"] = np.nan

# The "salad" column says "Other" everywhere, so use the item name
d["restaurant"] = d.restaurant.replace(
    {"Mcdonalds": "McDonald's", "Arbys": "Arby's", "Chick Fil-A": "Chick-fil-A"})

is_salad = (d["item"].str.contains("salad", case=False)
            & ~d["item"].str.lower().str.contains("salad sandwich|salad flatbread"))
d["type"] = np.where(is_salad, "Salad", "Other")

nutrients = ["calories", "total_fat", "sugar", "sodium", "fiber", "protein",
             "vit_a", "vit_c"]
avg = d.groupby("restaurant")[nutrients].mean()

# ---------------- Questions ----------------
show("Q1. Items per restaurant", d.restaurant.value_counts())

show("Q2. Top 10 items by calories",
     d.sort_values(["calories", "total_fat"], ascending=False)
     .head(10)[["restaurant", "item", "calories"]])

show("Q3. Average calories", avg.calories.sort_values(ascending=False))
show("Q4. Average protein (g)", avg.protein.sort_values(ascending=False))
show("Q5. Average total fat (g)", avg.total_fat.sort_values(ascending=False))

show("Q6. Top 10 items by sugar",
     d.sort_values(["sugar", "calories"], ascending=False)
     .head(10)[["restaurant", "item", "sugar", "calories"]])

show("Q7. Salad vs other",
     d.groupby("type")[["calories", "total_fat", "total_carb", "protein"]].mean())

# Q8: low calories and high protein
v = d.dropna(subset=["calories", "protein"])
q = v.groupby("restaurant")[["calories", "protein"]].mean()
sums = v.groupby("restaurant")[["calories", "protein"]].sum()
q["protein_per_100cal"] = sums.protein / sums.calories * 100
lean = (v.calories <= 500) & (v.protein >= 25)
q["lean_share_%"] = lean.groupby(v.restaurant).mean() * 100
q["score"] = 100 * (0.5 * (1 - scale(q.calories)) + 0.5 * scale(q.protein))
show("Q8. Low calories + high protein",
     q.sort_values("protein_per_100cal", ascending=False))

# Q9: Health Risk Score (higher = less healthy)
risk_weights = {"calories": 0.20, "total_fat": 0.15, "sat_fat": 0.20,
                "trans_fat": 0.15, "cholesterol": 0.10, "sodium": 0.20}
r = d.dropna(subset=["calories"]).copy()
r["risk"] = 100 * sum(w * r[c] / r[c].max() for c, w in risk_weights.items())
show("Q9. 10 least healthy items",
     r.nlargest(10, "risk")[["restaurant", "item", *risk_weights, "risk"]])

# Q10: menu health score; (weight, True if a lower value is better)
weights = {"calories": (0.20, True), "total_fat": (0.15, True), "sugar": (0.10, True),
           "sodium": (0.20, True), "fiber": (0.15, False), "protein": (0.15, False),
           "vit": (0.05, False)}
a = avg.copy()
a["vit"] = a[["vit_a", "vit_c"]].mean(axis=1)
a["vit"] = a.vit.fillna(a.vit.median())        # Burger King has no vitamin data

def points(table, column, lower_is_better):
    s = scale(table[column])
    return 1 - s if lower_is_better else s

a["score"] = 100 * sum(w * points(a, c, low) for c, (w, low) in weights.items())
show("Q10. Healthiest menu ranking", a.sort_values("score", ascending=False))

# Sensitivity check: does the ranking change with another method?
equal = sum(points(a, c, low) for c, (w, low) in weights.items())
no_vit = sum(w * points(a, c, low) for c, (w, low) in weights.items() if c != "vit")
cols = ["calories", "total_fat", "sugar", "sodium", "fiber", "protein"]
s = d.dropna(subset=["calories"]).groupby("restaurant")[cols].sum()
per_cal = s.div(s.calories, axis=0)
per = sum(w * points(per_cal, c, low) for c, (w, low) in weights.items()
          if c not in ("calories", "vit"))
ranks = pd.DataFrame({"main": a.score, "equal_weights": equal,
                      "without_vitamins": no_vit, "per_calorie": per})
ranks = ranks.rank(ascending=False).astype(int).sort_values("main")
show("Q10. Rank under each method", ranks)
