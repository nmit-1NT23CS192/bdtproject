
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import plotly.express as px
import plotly
import json

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

app = Flask(__name__)

def create_sample_data():
    np.random.seed(42)
    occasions = ["Haldi", "Wedding", "Party", "Reception", "Festival", "Office", "Casual", "Engagement"]
    fabrics = ["Cotton", "Silk", "Banarasi Silk", "Georgette", "Chiffon", "Linen", "Organza", "Kanjivaram Silk"]
    colors = ["Yellow", "Red", "Pink", "Green", "Blue", "Maroon", "Gold", "White", "Purple", "Orange"]
    seasons = ["Summer", "Winter", "Monsoon", "Festive"]

    rows = []
    for i in range(250):
        occasion = np.random.choice(occasions)

        if occasion == "Wedding":
            fabric = np.random.choice(["Silk", "Banarasi Silk", "Kanjivaram Silk", "Organza"])
            price = np.random.randint(4500, 25000)
            purchases = np.random.randint(50, 260)
        elif occasion == "Haldi":
            fabric = np.random.choice(["Cotton", "Silk", "Georgette", "Chiffon"])
            price = np.random.randint(1200, 9000)
            purchases = np.random.randint(40, 210)
        elif occasion == "Party":
            fabric = np.random.choice(["Georgette", "Chiffon", "Organza", "Silk"])
            price = np.random.randint(1800, 14000)
            purchases = np.random.randint(35, 230)
        elif occasion == "Office":
            fabric = np.random.choice(["Cotton", "Linen"])
            price = np.random.randint(700, 4000)
            purchases = np.random.randint(20, 160)
        else:
            fabric = np.random.choice(fabrics)
            price = np.random.randint(800, 18000)
            purchases = np.random.randint(15, 220)

        color = "Yellow" if occasion == "Haldi" else np.random.choice(colors)

        rows.append({
            "saree_name": f"Saree Collection {i+1}",
            "occasion": occasion,
            "fabric": fabric,
            "color": color,
            "price": price,
            "rating": round(np.random.uniform(3.2, 5.0), 1),
            "purchases": purchases,
            "year": np.random.choice([2021, 2022, 2023, 2024, 2025]),
            "season": np.random.choice(seasons)
        })
    return pd.DataFrame(rows)

def clean_data(df):
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_").str.replace("-", "_")

    rename_map = {
        "name": "saree_name",
        "product_name": "saree_name",
        "material": "fabric",
        "fabric_material": "fabric",
        "event": "occasion",
        "cost": "price",
        "sales": "purchases",
        "sold": "purchases",
        "customer_rating": "rating"
    }
    df.rename(columns=rename_map, inplace=True)

    if "saree_name" not in df.columns:
        df["saree_name"] = ["Saree " + str(i + 1) for i in range(len(df))]
    if "occasion" not in df.columns:
        df["occasion"] = "Any Occasion"
    if "fabric" not in df.columns:
        df["fabric"] = "Cotton"
    if "color" not in df.columns:
        df["color"] = "Not Mentioned"
    if "price" not in df.columns:
        df["price"] = 1500
    if "rating" not in df.columns:
        df["rating"] = 4.0
    if "purchases" not in df.columns:
        df["purchases"] = 1
    if "year" not in df.columns:
        df["year"] = 2025
    if "season" not in df.columns:
        df["season"] = "Festive"

    for col in ["saree_name", "occasion", "fabric", "color", "season"]:
        df[col] = df[col].astype(str).str.strip().str.title()

    for col in ["price", "rating", "purchases", "year"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["price"] = df["price"].fillna(df["price"].median())
    df["rating"] = df["rating"].fillna(df["rating"].median())
    df["purchases"] = df["purchases"].fillna(0)
    df["year"] = df["year"].fillna(df["year"].mode()[0]).astype(int)

    df["price_category"] = pd.cut(
        df["price"],
        bins=[0, 1000, 3000, 7000, 15000, float("inf")],
        labels=["Budget", "Affordable", "Premium", "Luxury", "Designer"]
    )
    return df

def add_score(df):
    df = df.copy()
    max_purchase = df["purchases"].max()
    if max_purchase == 0:
        max_purchase = 1

    df["purchase_score"] = (df["purchases"] / max_purchase) * 50
    df["rating_score"] = (df["rating"] / 5) * 30

    def bonus(row):
        occasion = row["occasion"].lower()
        fabric = row["fabric"].lower()
        color = row["color"].lower()
        b = 0
        if "haldi" in occasion and "yellow" in color:
            b += 15
        if "wedding" in occasion and ("silk" in fabric or "banarasi" in fabric or "kanjivaram" in fabric):
            b += 15
        if "party" in occasion and ("georgette" in fabric or "chiffon" in fabric or "organza" in fabric):
            b += 15
        if "office" in occasion and ("cotton" in fabric or "linen" in fabric):
            b += 15
        return b

    df["fashion_rule_bonus"] = df.apply(bonus, axis=1)
    df["recommendation_score"] = (df["purchase_score"] + df["rating_score"] + df["fashion_rule_bonus"]).round(2)
    return df

def train_model(df):
    features = ["occasion", "fabric", "color", "price", "rating", "year", "season"]
    X = df[features]
    y = df["purchases"]

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["occasion", "fabric", "color", "season"]),
        ("num", "passthrough", ["price", "rating", "year"])
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=120, random_state=42))
    ])

    if len(df) > 20:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mae = round(mean_absolute_error(y_test, pred), 2)
        r2 = round(r2_score(y_test, pred), 2)
    else:
        model.fit(X, y)
        mae = 0
        r2 = 0

    return model, mae, r2

def graph_json(fig):
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST" and "csv_file" in request.files:
        file = request.files["csv_file"]
        if file and file.filename:
            df = pd.read_csv(file)
        else:
            df = create_sample_data()
    else:
        df = create_sample_data()

    df = clean_data(df)
    df = add_score(df)
    model, mae, r2 = train_model(df)

    selected_occasion = request.form.get("occasion", sorted(df["occasion"].unique())[0])
    selected_fabric = request.form.get("fabric", sorted(df["fabric"].unique())[0])
    budget = int(request.form.get("budget", int(df["price"].max())))

    filtered = df[
        (df["occasion"] == selected_occasion) &
        (df["fabric"] == selected_fabric) &
        (df["price"] <= budget)
    ].copy()

    if filtered.empty:
        filtered = df[
            ((df["occasion"] == selected_occasion) | (df["fabric"] == selected_fabric)) &
            (df["price"] <= budget)
        ].copy()

    if filtered.empty:
        filtered = df.copy()

    features = ["occasion", "fabric", "color", "price", "rating", "year", "season"]
    filtered["predicted_future_demand"] = model.predict(filtered[features]).round(0).astype(int)
    filtered["final_ai_score"] = (filtered["recommendation_score"] * 0.65 + filtered["predicted_future_demand"] * 0.35).round(2)

    recommendations = filtered.sort_values(["final_ai_score", "rating", "purchases"], ascending=False).head(10)

    yearly = df.groupby("year")["purchases"].sum().reset_index()
    yearly["purchase_percentage"] = (yearly["purchases"] / yearly["purchases"].sum() * 100).round(2)

    occasion_count = df["occasion"].value_counts().reset_index()
    occasion_count.columns = ["Occasion", "Count"]

    fabric_count = df["fabric"].value_counts().reset_index()
    fabric_count.columns = ["Fabric", "Count"]

    color_purchase = df.groupby("color")["purchases"].sum().reset_index().sort_values("purchases", ascending=False)
    price_category = df.groupby("price_category", observed=False)["purchases"].sum().reset_index()

    graphs = {
        "occasion": graph_json(px.bar(occasion_count, x="Occasion", y="Count", title="Saree Count by Occasion")),
        "fabric": graph_json(px.pie(fabric_count, names="Fabric", values="Count", title="Fabric Material Distribution")),
        "yearly": graph_json(px.line(yearly, x="year", y="purchase_percentage", markers=True, title="Yearly Purchasing Percentage")),
        "color": graph_json(px.bar(color_purchase, x="color", y="purchases", title="Most Purchased Saree Colors")),
        "price": graph_json(px.pie(price_category, names="price_category", values="purchases", title="Purchases by Price Category"))
    }

    return render_template(
        "index.html",
        total_products=len(df),
        total_purchases=int(df["purchases"].sum()),
        avg_rating=round(df["rating"].mean(), 2),
        avg_price=round(df["price"].mean(), 2),
        occasions=sorted(df["occasion"].unique()),
        fabrics=sorted(df["fabric"].unique()),
        selected_occasion=selected_occasion,
        selected_fabric=selected_fabric,
        budget=budget,
        highest_price=int(df["price"].max()),
        recommendations=recommendations.to_dict(orient="records"),
        preview=df.head(10).to_dict(orient="records"),
        yearly=yearly.to_dict(orient="records"),
        graphs=graphs,
        mae=mae,
        r2=r2,
        top_occasion=df.groupby("occasion")["purchases"].sum().idxmax(),
        top_fabric=df.groupby("fabric")["purchases"].sum().idxmax(),
        top_color=df.groupby("color")["purchases"].sum().idxmax(),
        top_year=df.groupby("year")["purchases"].sum().idxmax()
    )

if __name__ == "__main__":
    app.run(debug=True)
