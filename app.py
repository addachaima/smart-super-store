# ============================================================
# SMART SUPER STORE - Will tomorrow bring a profit or a loss ?
# Algorithm: Random Forest Regressor (scikit-learn)
# ============================================================
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from catalog import CATEGORY_ICONS, CATEGORY_MAX_DISCOUNT, PRODUCTS

st.set_page_config(page_title="Smart Super Store", page_icon="🛒", layout="wide")

GREEN, RED, TEAL, GOLD = "#1f9d6b", "#d64545", "#176b87", "#f0a52b"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# ------------------------- DESIGN ----------------------------
st.markdown(f"""
<style>
.stApp {{ background: linear-gradient(180deg,#eef5fb 0%,#f8fbfe 100%); }}
.block-container {{ max-width: 1300px; padding-top: 3.8rem; }}
h2 {{ color: #123b5d; margin-top: 1.4rem; }}
.hero {{ background: linear-gradient(115deg,#123b5d 0%,{TEAL} 55%,#2fb3a3 100%);
  padding: 38px 30px; border-radius: 24px; color: white; text-align: center; margin-bottom: 14px;
  box-shadow: 0 10px 28px rgba(18,59,93,.25); }}
.hero h1 {{ color: white; margin: 0; font-size: 54px; letter-spacing: 2px; }}
.hero p {{ color: #dff3f8; margin: 8px 0 0 0; font-size: 18px; }}
.step {{ display:inline-block; background:{TEAL}; color:white; border-radius:50%;
  width:32px; height:32px; text-align:center; line-height:32px; margin-right:10px; font-weight:700; }}
label[data-testid="stRadioOption"] {{ background:white; border:2px solid #d7e4ee; border-radius:14px;
  padding:10px 22px; margin-right:6px; }}
label[data-testid="stRadioOption"][data-selected="true"] {{ border-color:{TEAL}; background:#dff1f6; }}
label[data-testid="stRadioOption"] p {{ font-size:18px; font-weight:600; }}
.badge {{ display:inline-block; padding:5px 14px; border-radius:20px; font-weight:700; font-size:14px; }}
.badge-orig {{ background:#fff3d6; color:#9a6200; border:1px solid {GOLD}; }}
.badge-std {{ background:#e8eef4; color:#47627a; border:1px solid #c9d6e2; }}
.card {{ background:white; border-radius:16px; padding:18px 12px; text-align:center;
  border:1px solid #e1eaf2; border-top:5px solid {TEAL}; box-shadow:0 3px 12px rgba(20,70,100,.07); }}
.card h4 {{ margin:0 0 8px 0; font-size:13px; color:#61788a; font-weight:600; }}
.card h2 {{ margin:0; font-size:24px; color:{TEAL}; }}
.verdict {{ border-radius:18px; padding:22px 26px; color:white; margin:14px 0; }}
.verdict h2 {{ color:white; margin:0 0 4px 0; }}
.verdict p {{ margin:0; font-size:16px; opacity:.95; }}
.advisor {{ background:linear-gradient(120deg,#fff8e6,#fff); border:1px solid {GOLD};
  border-left:8px solid {GOLD}; border-radius:14px; padding:16px 20px; color:#4a3a10; }}
div.stButton > button {{ background:linear-gradient(100deg,{TEAL},#218da2); color:white; border:0;
  border-radius:12px; min-height:54px; font-weight:700; font-size:18px; width:100%; }}
div[data-testid="stMetric"] {{ background:white; border:1px solid #e1eaf2; border-radius:14px; padding:12px 16px; }}
</style>
<div class="hero">
  <h1>🛒 Smart Super Store</h1>
  <p>Choose a product, enter today's sales and your discount: see if tomorrow brings a profit or a loss.</p>
</div>
""", unsafe_allow_html=True)

# ----------------------- DATA LOADING ------------------------
REQUIRED = ["category", "product", "product_type", "price", "cost", "discount",
            "promo_units", "sales_today", "day_of_week", "sales_tomorrow"]
FEATURES = ["category", "product", "product_type", "price", "cost",
            "discount", "promo_units", "sales_today", "day_of_week", "discount_x_lot"]
CATEGORICAL = ["category", "product", "product_type"]
NUMERIC = ["price", "cost", "discount", "promo_units", "sales_today", "day_of_week", "discount_x_lot"]
DEMO, OWN = "Demo dataset (included)", "My own CSV file"


def add_features(df):
    """Extra column helping the model: how big the discounted lot is (discount % x pieces)."""
    df = df.copy()
    df["discount_x_lot"] = df["discount"] / 100 * df["promo_units"]
    return df


def clean(raw):
    raw = raw.copy()
    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        return None, "Missing columns: " + ", ".join(missing)
    for c in REQUIRED[3:]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw.dropna(subset=REQUIRED)
    if len(raw) < 30:
        return None, "Not enough valid rows (minimum 30)."
    return add_features(raw.reset_index(drop=True)), None


# The data choice itself is made at the bottom of the page ("Your data"); we read it here.
uploaded = st.session_state.get("csv_file") if st.session_state.get("data_source") == OWN else None
sales_data, data_error, data_label = None, None, "demo dataset"
if uploaded is not None:
    try:
        sales_data, data_error = clean(pd.read_csv(uploaded))
        data_label = "your CSV file"
    except Exception as error:
        data_error = f"Could not read the CSV: {error}"
if sales_data is None:
    sales_data, demo_error = clean(pd.read_csv(Path(__file__).with_name("sales_data.csv")))
    data_label = "demo dataset"
    if sales_data is None:
        st.error(demo_error)
        st.stop()


# ----------------------- MODEL (Random Forest) ---------------
@st.cache_resource(show_spinner="Training the model...")
def train_model(data):
    def build():
        prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", "passthrough", NUMERIC),
        ])
        forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=10,
                                       random_state=42, n_jobs=-1)
        return Pipeline([("prep", prep), ("forest", forest)])

    x_tr, x_te, y_tr, y_te = train_test_split(
        data[FEATURES], data["sales_tomorrow"], test_size=0.2, random_state=42)
    test_pred = build().fit(x_tr, y_tr).predict(x_te)            # honest test on unseen rows
    final = build().fit(data[FEATURES], data["sales_tomorrow"])  # final model uses all rows
    return final, mean_absolute_error(y_te, test_pred), r2_score(y_te, test_pred)


model, mae, r2 = train_model(sales_data)


# ----------------------- BUSINESS LOGIC ----------------------
def economics(units, price, cost, discount, qty):
    """Revenue and gross profit when `units` are sold tomorrow."""
    promo = min(float(qty), float(units)) if discount > 0 else 0.0
    regular = float(units) - promo
    revenue = promo * price * (1 - discount / 100) + regular * price
    total_cost = float(units) * cost
    return {"units": float(units), "promo": promo, "regular": regular,
            "revenue": revenue, "cost": total_cost, "profit": revenue - total_cost}


def fmt_units(u):
    return f"{u:.1f}" if u < 10 else f"{u:.0f}"


def predict_units(ctx, scenarios):
    """scenarios = list of (discount, lot_size). One model call for all of them."""
    frame = add_features(pd.DataFrame([{**ctx, "discount": float(d), "promo_units": float(q if d > 0 else 0)}
                                       for d, q in scenarios]))
    return [max(0.0, round(float(v), 1)) for v in model.predict(frame[FEATURES])]


def scenario_table(ctx, rates, qty):
    units = predict_units(ctx, [(r, qty) for r in rates])
    rows = []
    for r, u in zip(rates, units):
        e = economics(u, ctx["price"], ctx["cost"], r, qty)
        rows.append({"Discount": r, "Units": round(u, 1), "Revenue": round(e["revenue"]), "Profit": round(e["profit"])})
    return pd.DataFrame(rows)


# ----------------------- STEP 1 : PRODUCT --------------------
st.markdown('## <span class="step">1</span> Choose the department and the product', unsafe_allow_html=True)
category = st.radio("Department", list(PRODUCTS), horizontal=True, key="dept",
                    format_func=lambda c: f"{CATEGORY_ICONS[c]}  {c}", label_visibility="collapsed")
cat_products = PRODUCTS[category]

if any(v["type"] == "Original" for v in cat_products.values()):
    kind = st.radio("Type of product", ["★ Original (branded, expensive)", "Normal (no brand)"],
                    horizontal=True, key=f"kind_{category}")
    wanted = "Original" if kind.startswith("★") else "Standard"
else:
    wanted = "Standard"
    st.caption("🍎 Food products are all normal products (no brand).")
is_original = wanted == "Original"

names = [n for n, v in cat_products.items() if v["type"] == wanted]
product = st.selectbox("Product", names, key=f"prod_{category}_{wanted}",
                       format_func=lambda n: f"{cat_products[n]['icon']}  {n}")
info = cat_products[product]

c1, c2, c3 = st.columns(3)
price = c1.number_input("Selling price (DA)", min_value=1.0, value=float(info["price"]),
                        step=50.0, key=f"price_{product}")
cost = c2.number_input("Purchase cost (DA)", min_value=0.0, value=float(info["cost"]),
                       step=50.0, key=f"cost_{product}")
c3.metric("Profit per unit (no discount)", f"{price - cost:,.0f} DA")

# The owner decides the rules.
r1, r2_col = st.columns(2)
_lk = f"limit_{category}"
if _lk not in st.session_state:   # keep the value the owner chose, even after changing department
    st.session_state[_lk] = st.session_state.get("kept_" + _lk, CATEGORY_MAX_DISCOUNT[category])
limit = r1.slider(f"{CATEGORY_ICONS[category]} Warn me if my discount is above (%)", 1, 60, step=1, key=_lk,
                  help="Only a warning level. It does NOT apply any discount (you choose the discount in step 3).")
st.session_state["kept_" + _lk] = limit
if is_original:
    min_lot = 1
    r2_col.markdown('<span class="badge badge-orig">★ ORIGINAL</span>', unsafe_allow_html=True)
    r2_col.write("A discount is allowed even on **1 piece**: it is an expensive, authentic item.")
else:
    _mk = f"minlot_{product}"
    if _mk not in st.session_state:
        st.session_state[_mk] = st.session_state.get("kept_" + _mk, int(info["min_lot"]))
    min_lot = int(r2_col.slider("🔒 Minimum pieces to allow a discount", 2, 50, step=1, key=_mk,
                                help="You decide. A single piece of a normal product is never discounted."))
    st.session_state["kept_" + _mk] = min_lot

# ----------------------- STEP 2 : TODAY + LOT ----------------
st.markdown('## <span class="step">2</span> Today\'s sales and the number of pieces', unsafe_allow_html=True)
history = sales_data[sales_data["product"] == product]["sales_today"]
typical = int(history.median()) if len(history) else 10
tomorrow = date.today() + timedelta(days=1)
tomorrow_idx = tomorrow.weekday()

a1, a2 = st.columns(2)
sales_today = a1.number_input("📊 Units of this product sold today", min_value=0,
                              value=max(typical, 1), step=1, key=f"today_{product}")
a2.metric("📅 Day predicted", f"{DAYS[tomorrow_idx]} ({tomorrow:%d/%m/%Y})")
qty = int(st.number_input("📦 How many pieces do I sell in one lot?", min_value=1,
                          value=1, step=1, key=f"qty_{product}",
                          help="Change it to see when the discount becomes possible."))

discount_allowed = is_original or qty >= min_lot
if is_original:
    st.success(f"★ {product}: even **{qty} piece** can be discounted because it is an original item."
               if qty == 1 else f"★ {product}: discount possible on {qty} pieces.")
elif discount_allowed:
    st.success(f"🎉 {qty} pieces together: the discount is **unlocked** for {product}.")
else:
    st.info(f"🛒 You can sell {qty} piece(s) of **{product}** normally, without discount. "
            f"A discount needs at least **{min_lot} pieces** together: increase the number above.")

# ----------------------- STEP 3 : DISCOUNT -------------------
st.markdown('## <span class="step">3</span> Your discount', unsafe_allow_html=True)
discount = 0
break_even = max(0.0, (1 - cost / price) * 100)
if discount_allowed:
    if "discount_slider" not in st.session_state:   # do not reset to 0 when the slider reappears
        st.session_state["discount_slider"] = min(60, int(st.session_state.get("kept_discount", 0)))
    discount = st.slider("🏷 Discount I want to try (%)", 0, 60, step=1, key="discount_slider",
                         help=f"You get a warning above {limit}% ({category}), but the calculation continues.")
    st.session_state["kept_discount"] = discount
    if discount > limit:
        st.warning(f"⚠️ {discount}% is {discount - limit} point(s) above the {category} limit ({limit}%). "
                   "You can continue, but you may lose money.")
    elif discount > 0 and price * (1 - discount / 100) > cost:
        st.success(f"✅ {discount}% is inside the {category} limit ({limit}%): each discounted unit "
                   f"still earns {price * (1 - discount / 100) - cost:,.0f} DA.")
    if discount > 0 and price * (1 - discount / 100) < cost:
        st.warning(f"⚠️ Discounted price ({price * (1 - discount / 100):,.0f} DA) is below the purchase "
                   f"cost ({cost:,.0f} DA): each discounted unit is sold at a loss.")
    st.caption(f"💡 Break-even discount for this product: **{break_even:.1f}%** "
               "(above it, discounted units are sold below cost).")
else:
    st.caption("🔒 The discount appears here as soon as the number of pieces allows it.")

ctx = {"category": category, "product": product, "product_type": info["type"],
       "price": float(price), "cost": float(cost),
       "sales_today": float(sales_today), "day_of_week": float(tomorrow_idx)}
signature = (category, product, price, cost, discount, qty, int(sales_today))

# ----------------------- STEP 4 : PREDICTION -----------------
def saved_log():
    """Saved tries (lines written by an older version of the app are ignored, no crash)."""
    need = {"Department", "Product", "Sales today", "Pieces", "Discount %", "Expected units",
            "Profit (DA)", "Result", "vs no discount (DA)", "clear"}
    return [r for r in st.session_state.get("log", []) if need <= set(r)]


st.markdown('## <span class="step">4</span> Prediction for tomorrow', unsafe_allow_html=True)
if st.button("🔮 Predict tomorrow: profit or loss?"):
    units_now, units_base = predict_units(ctx, [(discount, qty), (0, 0)])
    st.session_state["result"] = (signature,
                                  economics(units_now, price, cost, discount, qty),
                                  economics(units_base, price, cost, 0, 0))
    # save this try in the comparison table of its department
    _now = economics(units_now, price, cost, discount, qty)
    _base = economics(units_base, price, cost, 0, 0)
    _row = {"Department": category, "Product": product, "Sales today": int(sales_today), "Pieces": qty if discount > 0 else 0,
            "Discount %": int(discount), "Expected units": round(units_now, 1),
            "Profit (DA)": round(_now["profit"]),
            "Result": "✅ Profit" if _now["profit"] >= 0 else "🔻 Loss",
            "vs no discount (DA)": round(_now["profit"] - _base["profit"]),
            "clear": bool(discount == 0 or abs(units_now - units_base) >= 0.5)}
    _key = ("Department", "Product", "Sales today", "Pieces", "Discount %")
    _log = [r for r in saved_log() if tuple(r[k] for k in _key) != tuple(_row[k] for k in _key)]
    st.session_state["log"] = _log + [_row]

saved = st.session_state.get("result")
if saved and saved[0] == signature:
    _, now, base = saved
    gain = now["profit"] - base["profit"]
    # No big coloured box: the 4 cards below already say profit or loss.
    # One plain sentence compares your discount with "no discount".
    if discount == 0:
        st.info("ℹ️ You chose no discount.")
    elif abs(now["units"] - base["units"]) < 0.5:       # difference too small: model noise
        st.info(f"➖ With your {discount}% discount you earn almost the same as with no discount "
                f"({base['profit']:,.0f} DA). The difference is too small to be sure.")
    elif gain >= 0:
        st.info(f"👍 Your {discount}% discount earns you {gain:,.0f} DA MORE than selling with no discount "
                f"({base['profit']:,.0f} DA).")
    else:
        st.info(f"👎 Your {discount}% discount earns you {abs(gain):,.0f} DA LESS than selling with no discount "
                f"({base['profit']:,.0f} DA). "
                f"{'You still make a profit.' if now['profit'] >= 0 else 'And you are losing money.'}")
    k1, k2, k3, k4 = st.columns(4)
    for col, name, value in [(k1, "📦 Expected sales", f"{fmt_units(now['units'])} units"),
                             (k2, "💵 Revenue", f"{now['revenue']:,.0f} DA"),
                             (k3, "🧾 Purchase cost", f"{now['cost']:,.0f} DA"),
                             (k4, "💚 Profit / loss", f"{now['profit']:,.0f} DA")]:
        col.markdown(f'<div class="card"><h4>{name}</h4><h2>{value}</h2></div>', unsafe_allow_html=True)
    if discount > 0 and qty > now["units"] + 0.5:
        st.info(f"You chose a lot of {qty} pieces but only about {fmt_units(now['units'])} are expected to sell, "
                f"so only {fmt_units(now['units'])} get the discount.")
    st.caption(f"Discounted pieces: {fmt_units(now['promo'])} | Regular-price pieces: {fmt_units(now['regular'])} | "
               "Profit is before rent, salaries and other expenses.")
elif saved:
    st.info("Something changed above: press the button again to update the prediction.")

# ------------------- MY COMPARISONS (one table per department) -------------
dept_rows = [r for r in saved_log() if r["Department"] == category]
if dept_rows:
    st.markdown(f"## 📋 My comparisons: {CATEGORY_ICONS[category]} {category}")
    dept_df = pd.DataFrame(dept_rows)
    mine = dept_df[(dept_df["Product"] == product) & dept_df["clear"]]
    if len(mine):
        top = mine.loc[mine["Profit (DA)"].idxmax()]
        if int(top["Discount %"]) == 0:
            st.success(f"🏆 Best try for {product}: **no discount** → expected profit **{top['Profit (DA)']:,.0f} DA**.")
        else:
            st.success(f"🏆 Best try for {product}: discount **{int(top['Discount %'])}%** on "
                       f"**{int(top['Pieces'])} pieces** → expected profit **{top['Profit (DA)']:,.0f} DA**.")
    shown = dept_df.drop(columns=["Department", "clear"]).sort_values("Profit (DA)", ascending=False)
    st.dataframe(shown, hide_index=True, width="stretch")
    st.caption(f"Every time you press Predict, the try is saved in the {category} table "
               "(✅ profit / 🔻 loss). Each department has its own table.")
    if st.button(f"🗑 Clear the {category} table"):
        st.session_state["log"] = [r for r in saved_log() if r["Department"] != category]
        st.rerun()

# ----------------------- CHARTS ------------------------------
st.markdown("## 📊 Charts")
eff_qty = max(qty, min_lot)
rates = sorted(set(range(0, 61, 5)) | {int(discount)})
table = scenario_table(ctx, rates, eff_qty)
in_limit = table[table["Discount"] <= limit]
units_zero = float(table.loc[table["Discount"] == 0, "Units"].iloc[0])
reliable = table[(table["Discount"] == 0) | (table["Units"] - units_zero >= 0.5)]   # ignore noise
rel_limit = reliable[reliable["Discount"] <= limit]
best, best_lim = reliable.loc[reliable["Profit"].idxmax()], rel_limit.loc[rel_limit["Profit"].idxmax()]
zero_profit = int(table.loc[table["Discount"] == 0, "Profit"].iloc[0])

st.markdown(f"""<div class="advisor"><b>🧠 Smart Advisor</b> (lot of {eff_qty} piece(s))<br>
Best discount overall: <b>{int(best['Discount'])}%</b> &rarr; profit {best['Profit']:,.0f} DA
(no discount: {zero_profit:,.0f} DA).<br>
Best discount inside your {category} limit ({limit}%): <b>{int(best_lim['Discount'])}%</b>
&rarr; profit {best_lim['Profit']:,.0f} DA.</div>""", unsafe_allow_html=True)
st.write("")

left_chart, right_chart = st.columns(2)
with left_chart:
    st.markdown("**💰 Profit for each discount (bars)**")
    bars = alt.Chart(table).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("Discount:O", title="Discount (%)"),
        y=alt.Y("Profit:Q", title="Expected profit (DA)"),
        color=alt.condition(alt.datum.Profit >= 0, alt.value(GREEN), alt.value(RED)),
        opacity=alt.condition(alt.datum.Discount == int(discount), alt.value(1), alt.value(0.55)),
        tooltip=["Discount", "Units", "Revenue", "Profit"])
    st.altair_chart(bars, width="stretch")
    st.caption("Green = profit, red = loss. The full-color bar is your current discount.")
with right_chart:
    st.markdown("**📈 Expected sales for each discount (curve)**")
    line = alt.Chart(table).mark_line(point=alt.OverlayMarkDef(size=70), color=TEAL, strokeWidth=3).encode(
        x=alt.X("Discount:Q", title="Discount (%)"),
        y=alt.Y("Units:Q", title="Expected units tomorrow", scale=alt.Scale(zero=False)),
        tooltip=["Discount", "Units"])
    rule = alt.Chart(pd.DataFrame({"Discount": [limit]})).mark_rule(
        color=GOLD, strokeDash=[6, 4], strokeWidth=3).encode(x="Discount:Q")
    st.altair_chart(line + rule, width="stretch")
    st.caption(f"The golden dashed line is the {category} limit ({limit}%).")

# ----------------------- DATA + ALGORITHM (bottom) -----------
st.markdown("## 📁 Your data")
st.radio("Which dataset do you want to use?", [DEMO, OWN], horizontal=True, key="data_source")
if st.session_state.get("data_source") == OWN:
    st.file_uploader("Upload your CSV file here", type=["csv"], key="csv_file")
    st.caption("Required columns: " + ", ".join(REQUIRED) +
               ". Products must exist in catalog.py. Until a valid file is loaded, the demo dataset is used.")
    if data_error:
        st.warning(f"{data_error} The demo dataset is used instead.")
st.success(f"✅ Data in use: {data_label} ({len(sales_data)} rows).")

with st.expander("🧠 How the prediction works (algorithm)", expanded=False):
    st.markdown(
        "**Algorithm:** Random Forest Regressor (scikit-learn): 300 decision trees vote, "
        "and the average of their answers is the number of units sold tomorrow.  \n"
        "**Inputs:** department, product, type, price, cost, discount %, pieces in the lot, "
        "today's sales, day of the week.  \n"
        "**Then:** revenue = discounted pieces x discounted price + other pieces x normal price; "
        "profit = revenue - purchase cost.  \n"
        f"**Quality on unseen rows:** average error = {mae:.1f} units, R² = {r2:.2f}."
    )

st.markdown("---")
st.caption("Educational project | Predictions are estimates, not guarantees | "
           "Demonstration data and illustrative prices in DA")
