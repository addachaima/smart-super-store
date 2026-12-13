"""Builds the DEMONSTRATION dataset sales_data.csv (synthetic data, fixed seed).

Run:  python generate_data.py
Each row = one situation: today's sales, the discount decided, and the sales
that really happened the next day.
"""
import numpy as np
import pandas as pd
from catalog import PRODUCTS

rng = np.random.default_rng(42)

# Average units sold per day (demo values).
BASE = {
    "Milk 1L": 40, "Eggs Tray": 25, "Rice 1kg": 30, "Cooking Oil 1L": 22, "Coffee 250g": 18,
    "Nike Air Force 1 (Original)": 3, "Brand Sunglasses (Original)": 3, "Brand Accessory Set (Original)": 4, "Adidas Hoodie (Original)": 4, "Brand Handbag (Original)": 2,
    "Basic T-Shirt": 14, "Basic Dress": 9, "Knit Sweater (No brand)": 8,
    "iPhone 17 Pro Max (Original)": 2, "Samsung Smartphone (Original)": 3,
    "Standard Smartphone": 5, "Headphones": 9, "Wireless Mouse": 12, "Smart Watch": 6,
    "Branded Perfume (Original)": 3, "Branded Foundation (Original)": 4,
    "Lipstick": 12, "Foundation": 9, "Mascara": 10, "Face Powder": 8,
}
# Monday..Sunday: busier on Thursday/Friday/Saturday.
WEEKDAY = [0.90, 0.92, 0.95, 1.05, 1.25, 1.20, 0.95]
# How strongly a discount pushes sales (demo assumption: more in clothes & makeup).
ELASTICITY = {"Food": 2.2, "Clothing": 3.6, "Electronics": 2.4, "Makeup": 3.4}

rows = []
for cat, items in PRODUCTS.items():
    for prod, info in items.items():
        base, original = BASE[prod], info["type"] == "Original"
        for _ in range(700 if base <= 5 else 350):   # more rows for slow-selling items
            day = int(rng.integers(0, 7))                      # day being predicted
            today_mean = base * WEEKDAY[(day - 1) % 7]
            sales_today = int(rng.poisson(today_mean))
            if rng.random() < 0.35:
                discount, promo = 0, 0
            else:
                discount = int(rng.integers(1, 61))
                low = info["min_lot"]
                high = max(low + 1, int(base * 2.5))
                promo = int(rng.integers(low, high + 1))
            elasticity = ELASTICITY[cat] * (1.15 if original else 1.0)
            momentum = (sales_today + 1) / (today_mean + 1)
            normal = base * WEEKDAY[day] * (0.6 + 0.4 * momentum)
            # Extra sales brought by the discount: grows with the discount and with the
            # number of discounted units, but can never exceed what those units allow.
            # (One discounted unit -> small effect; a big lot -> bigger effect.)
            extra = 0.7 * min(promo, elasticity * discount / 100 * base)
            mean = normal + extra
            rows.append({
                "category": cat, "product": prod, "product_type": info["type"],
                "price": info["price"], "cost": info["cost"],
                "discount": discount, "promo_units": promo,
                "sales_today": sales_today, "day_of_week": day,
                "sales_tomorrow": int(rng.poisson(mean)),
            })

pd.DataFrame(rows).to_csv("sales_data.csv", index=False)
print(len(rows), "rows written to sales_data.csv")
