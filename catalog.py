"""Shared catalogue and business rules for Smart Super Store."""

# Reference limits (the owner can change them in the app): going above shows a warning.
CATEGORY_MAX_DISCOUNT = {"Food": 10, "Clothing": 30, "Makeup": 25, "Electronics": 20}

CATEGORY_ICONS = {"Food": "🍎", "Clothing": "👗", "Makeup": "💄", "Electronics": "📱"}

# type = "Original" : branded and expensive -> a discount is allowed even on ONE piece.
# type = "Standard" : normal product      -> a discount only on a lot of at least `min_lot` pieces
#                     (a cheap pack of milk needs a bigger lot than a lipstick).
# Costs are chosen so that every product still earns money up to its department limit.
PRODUCTS = {
    "Food": {
        "Milk 1L": {"price": 140, "cost": 110, "type": "Standard", "min_lot": 5, "icon": "🥛"},
        "Eggs Tray": {"price": 650, "cost": 560, "type": "Standard", "min_lot": 3, "icon": "🥚"},
        "Rice 1kg": {"price": 250, "cost": 205, "type": "Standard", "min_lot": 5, "icon": "🍚"},
        "Cooking Oil 1L": {"price": 300, "cost": 250, "type": "Standard", "min_lot": 5, "icon": "🫒"},
        "Coffee 250g": {"price": 450, "cost": 360, "type": "Standard", "min_lot": 3, "icon": "☕"},
    },
    "Clothing": {
        "Brand Handbag (Original)": {"price": 60000, "cost": 40000, "type": "Original", "min_lot": 1, "icon": "👜"},
        "Brand Sunglasses (Original)": {"price": 30000, "cost": 20000, "type": "Original", "min_lot": 1, "icon": "🕶️"},
        "Brand Accessory Set (Original)": {"price": 15000, "cost": 9500, "type": "Original", "min_lot": 1, "icon": "💍"},
        "Nike Air Force 1 (Original)": {"price": 26000, "cost": 17500, "type": "Original", "min_lot": 1, "icon": "👟"},
        "Adidas Hoodie (Original)": {"price": 18000, "cost": 12500, "type": "Original", "min_lot": 1, "icon": "🧥"},
        "Basic T-Shirt": {"price": 1800, "cost": 1100, "type": "Standard", "min_lot": 3, "icon": "👕"},
        "Basic Dress": {"price": 3500, "cost": 2200, "type": "Standard", "min_lot": 2, "icon": "👗"},
        "Knit Sweater (No brand)": {"price": 4500, "cost": 3000, "type": "Standard", "min_lot": 2, "icon": "🧶"},
    },
    "Makeup": {
        "Branded Perfume (Original)": {"price": 18000, "cost": 13000, "type": "Original", "min_lot": 1, "icon": "🌸"},
        "Branded Foundation (Original)": {"price": 9000, "cost": 6200, "type": "Original", "min_lot": 1, "icon": "🧴"},
        "Lipstick": {"price": 1800, "cost": 1100, "type": "Standard", "min_lot": 3, "icon": "💄"},
        "Foundation": {"price": 3200, "cost": 2200, "type": "Standard", "min_lot": 2, "icon": "🧴"},
        "Mascara": {"price": 2100, "cost": 1400, "type": "Standard", "min_lot": 3, "icon": "👁️"},
        "Face Powder": {"price": 2600, "cost": 1800, "type": "Standard", "min_lot": 2, "icon": "🪞"},
    },
    "Electronics": {
        "iPhone 17 Pro Max (Original)": {"price": 280000, "cost": 220000, "type": "Original", "min_lot": 1, "icon": "📱"},
        "Samsung Smartphone (Original)": {"price": 65000, "cost": 51000, "type": "Original", "min_lot": 1, "icon": "📱"},
        "Standard Smartphone": {"price": 22000, "cost": 17000, "type": "Standard", "min_lot": 2, "icon": "📲"},
        "Headphones": {"price": 4500, "cost": 3400, "type": "Standard", "min_lot": 3, "icon": "🎧"},
        "Wireless Mouse": {"price": 2200, "cost": 1500, "type": "Standard", "min_lot": 3, "icon": "🖱️"},
        "Smart Watch": {"price": 9500, "cost": 7400, "type": "Standard", "min_lot": 2, "icon": "⌚"},
    },
}
