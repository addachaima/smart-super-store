SMART SUPER STORE - Prédiction du gain/perte de demain avec des remises
Module : Programmation avancée (Python)

FICHIERS
- app.py            : application Streamlit (interface, règles, graphiques)
- catalog.py        : rayons, produits, prix, coûts, type (Original/Standard), lot minimum, limites de remise
- generate_data.py  : génère sales_data.csv (données de DÉMONSTRATION, seed fixe)
- sales_data.csv    : 12 250 lignes de démonstration (pas des données réelles)
- requirements.txt  : bibliothèques nécessaires

LANCER (PowerShell, DANS le dossier smart_store)
python -m pip install -r requirements.txt
python -m streamlit run app.py

ALGORITHME
Random Forest Regressor (scikit-learn) : 300 arbres de décision ; la moyenne de leurs réponses
donne les ventes prévues de demain. Ensuite :
  revenu = pièces remisées x prix remisé + autres pièces x prix normal
  gain   = revenu - (pièces vendues x coût d'achat)
La qualité (erreur moyenne, R²) est mesurée sur 20 % de lignes jamais vues et affichée dans l'app.

ORDRE DE L'ÉCRAN
Titre -> 1) rayon (Food, Clothing, Makeup, Electronics), type Original/Normal, produit
      -> 2) ventes du jour + nombre de pièces vendues ensemble (le lot)
      -> 3) remise (apparaît quand le nombre de pièces le permet)
      -> 4) prédiction gain/perte -> graphiques (barres + courbe) -> données -> algorithme

RÈGLES MÉTIER
- Produit ORIGINAL / de marque (iPhone, sac, lunettes, parfum de marque...) : remise possible dès 1 pièce.
- Produit NORMAL (lait, pull, jean, rouge à lèvres...) : 1 pièce = vente normale sans remise ; la remise se
  débloque à partir d'un nombre de pièces propre à chaque produit (ex. lait 5, rouge à lèvres 3).
  L'utilisateur peut changer ce nombre (curseur "A discount unlocks from..."), toujours 2 ou plus.
- Limite de remise par rayon, modifiable par l'utilisateur : Food 10 %, Clothing 30 %, Makeup 25 %,
  Electronics 20 %. Au-dessus : avertissement, le calcul continue et la prédiction montre l'effet
  (gain ou perte par rapport à "sans remise").
- Les coûts du catalogue sont choisis pour que chaque produit reste rentable jusqu'à la limite de son rayon.
- Avertissement aussi si le prix remisé est sous le coût d'achat.

EN PLUS
- Verdict coloré : la remise AIDE ou FAIT PERDRE, comparée à "sans remise"
- Smart Advisor : meilleure remise globale et meilleure remise dans la limite choisie
- Remise d'équilibre (au-delà : vente sous le coût)
- Graphiques : barres (gain par remise) et courbe (ventes par remise, ligne dorée = limite)
- Étape "Your data" : jeu de démonstration ou votre propre CSV (mêmes colonnes que sales_data.csv)

REMARQUE
Les données sont synthétiques : les résultats montrent le fonctionnement de l'application,
pas la réalité d'un vrai magasin.
