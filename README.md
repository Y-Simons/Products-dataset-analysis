# Cosmetic products — ingredients, product type and price

Individual machine-learning project — NEOMA M.Sc Finance & Big Data, 2024.

📓 **[Notebook with all outputs](cosmetic_products_ingredients.ipynb)**

## Data

About 980 skincare and body-care products (online retailer catalogue): name,
brand, product type (14 types: cleanser, serum, moisturiser, mask…), full
ingredient list, price and volume. The dataset was provided for the course
and is not redistributed here.

## What the notebook does

1. **Text vectorisation** of ingredient lists with TF-IDF, and a word cloud
   of the most weighted ingredients.
2. **Clustering**: K-means (K = 10) on the TF-IDF vectors, with a word cloud
   of each cluster centre.
3. **Embedding**: a five-hidden-layer auto-encoder (TensorFlow/Keras)
   compresses each product into 2 dimensions; products are plotted by cluster
   and by product type.
4. **Product-type classifier**: three-hidden-layer network on the ingredient
   vector, hidden sizes chosen by 3-fold cross-validation (80/20 splits).
   Best configuration [1024, 512, 256], mean validation accuracy ≈ 61% over
   14 classes. The influence of each ingredient on each predicted type is
   shown with word clouds (single-ingredient probe vectors).
5. **Price regressor**: three-hidden-layer network on ingredients and volume,
   hidden sizes chosen by cross-validation on RMSE. Best configuration
   [2048, 1024, 512], mean validation RMSE ≈ 20 (training RMSE ≈ 4.4, so the
   model overfits). Ingredient effects on predicted price are shown at a
   reference volume.

The last assignment question (brand effect on price) is described in the
notebook but not implemented.

## Stack

Python, pandas, scikit-learn (TF-IDF, K-means), TensorFlow/Keras, WordCloud,
matplotlib.
