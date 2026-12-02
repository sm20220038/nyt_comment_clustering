# Topic Clustering of NYT Reader Comments

Groups 5,000 New York Times reader comments into topics with Sentence-BERT embeddings and Ward hierarchical clustering, describes each topic with TF-IDF keywords, and tests whether reader engagement differs between topics.

![UMAP projection of the five comment clusters](images/clusters_2d.png)

[Open the notebook in Colab](https://colab.research.google.com/github/sm20220038/nyt_comment_clustering/blob/main/nyt_comment_topic_clustering.ipynb)

## What it does

- Loads the April 2017 comments and articles from the [NYT Comments dataset on Kaggle](https://www.kaggle.com/datasets/aashita/nyt-comments) and joins them on the article ID
- Prepares two versions of each comment: light cleaning for the embedding model, and lowercased, stopword-free, lemmatized text for TF-IDF keywords
- Embeds the comments with `all-MiniLM-L6-v2` and reduces them to 128 dimensions with PCA
- Builds one Ward linkage tree and chooses the number of clusters with silhouette, Davies-Bouldin and the dendrogram merge-distance gap
- Describes each cluster with its top TF-IDF keywords and sample comments, and checks how the clusters merge at k = 3 and k = 2
- Compares upvotes, replies and editor's picks across clusters with Kruskal-Wallis tests (Bonferroni correction, epsilon squared effect size)
- Checks the clusters against the article section names, which were not used to build them

## Results

Five clusters (k = 5): air travel (157 comments), society and everyday life (2,205), international conflicts (545), taxes, healthcare and jobs (527), elections and party politics (1,566).

![Top TF-IDF keywords per cluster](images/keywords_heatmap.png)

- Silhouette scores are close to 0 for every k (0.015 to 0.033), so the comments form a continuum rather than separate groups. k = 5 has the best Davies-Bouldin score and the second-largest merge gap; the clusters are a useful topical split, not natural groups.
- The clusters are nested: at k = 2 the data splits into political and non-political comments.
- Upvotes differ between topics (p < 0.0001), but the effect is very small (epsilon squared = 0.007). Replies and editor's picks do not differ.

The notebook ends with a list of limitations and next steps.

## Tech stack

- Python, pandas, NumPy
- sentence-transformers (Sentence-BERT), scikit-learn (PCA, TF-IDF, metrics), SciPy (Ward linkage, Kruskal-Wallis)
- spaCy (lemmatization), NLTK (stopwords, tokenization)
- UMAP, matplotlib, seaborn
- Google Colab, kagglehub

## Getting started

The easiest way is Google Colab: open the link above and choose Runtime > Run all. The dataset is downloaded with `kagglehub`, and the full run took about 10 minutes in Colab.

To run it locally:

```bash
pip install kagglehub umap-learn sentence-transformers scikit-learn scipy spacy nltk pandas matplotlib seaborn jupyter
python -m spacy download en_core_web_sm
jupyter notebook nyt_comment_topic_clustering.ipynb
```

## Context

University project for the course Advanced Data Analysis.
