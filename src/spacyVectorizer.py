import numpy as np
import spacy
from sklearn.base import BaseEstimator, TransformerMixin


class SpacyVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self, model_name="en_core_web_md"):
        self.model_name = model_name
        self.nlp = None

    def fit(self, X, y=None):
        if self.nlp is None:
            self.nlp = spacy.load(
                self.model_name, disable=["tagger", "parser", "ner", "lemmatizer"]
            )
        return self

    def transform(self, X):
        return np.vstack([doc.vector for doc in self.nlp.pipe(X)])
