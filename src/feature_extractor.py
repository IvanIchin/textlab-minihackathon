import re
import nltk
from nltk.corpus import stopwords
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

for resource in ["punkt", "punkt_tab", "stopwords", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(resource, quiet=True)

# Cachear stopwords en memoria una sola vez al arrancar la app
_STOPWORDS_CACHE = {
    lang: set(stopwords.words(lang)) for lang in ["spanish", "english"] if lang in stopwords.fileids()
}
_WORD_RE = re.compile(r"(?u)\b\w+\b")

class TextFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, feature_type="N-gramas de palabras", ngram_size=1, representation="TF-IDF", language="spanish"):
        self.feature_type = feature_type
        self.ngram_size = ngram_size
        self.representation = representation
        self.language = language
        self.vectorizer_ = None

    def _preprocess_texts(self, X):
        # Si son N-gramas de palabras estándar, el vectorizador de sklearn lo hace directo en C (100x más rápido)
        if self.feature_type == "N-gramas de palabras":
            return [str(text).lower() for text in X]

        stop_words = _STOPWORDS_CACHE.get(self.language, set())
        processed = []

        if self.feature_type == "Stopwords":
            for text in X:
                tokens = _WORD_RE.findall(str(text).lower())
                sw = [t for t in tokens if t in stop_words]
                processed.append(" ".join(sw) if sw else "empty_sw")
        elif self.feature_type == "Content words":
            for text in X:
                tokens = _WORD_RE.findall(str(text).lower())
                cw = [t for t in tokens if t.isalpha() and t not in stop_words]
                processed.append(" ".join(cw) if cw else "empty_cw")
        elif self.feature_type == "Etiquetas POS":
            for text in X:
                tokens = _WORD_RE.findall(str(text).lower())
                tags = [tag for _, tag in nltk.pos_tag(tokens)]
                processed.append(" ".join(tags) if tags else "empty_pos")
        return processed

    def fit(self, X, y=None):
        processed_X = self._preprocess_texts(X)
        ngram_range = (self.ngram_size, self.ngram_size)

        if self.representation == "TF-IDF":
            self.vectorizer_ = TfidfVectorizer(ngram_range=ngram_range, token_pattern=r"(?u)\b\w+\b")
        elif self.representation == "Frecuencia":
            self.vectorizer_ = CountVectorizer(ngram_range=ngram_range, binary=False, token_pattern=r"(?u)\b\w+\b")
        elif self.representation == "Binaria":
            self.vectorizer_ = CountVectorizer(ngram_range=ngram_range, binary=True, token_pattern=r"(?u)\b\w+\b")

        self.vectorizer_.fit(processed_X)
        return self

    def transform(self, X):
        processed_X = self._preprocess_texts(X)
        return self.vectorizer_.transform(processed_X)