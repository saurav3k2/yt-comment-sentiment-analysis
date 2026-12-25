import pickle
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier

from evaluate_local import evaluate


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = self.root / "data/interim"
        self.data.mkdir(parents=True)
        self.test = self.data / "test_processed.csv"

    def test_baseline_uses_training_majority(self):
        train = pd.DataFrame({"clean_comment": ["bad", "okay", "great", "great"],
                              "category": [-1, 0, 1, 1]})
        train.to_csv(self.data / "train_processed.csv", index=False)
        train.iloc[[0, 0, 1, 2]].to_csv(self.test, index=False)
        tfidf = TfidfVectorizer()
        model = DecisionTreeClassifier(random_state=7).fit(
            tfidf.fit_transform(train.clean_comment), train.category)
        for name, artifact in [("tfidf_vectorizer.pkl", tfidf), ("lgbm_model.pkl", model)]:
            (self.root / name).write_bytes(pickle.dumps(artifact))
        result = evaluate(self.root)
        self.assertEqual(result["macro_f1"], 1.0)
        self.assertAlmostEqual(result["majority_macro_f1"], 0.4 / 3)
        self.assertEqual(result["class_counts"], {"-1": 2, "0": 1, "1": 1})

    def test_invalid_label(self):
        pd.DataFrame({"category": [1]}).to_csv(self.data / "train_processed.csv", index=False)
        pd.DataFrame({"category": [7], "clean_comment": ["bad"]}).to_csv(self.test, index=False)
        with self.assertRaises(ValueError):
            evaluate(self.root)
