import unittest
import pandas as pd
import numpy as np
import os
import sys

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessor import BankruptcyPreprocessor

class TestBankruptcyPreprocessor(unittest.TestCase):
    def setUp(self):
        # Create a mock dataset for testing
        np.random.seed(42)
        self.num_samples = 100
        self.num_features = 10
        
        data = np.random.randn(self.num_samples, self.num_features)
        # Add a constant low-variance feature
        data[:, 0] = 0.05
        # Add an extreme outlier to another feature
        data[0, 1] = 1000.0
        
        self.columns = [f" Feature_{i} " for i in range(self.num_features)]
        self.df = pd.DataFrame(data, columns=self.columns)

    def test_column_name_cleaning(self):
        preprocessor = BankruptcyPreprocessor(scaler_type="robust", variance_threshold=0.01)
        preprocessor.fit(self.df)
        
        # Selected features should have stripped names
        for feat in preprocessor.selected_features:
            self.assertEqual(feat, feat.strip())

    def test_low_variance_dropped(self):
        preprocessor = BankruptcyPreprocessor(scaler_type="robust", variance_threshold=0.1)
        preprocessor.fit(self.df)
        
        # Feature_0 (index 0) has variance ~0 and should have been dropped
        self.assertNotIn("Feature_0", preprocessor.selected_features)

    def test_robust_scaling(self):
        preprocessor = BankruptcyPreprocessor(scaler_type="robust", variance_threshold=0.0)
        X_trans = preprocessor.fit_transform(self.df)
        
        # Test that Feature_1 (index 1) which had an outlier is scaled down
        # Standard scaler would shift the mean; robust scaler uses median which should remain near 0
        feature_1_col = "Feature_1"
        self.assertTrue(feature_1_col in X_trans.columns)
        
        median_val = np.median(X_trans[feature_1_col])
        # Median should be very close to 0
        self.assertAlmostEqual(median_val, 0.0, places=1)

if __name__ == "__main__":
    unittest.main()
