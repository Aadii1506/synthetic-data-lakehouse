# quality/custom_checks/statistical_checks.py

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Tuple
import json
import logging

logger = logging.getLogger(__name__)


class StatisticalQualityChecker:
    """
    Statistical checks for real vs synthetic data comparison
    Goes beyond basic GE checks
    """
    
    def __init__(self, significance_level: float = 0.05):
        self.alpha = significance_level
        self.results = []
    
    def ks_test(
        self, 
        real: pd.Series, 
        synthetic: pd.Series, 
        column: str
    ) -> dict:
        """Kolmogorov-Smirnov test for distribution similarity"""
        ks_stat, p_value = stats.ks_2samp(
            real.dropna(), 
            synthetic.dropna()
        )
        
        result = {
            "test": "kolmogorov_smirnov",
            "column": column,
            "ks_statistic": round(float(ks_stat), 4),
            "p_value": round(float(p_value), 4),
            "distributions_similar": p_value > self.alpha,
            "interpretation": (
                "Distributions are statistically similar" 
                if p_value > self.alpha 
                else "Distributions are significantly different"
            )
        }
        
        self.results.append(result)
        return result
    
    def chi_square_test(
        self,
        real: pd.Series,
        synthetic: pd.Series,
        column: str
    ) -> dict:
        """Chi-square test for categorical columns"""
        real_counts = real.value_counts()
        synthetic_counts = synthetic.value_counts()
        
        # Align categories
        all_categories = set(real_counts.index) | set(synthetic_counts.index)
        real_aligned = [real_counts.get(cat, 0) for cat in all_categories]
        synthetic_aligned = [synthetic_counts.get(cat, 0) for cat in all_categories]
        
        # Normalize synthetic to match real count
        real_total = sum(real_aligned)
        syn_total = sum(synthetic_aligned)
        synthetic_expected = [s * real_total / syn_total for s in synthetic_aligned]
        
        chi2_stat, p_value = stats.chisquare(real_aligned, f_exp=synthetic_expected)
        
        result = {
            "test": "chi_square",
            "column": column,
            "chi2_statistic": round(float(chi2_stat), 4),
            "p_value": round(float(p_value), 4),
            "distributions_similar": p_value > self.alpha,
            "real_categories": len(real_counts),
            "synthetic_categories": len(synthetic_counts),
        }
        
        self.results.append(result)
        return result
    
    def correlation_preservation_check(
        self,
        real: pd.DataFrame,
        synthetic: pd.DataFrame,
        threshold: float = 0.1
    ) -> dict:
        """Check if correlations between columns are preserved"""
        numeric_cols = real.select_dtypes(include='number').columns
        
        real_corr = real[numeric_cols].corr()
        syn_corr = synthetic[numeric_cols].corr()
        
        diff = (real_corr - syn_corr).abs()
        max_diff = diff.max().max()
        avg_diff = diff.mean().mean()
        
        result = {
            "test": "correlation_preservation",
            "max_correlation_diff": round(float(max_diff), 4),
            "avg_correlation_diff": round(float(avg_diff), 4),
            "threshold": threshold,
            "passed": float(max_diff) < threshold,
            "worst_pairs": (
                diff.stack()
                .nlargest(5)
                .rename_axis(['col1', 'col2'])
                .reset_index()
                .rename(columns={0: 'difference'})
                .to_dict('records')
            )
        }
        
        self.results.append(result)
        return result
    
    def run_full_comparison(
        self,
        real: pd.DataFrame,
        synthetic: pd.DataFrame
    ) -> dict:
        """Run all statistical tests"""
        numeric_cols = real.select_dtypes(include='number').columns
        categorical_cols = real.select_dtypes(include=['object', 'category']).columns
        
        print("Running statistical comparison suite...")
        
        # Numeric columns - KS test
        for col in numeric_cols:
            if col in synthetic.columns:
                self.ks_test(real[col], synthetic[col], col)
        
        # Categorical columns - Chi-square
        for col in categorical_cols:
            if col in synthetic.columns and real[col].nunique() < 50:
                self.chi_square_test(real[col], synthetic[col], col)
        
        # Correlation preservation
        self.correlation_preservation_check(real, synthetic)
        
        # Summary
        passed = sum(1 for r in self.results if r.get("distributions_similar", r.get("passed", True)))
        total = len(self.results)
        
        summary = {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": round(passed / total * 100, 1) if total > 0 else 0,
            "overall_assessment": "PASS" if passed / total >= 0.8 else "FAIL",
            "test_details": self.results
        }
        
        print(f"\nStatistical Tests: {passed}/{total} passed ({summary['pass_rate']}%)")
        return summary