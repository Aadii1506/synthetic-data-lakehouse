# synthetic/sdv_models/train_synthesizer.py

import pandas as pd
import json
from pathlib import Path
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer
from sdv.multi_table import HMASynthesizer
from sdv.metadata import SingleTableMetadata, MultiTableMetadata
from sdv.evaluation.single_table import run_diagnostic, evaluate_quality
import matplotlib.pyplot as plt


class SyntheticDataPipeline:
    """
    Complete SDV pipeline for enterprise synthetic data generation
    Supports single and multi-table synthesis
    """
    
    def __init__(self, model_dir: str = "./models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
    
    def prepare_metadata(self, df: pd.DataFrame, table_config: dict) -> SingleTableMetadata:
        """Build SDV metadata with business rules"""
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(df)
        
        # Override detected types with business knowledge
        for col, config in table_config.get("column_overrides", {}).items():
            metadata.update_column(column_name=col, **config)
        
        # Set primary key
        if pk := table_config.get("primary_key"):
            metadata.set_primary_key(pk)
        
        metadata.validate()
        return metadata
    
    def train_ctgan(
        self, 
        df: pd.DataFrame, 
        metadata: SingleTableMetadata,
        epochs: int = 200
    ) -> CTGANSynthesizer:
        """Train CTGAN - best for complex tabular distributions"""
        synthesizer = CTGANSynthesizer(
            metadata,
            enforce_min_max_values=True,
            enforce_rounding=True,
            epochs=epochs,
            batch_size=500,
            generator_dim=(256, 256),
            discriminator_dim=(256, 256),
            verbose=True
        )
        
        print(f"Training CTGAN for {epochs} epochs...")
        synthesizer.fit(df)
        return synthesizer
    
    def train_tvae(
        self,
        df: pd.DataFrame,
        metadata: SingleTableMetadata,
        epochs: int = 200
    ) -> TVAESynthesizer:
        """Train TVAE - good for speed and capturing distributions"""
        synthesizer = TVAESynthesizer(
            metadata,
            enforce_min_max_values=True,
            enforce_rounding=True,
            epochs=epochs,
            batch_size=500,
            compress_dims=(128, 128),
            decompress_dims=(128, 128),
        )
        synthesizer.fit(df)
        return synthesizer
    
    def evaluate_synthesizer(
        self,
        real_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        metadata: SingleTableMetadata,
        output_dir: str = "./reports"
    ) -> dict:
        """Comprehensive evaluation with SDV metrics"""
        Path(output_dir).mkdir(exist_ok=True)
        
        # Diagnostic (validity checks)
        print("Running diagnostic...")
        diagnostic = run_diagnostic(real_data, synthetic_data, metadata)
        
        # Quality (statistical similarity)
        print("Evaluating quality...")
        quality_report = evaluate_quality(real_data, synthetic_data, metadata)
        
        # Detailed metrics
        score = quality_report.get_score()
        column_shapes = quality_report.get_details("Column Shapes")
        
        evaluation = {
            "overall_quality_score": float(score),
            "diagnostic_results": {
                "data_validity": float(diagnostic.get_score()),
                "details": diagnostic.get_results().to_dict()
            },
            "column_quality": column_shapes.to_dict('records'),
            "summary": {
                "columns_above_80": int((column_shapes['Score'] >= 0.8).sum()),
                "columns_below_50": int((column_shapes['Score'] < 0.5).sum()),
                "avg_column_score": float(column_shapes['Score'].mean()),
            }
        }
        
        # Save report
        with open(f"{output_dir}/evaluation_report.json", 'w') as f:
            json.dump(evaluation, f, indent=2)
        
        # Visualization
        self._plot_distributions(real_data, synthetic_data, output_dir)
        
        print(f"\n{'='*50}")
        print(f"Overall Quality Score: {score:.4f}")
        print(f"{'='*50}")
        
        return evaluation
    
    def _plot_distributions(
        self,
        real: pd.DataFrame,
        synthetic: pd.DataFrame,
        output_dir: str
    ):
        """Generate comparison plots"""
        numeric_cols = real.select_dtypes(include='number').columns[:6]
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Real vs Synthetic Data Distribution Comparison', fontsize=14)
        
        for idx, col in enumerate(numeric_cols):
            ax = axes[idx // 3][idx % 3]
            ax.hist(real[col].dropna(), bins=50, alpha=0.5, label='Real', color='blue')
            ax.hist(synthetic[col].dropna(), bins=50, alpha=0.5, label='Synthetic', color='orange')
            ax.set_title(col)
            ax.legend()
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/distribution_comparison.png", dpi=150)
        plt.close()
        print(f"Distribution plots saved to {output_dir}")
    
    def run_multi_model_comparison(
        self,
        df: pd.DataFrame,
        metadata: SingleTableMetadata
    ) -> dict:
        """
        Train multiple models and compare quality
        Returns best model recommendation
        """
        results = {}
        
        models = {
            "CTGAN": self.train_ctgan(df, metadata, epochs=100),
            "TVAE": self.train_tvae(df, metadata, epochs=100),
        }
        
        for model_name, synthesizer in models.items():
            synthetic = synthesizer.sample(num_rows=len(df))
            quality = evaluate_quality(df, synthetic, metadata)
            score = quality.get_score()
            results[model_name] = {
                "score": float(score),
                "synthesizer": synthesizer
            }
            print(f"{model_name}: {score:.4f}")
        
        # Select best model
        best_model = max(results.keys(), key=lambda k: results[k]["score"])
        print(f"\nBest model: {best_model} ({results[best_model]['score']:.4f})")
        
        # Save best model
        best_synthesizer = results[best_model]["synthesizer"]
        save_path = self.model_dir / f"best_synthesizer.pkl"
        best_synthesizer.save(str(save_path))
        
        return {
            "results": {k: v["score"] for k, v in results.items()},
            "best_model": best_model,
            "best_score": results[best_model]["score"],
            "model_path": str(save_path)
        }


# Usage example
if __name__ == "__main__":
    # Load gold layer data
    df = pd.read_parquet("/tmp/gold/customers/latest.parquet")
    
    pipeline = SyntheticDataPipeline()
    
    # Define table config
    table_config = {
        "primary_key": "customer_id",
        "column_overrides": {
            "customer_id": {"sdtype": "id", "regex_format": "CUST-[0-9]{6}"},
            "email": {"sdtype": "email"},
            "registration_date": {"sdtype": "datetime", "datetime_format": "%Y-%m-%d"},
            "country": {"sdtype": "categorical"},
            "age_group": {"sdtype": "categorical"},
            "customer_segment": {"sdtype": "categorical"}
        }
    }
    
    # Build metadata
    metadata = pipeline.prepare_metadata(df, table_config)
    
    # Compare models and train best
    comparison = pipeline.run_multi_model_comparison(df, metadata)
    print(f"Model comparison: {comparison}")
    
    # Generate final synthetic dataset
    from sdv.single_table import CTGANSynthesizer
    best = CTGANSynthesizer.load(comparison["model_path"])
    synthetic_df = best.sample(num_rows=len(df) * 5)
    synthetic_df.to_parquet("/tmp/synthetic/customers/final.parquet", index=False)
    
    print(f"Generated {len(synthetic_df)} synthetic records")