"""CLI entrypoint to train the LSTM rainfall forecasting models and export dashboard artifacts."""

import argparse
from src.pipeline import run_training_pipeline


def main():
    parser = argparse.ArgumentParser(description="Latih model LSTM prediksi curah hujan DTA Toba.")
    parser.add_argument("--excel", default="DTA_Toba_Rata_Rata_Bulanan.xlsx", help="Path file Excel")
    parser.add_argument("--lookback", type=int, default=12, help="Panjang jendela historis (bulan)")
    parser.add_argument("--hidden-dim", type=int, default=32, help="Ukuran hidden layer LSTM")
    parser.add_argument("--epochs", type=int, default=250, help="Jumlah epoch pelatihan")
    parser.add_argument("--horizon", type=int, default=12, help="Horizon prediksi ke depan (bulan)")
    args = parser.parse_args()

    result = run_training_pipeline(
        excel_path=args.excel,
        lookback=args.lookback,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        forecast_horizon=args.horizon,
    )

    print("=== Pelatihan & Evaluasi Selesai ===")
    for item in result["model_comparison"]:
        val_m = item["val"]
        test_m = item["test"]
        print(
            f"{item['name']:26s} | "
            f"Val RMSE={val_m['rmse']:.3f}, R2={val_m['r2']:.3f} | "
            f"Test RMSE={test_m['rmse']:.3f}, MAE={test_m['mae']:.3f}, R2={test_m['r2']:.3f}"
        )
    print("\nPrediksi 6 bulan ke depan:")
    for f_row in result["future_forecast"][:6]:
        print(
            f"  {f_row['month']}: {f_row['pred_mm_day']:.2f} mm/hari "
            f"(95% CI: {f_row['lower_95']:.2f} - {f_row['upper_95']:.2f}) [{f_row['category']}]"
        )


if __name__ == "__main__":
    main()

