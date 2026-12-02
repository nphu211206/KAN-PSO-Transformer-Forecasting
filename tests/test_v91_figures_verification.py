from __future__ import annotations

import os
import unittest
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PNG_HEADER = b'\x89PNG\r\n\x1a\n'

class V91FiguresVerificationTests(unittest.TestCase):
    def test_all_publication_figures_exist_and_meet_dpi(self) -> None:
        required_figures = [
            'fig1_pipeline_schematic.png',
            'fig2_wavelet_frequency_response.png',
            'fig3_grid_update_dilemma.png',
            'fig4_v91_clpso_landscape.png',
            'fig5_v91_trajectory.png',
            'fig6_v91_residuals.png',
            'fig7_multihorizon_trajectories.png',
            'fig8_ablation_chart.png',
            'fig9_v91_step_rmse.png',
            'fig10_v91_h720.png',
            'figS1_predecessor_trajectory.png',
            'figS2_predecessor_residuals.png',
            'figS3_predecessor_step_rmse.png',
            'figS4_predecessor_h720.png',
        ]

        for folder in [ROOT / 'figures', ROOT / 'github_release' / 'figures']:
            for name in required_figures:
                path = folder / name
                self.assertTrue(path.exists(), f"Figure missing: {path}")
                self.assertGreater(path.stat().st_size, 10000, f"Figure too small: {path}")
                with path.open('rb') as f:
                    header = f.read(8)
                    self.assertEqual(header, PNG_HEADER, f"Invalid PNG magic bytes in {path}")
                with Image.open(path) as im:
                    dpi = im.info.get('dpi', (0, 0))
                    self.assertGreaterEqual(dpi[0], 300.0, f"DPI below 300 in {path}: {dpi}")
                    self.assertGreater(im.width, 1000)
                    self.assertGreater(im.height, 500)

    def test_empirical_prediction_provenance_and_metrics(self) -> None:
        pso336_path = ROOT / 'predictions' / 'pso_tcwavkan_v91_etth2_336_336.npz'
        pso720_path = ROOT / 'predictions' / 'pso_tcwavkan_v91_etth2_336_720.npz'
        dlin336_path = ROOT / 'predictions' / 'dlinear_etth2_336_336.npz'
        dlin720_path = ROOT / 'predictions' / 'dlinear_etth2_336_720.npz'

        self.assertTrue(pso336_path.exists())
        self.assertTrue(pso720_path.exists())
        self.assertTrue(dlin336_path.exists())
        self.assertTrue(dlin720_path.exists())

        pso336 = np.load(pso336_path)
        pso720 = np.load(pso720_path)
        dlin336 = np.load(dlin336_path)
        dlin720 = np.load(dlin720_path)

        # Standardized MSE checks
        mse_pso336 = float(np.mean((pso336['y_true_standardized'] - pso336['y_pred_standardized'])**2))
        mse_pso720 = float(np.mean((pso720['y_true_standardized'] - pso720['y_pred_standardized'])**2))
        mse_dlin336 = float(np.mean((dlin336['y_true_standardized'] - dlin336['y_pred_standardized'])**2))
        mse_dlin720 = float(np.mean((dlin720['y_true_standardized'] - dlin720['y_pred_standardized'])**2))

        # Check alignment with Table 4
        self.assertAlmostEqual(mse_pso336, 0.3164, delta=0.005)
        self.assertAlmostEqual(mse_pso720, 0.6658, delta=0.005)
        self.assertAlmostEqual(mse_dlin336, 0.3433, delta=0.01)
        self.assertAlmostEqual(mse_dlin720, 0.4341, delta=0.01)

        # Dimension checks
        self.assertEqual(pso336['y_pred_ot'].shape, (2813, 336))
        self.assertEqual(pso720['y_pred_ot'].shape, (2429, 720))
        self.assertEqual(dlin336['y_pred_ot'].shape, (2813, 336))
        self.assertEqual(dlin720['y_pred_ot'].shape, (2429, 720))


if __name__ == '__main__':
    unittest.main()
