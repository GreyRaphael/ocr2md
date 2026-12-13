import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main as cli_main


class TestCLI(unittest.TestCase):
    def test_arg_parser_defaults_and_env_overrides(self):
        with patch.dict(os.environ, {}, clear=True):
            default_args = cli_main.build_arg_parser().parse_args([])
            self.assertEqual(default_args.model_name, "PaddleOCR-VL-1.8")
            self.assertFalse(default_args.rectify)
            self.assertFalse(default_args.parse_charts)

        with patch.dict(
            os.environ,
            {
                "OCR2MD_SERVER_URL": "http://127.0.0.1:9000/v1",
                "OCR2MD_MODEL_NAME": "Custom-VLM",
                "OCR2MD_API_KEY": "sk-env-test",
            },
            clear=False,
        ):
            args = cli_main.build_arg_parser().parse_args(["doc.pdf", "-o", "custom_out", "--dpi", "200", "--max-concurrency", "4"])

        self.assertEqual(args.input, "doc.pdf")
        self.assertEqual(args.server_url, "http://127.0.0.1:9000/v1")
        self.assertEqual(args.model_name, "Custom-VLM")
        self.assertEqual(args.api_key, "sk-env-test")
        self.assertEqual(args.output, "custom_out")
        self.assertEqual(args.dpi, 200)
        self.assertEqual(args.max_page_side, 2400)
        self.assertEqual(args.max_crop_side, 1600)
        self.assertEqual(args.max_concurrency, 4)

    def test_cli_exit_codes(self):
        self.assertEqual(cli_main.main(["/nonexistent/path/doc.pdf"]), 1)

        with patch("main.process_document", return_value=False) as mock_run:
            self.assertEqual(cli_main.main(["sample.png"]), 1)
            mock_run.assert_called_once()

        with patch("main.process_document", return_value=True) as mock_run:
            self.assertEqual(
                cli_main.main([
                    "sample.png",
                    "-o",
                    "out_dir",
                    "--max-page-side",
                    "1800",
                    "--max-crop-side",
                    "1200",
                    "--rectify",
                    "--parse-charts",
                ]),
                0,
            )
            cfg = mock_run.call_args.kwargs["config"]
            self.assertEqual(cfg.max_page_side, 1800)
            self.assertEqual(cfg.max_crop_side, 1200)
            self.assertTrue(cfg.rectify)
            self.assertTrue(cfg.parse_charts)
            self.assertEqual(mock_run.call_args.kwargs["output_dir"], "out_dir")


if __name__ == "__main__":
    unittest.main()
