import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import signal

import prepare_muscardin_data as pipeline


class DetectionTests(unittest.TestCase):
    def test_detects_a_rising_frequency_burst(self):
        sample_rate = 25_000
        duration = 10.0
        rng = np.random.default_rng(42)
        samples = rng.normal(0.0, 0.001, int(sample_rate * duration)).astype(np.float32)

        start = 4.0
        stop = 6.0
        event_time = np.arange(int((stop - start) * sample_rate)) / sample_rate
        phase = 2.0 * np.pi * (1400.0 * event_time + 0.5 * 500.0 * event_time**2)
        envelope = signal.windows.tukey(event_time.size, alpha=0.2)
        event = 0.2 * np.sin(phase) * envelope
        first = int(start * sample_rate)
        samples[first : first + event.size] += event.astype(np.float32)

        analysis = pipeline.detect_burst_candidates(
            samples,
            sample_rate,
            window_seconds=1.0,
            candidate_count=1,
            min_separation_seconds=2.0,
        )

        candidate = analysis.candidates[0]
        self.assertGreater(candidate.band_snr_db, 10.0)
        self.assertGreater(candidate.center_seconds, 4.0)
        self.assertLess(candidate.center_seconds, 6.0)
        self.assertGreater(candidate.sweep_hz_per_second, 100.0)


class AudioTransformTests(unittest.TestCase):
    def test_restore_reinterprets_the_time_factor_before_resampling(self):
        samples = np.arange(25_000, dtype=np.float32)
        restored = pipeline.restore_time_scale(samples, 25_000, 10.0, 256_000)

        self.assertEqual(restored.size, 25_600)
        self.assertAlmostEqual(restored.size / 256_000, 0.1, places=6)

    def test_bandpass_rejects_out_of_band_tone(self):
        sample_rate = 256_000
        time = np.arange(sample_rate // 4) / sample_rate
        low_tone = np.sin(2.0 * np.pi * 2_000.0 * time)
        pass_tone = np.sin(2.0 * np.pi * 20_000.0 * time)
        filtered = pipeline.bandpass_filter(
            (low_tone + pass_tone).astype(np.float32),
            sample_rate,
            10_000.0,
            60_000.0,
        )

        frequencies = np.fft.rfftfreq(filtered.size, 1.0 / sample_rate)
        spectrum = np.abs(np.fft.rfft(filtered))
        low_amplitude = spectrum[np.argmin(np.abs(frequencies - 2_000.0))]
        pass_amplitude = spectrum[np.argmin(np.abs(frequencies - 20_000.0))]
        self.assertGreater(pass_amplitude, 100.0 * low_amplitude)

    def test_crop_has_exact_length_and_pads_boundaries(self):
        samples = np.ones(100, dtype=np.float32)
        crop, start, end = pipeline.crop_around_center(samples, 100, 0.1, 1.0)

        self.assertEqual(crop.size, 100)
        self.assertAlmostEqual(start, -0.4)
        self.assertAlmostEqual(end, 0.6)
        self.assertTrue(np.all(crop[:40] == 0.0))
        self.assertTrue(np.all(crop[40:] == 1.0))

    def test_renders_a_labeled_spectrogram_png(self):
        sample_rate = 32_000
        time = np.arange(sample_rate // 2) / sample_rate
        samples = np.sin(2.0 * np.pi * 4_000.0 * time).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "spectrogram.png"
            pipeline.render_spectrogram(
                output,
                samples,
                sample_rate,
                "test-event",
                size=(640, 360),
            )
            with Image.open(output) as image:
                self.assertEqual(image.size, (640, 360))
                self.assertEqual(image.format, "PNG")


class ManifestTests(unittest.TestCase):
    def test_multiple_reviewed_events_per_file_are_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["filename", "burst_start_seconds", "burst_end_seconds", "confidence"])
                writer.writerow(["sample.wav", "10.0", "12.0", "certaine"])
                writer.writerow(["sample.wav", "30.0", "31.0", "probable"])

            annotations = pipeline.load_annotations(path)

        self.assertEqual(len(annotations["sample.wav"]), 2)
        self.assertEqual(annotations["sample.wav"][0].confidence, "certaine")

    def test_session_group_excludes_file_start_time(self):
        filename = "Car221404-2023-Pass3-Z2-20230829_220556_064.wav"
        self.assertEqual(
            pipeline.derive_session_group(filename),
            "Car221404-2023-Pass3-Z2-20230829",
        )

    def test_split_is_stable_for_an_entire_session(self):
        group = "Car221404-2023-Pass3-Z2-20230829"
        first = pipeline.deterministic_group_split(group, (0.7, 0.15, 0.15), "seed")
        second = pipeline.deterministic_group_split(group, (0.7, 0.15, 0.15), "seed")
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
