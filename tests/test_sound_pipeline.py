import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import tempfile
import threading
import time
from uuid import uuid4

import numpy as np

from engine import web_server
from engine.spectral_model import SpectralModel, SpectralSynthesizer


MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


class SoundPipelineTests(unittest.TestCase):
    def tearDown(self):
        with web_server._preview_sessions_lock:
            web_server._preview_sessions.clear()

    def test_onda_lunga_uses_slower_learned_timing(self):
        calma = SpectralSynthesizer(
            SpectralModel.load(MODELS_DIR / "Calma.npz"), seed=1
        )
        onda_lunga = SpectralSynthesizer(
            SpectralModel.load(MODELS_DIR / "Onda Lunga.npz"), seed=1
        )

        self.assertGreater(
            onda_lunga._model_period_scale(),
            calma._model_period_scale(),
        )

    def test_mastering_targets_stable_rms_and_soft_ceiling(self):
        source = np.linspace(-2.0, 2.0, 20_000, dtype=np.float64)
        mastered = SpectralSynthesizer._master_output(source, intensity=0.25)

        self.assertAlmostEqual(SpectralSynthesizer._rms(mastered), 0.105, delta=0.01)
        self.assertLessEqual(float(np.max(np.abs(mastered))), 0.98)

    def test_preview_session_is_retry_safe_and_evolves(self):
        session_id = f"test-{uuid4().hex}"
        common = {
            "model": "Onda Lunga.npz",
            "intensity": 0.25,
            "preview_duration": 1.0,
            "session_id": session_id,
        }
        first = web_server.RenderRequest(**common, chunk_index=0)
        second = web_server.RenderRequest(**common, chunk_index=1)

        first_buffer, _ = web_server._render_package(first, preview=True)
        retry_buffer, _ = web_server._render_package(first, preview=True)
        second_buffer, _ = web_server._render_package(second, preview=True)

        self.assertEqual(first_buffer, retry_buffer)
        self.assertNotEqual(first_buffer, second_buffer)
        with wave.open(BytesIO(first_buffer), "rb") as preview_wav:
            self.assertEqual(preview_wav.getframerate(), 44_100)
            self.assertEqual(preview_wav.getnchannels(), 2)

    def test_preview_sessions_can_be_closed_explicitly(self):
        session_id = f"test-{uuid4().hex}"
        request = web_server.RenderRequest(
            model="Onda Lunga.npz",
            intensity=0.25,
            preview_duration=0.1,
            session_id=session_id,
            chunk_index=0,
        )
        web_server._render_package(request, preview=True)

        self.assertIn(session_id, web_server._preview_sessions)
        self.assertTrue(web_server._close_preview_session(session_id))
        self.assertNotIn(session_id, web_server._preview_sessions)

    def test_preview_cleanup_removes_expired_sessions(self):
        session_id = f"test-{uuid4().hex}"
        request = web_server.RenderRequest(
            model="Onda Lunga.npz",
            intensity=0.25,
            session_id=session_id,
        )
        session = web_server._get_preview_session(request)
        session.last_used = 100.0

        removed = web_server._cleanup_expired_preview_sessions(
            100.0 + web_server._PREVIEW_SESSION_TTL + 1.0
        )

        self.assertEqual(removed, 1)
        self.assertNotIn(session_id, web_server._preview_sessions)

    def test_preview_session_count_is_bounded(self):
        for index in range(web_server._MAX_PREVIEW_SESSIONS + 2):
            web_server._get_preview_session(web_server.RenderRequest(
                model="Onda Lunga.npz",
                intensity=0.25,
                session_id=f"bounded-{index}",
            ))

        self.assertEqual(
            len(web_server._preview_sessions),
            web_server._MAX_PREVIEW_SESSIONS,
        )
        self.assertNotIn("bounded-0", web_server._preview_sessions)

    def test_synthesis_state_survives_chunk_boundaries(self):
        synthesizer = SpectralSynthesizer(
            SpectralModel.load(MODELS_DIR / "Onda Lunga.npz"), seed=42
        )

        first = synthesizer.synthesize(2.0, sr=8_000, intensity=0.25)
        first_filter_tail = synthesizer._fir_states["far_left:quiet"].copy()
        second = synthesizer.synthesize(2.0, sr=8_000, intensity=0.25)

        self.assertEqual(synthesizer._stream_sample_index, 32_000)
        self.assertGreaterEqual(len(synthesizer._wave_states), 4)
        self.assertEqual(set(synthesizer._pan_states), {"far", "near"})
        self.assertEqual(set(synthesizer._rumble_states), {"far_left", "far_right"})
        self.assertFalse(
            np.array_equal(first_filter_tail, synthesizer._fir_states["far_left:quiet"])
        )

        window = 800
        before_rms = SpectralSynthesizer._rms(first[-window:])
        after_rms = SpectralSynthesizer._rms(second[:window])
        boundary_ratio = max(before_rms, after_rms) / min(before_rms, after_rms)
        self.assertLess(boundary_ratio, 1.25)

    def test_wave_and_spatial_phases_do_not_restart_per_chunk(self):
        synthesizer = SpectralSynthesizer(
            SpectralModel.load(MODELS_DIR / "Onda Lunga.npz"), seed=7
        )
        synthesizer._reset_stream_state(1_000)

        synthesizer._stream_time = 0.0
        first_envelope = synthesizer._generate_multilayer_envelope(
            4.0, 1_000, intensity=0.25, state_key="continuity-test"
        )
        first_phase = synthesizer._last_wave_phase.copy()
        first_pan = synthesizer._generate_spatial_pan(4_000, 1_000, 0.25, "far")

        synthesizer._stream_time = 4.0
        second_envelope = synthesizer._generate_multilayer_envelope(
            4.0, 1_000, intensity=0.25, state_key="continuity-test"
        )
        second_phase = synthesizer._last_wave_phase.copy()
        second_pan = synthesizer._generate_spatial_pan(4_000, 1_000, 0.25, "far")

        self.assertAlmostEqual(first_envelope[-1], second_envelope[0], delta=0.005)
        self.assertAlmostEqual(first_phase[-1], second_phase[0], delta=0.005)
        self.assertAlmostEqual(first_pan[-1], second_pan[0], delta=0.005)

    def test_browser_schedules_stateful_chunks_edge_to_edge(self):
        html = Path("engine/static/index.html").read_text(encoding="utf-8")

        self.assertNotIn("CROSSFADE_SECONDS", html)
        self.assertIn(
            "const nextStart = Math.max(audioContext.currentTime + 0.05, scheduled.endTime);",
            html,
        )
        self.assertIn("gain.gain.setValueAtTime(1, startTime);", html)

    def test_server_synthesizes_long_requests_in_bounded_blocks(self):
        class RecordingSynthesizer:
            def __init__(self):
                self.durations = []

            def synthesize(self, duration, sr, **_kwargs):
                self.durations.append(duration)
                return np.zeros((int(duration * sr), 2), dtype=np.float32)

        synthesizer = RecordingSynthesizer()
        audio, sr = web_server._render_audio(
            "unused.npz", 12.25, 0.25, synthesizer=synthesizer
        )

        self.assertEqual(sr, 44_100)
        self.assertEqual(audio.shape, (int(12.25 * sr), 2))
        self.assertEqual(synthesizer.durations, [5.0, 5.0, 2.25])

    def test_server_serializes_synthesis_blocks(self):
        active = 0
        maximum_active = 0
        counter_lock = threading.Lock()

        class ObservedSynthesizer:
            def synthesize(self, duration, sr, **_kwargs):
                nonlocal active, maximum_active
                with counter_lock:
                    active += 1
                    maximum_active = max(maximum_active, active)
                time.sleep(0.03)
                with counter_lock:
                    active -= 1
                return np.zeros((int(duration * sr), 2), dtype=np.float32)

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(
                    web_server._render_audio,
                    "unused.npz",
                    0.1,
                    0.25,
                    False,
                    ObservedSynthesizer(),
                )
                for _ in range(2)
            ]
            for future in futures:
                future.result()

        self.assertEqual(maximum_active, 1)

    def test_web_export_is_written_to_a_temporary_file(self):
        request = web_server.RenderRequest(
            model="Onda Lunga.npz",
            duration=0.1,
            intensity=0.25,
        )
        export_path, filename = web_server._render_export_to_file(request)
        try:
            self.assertEqual(
                export_path.parent.resolve(),
                Path(tempfile.gettempdir()).resolve(),
            )
            self.assertTrue(export_path.exists())
            self.assertTrue(filename.endswith(".wav"))
            with wave.open(str(export_path), "rb") as export_wav:
                self.assertEqual(export_wav.getframerate(), 44_100)
                self.assertEqual(export_wav.getnchannels(), 2)
                self.assertEqual(export_wav.getnframes(), 4_410)
        finally:
            web_server._delete_export_file(export_path)
        self.assertFalse(export_path.exists())

    def test_browser_does_not_render_audio_during_page_load(self):
        html = Path("engine/static/index.html").read_text(encoding="utf-8")

        self.assertNotIn("precachedPreview", html)
        self.assertNotIn("precaching", html)
        self.assertIn("const INITIAL_CHUNK_SECONDS = 5;", html)
        self.assertIn("reserveNextChunk(INITIAL_CHUNK_SECONDS)", html)


if __name__ == "__main__":
    unittest.main()
