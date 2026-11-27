import unittest
from unittest.mock import patch
from src.image_processor import process_image
from src.classifier import classify_animal
from src.classifier import _normalize_analysis, query_gemini
from src.classifier import classify_breed
import os

class TestAnimalClassification(unittest.TestCase):
    
    def test_process_image(self):
        # Create a dummy image for testing
        import cv2
        import numpy as np
        dummy_image = np.zeros((100, 200, 3), dtype=np.uint8)
        # Draw a rectangle to simulate animal
        cv2.rectangle(dummy_image, (10, 10), (190, 90), (255, 255, 255), -1)
        cv2.imwrite('data/sample.jpg', dummy_image)
        
        measurements = process_image('data/sample.jpg')
        self.assertIsInstance(measurements, dict)
        self.assertIn('body_length', measurements)
        
        # Clean up
        os.remove('data/sample.jpg')
    
    def test_classify_animal(self):
        measurements = {
            'body_length': 120,
            'height_at_withers': 90,
            'chest_width': 60,
            'rump_angle': 40
        }
        score = classify_animal(measurements)
        self.assertIsInstance(score, int)
        self.assertGreaterEqual(score, 0)

    def test_normalize_rejects_non_livestock(self):
        analysis = _normalize_analysis({
            'is_cattle_or_buffalo': False, 'subject': 'cowboy hat',
            'animal_type': 'None', 'species_confidence': 0.98,
            'breed': 'unknown', 'breed_confidence': 0.0
        })

        self.assertFalse(analysis['is_livestock'])
        self.assertEqual(analysis['label'], 'Unknown Breed')
        self.assertEqual(analysis['label_confidence'], 0.0)

    def test_normalize_selects_real_breed(self):
        analysis = _normalize_analysis({
            'is_cattle_or_buffalo': True, 'subject': 'jersey cow',
            'animal_type': 'Cattle', 'species_confidence': 0.97,
            'breed': 'jersey', 'breed_confidence': 0.82
        })

        self.assertTrue(analysis['is_livestock'])
        self.assertEqual(analysis['animal_type'], 'Cattle')
        self.assertIn('Jersey', analysis['label'])
        self.assertGreater(analysis['label_confidence'], 0.8)

    def test_normalize_downgrades_low_confidence_breed_to_species(self):
        analysis = _normalize_analysis({
            'is_cattle_or_buffalo': True, 'subject': 'black buffalo',
            'animal_type': 'Buffalo', 'species_confidence': 0.93,
            'breed': 'murrah', 'breed_confidence': 0.40
        })

        self.assertEqual(analysis['label'], 'Water Buffalo')
        self.assertAlmostEqual(analysis['label_confidence'], 0.93)

    def test_normalize_ignores_breed_from_wrong_species(self):
        analysis = _normalize_analysis({
            'is_cattle_or_buffalo': True, 'subject': 'bull',
            'animal_type': 'Cattle', 'species_confidence': 0.9,
            'breed': 'murrah', 'breed_confidence': 0.9
        })

        self.assertEqual(analysis['label'], 'Domestic Cattle')

    def test_normalize_clamps_bad_confidence_values(self):
        analysis = _normalize_analysis({
            'is_cattle_or_buffalo': True, 'subject': 'cow',
            'animal_type': 'Cattle', 'species_confidence': 'high',
            'breed': 'unknown', 'breed_confidence': 7
        })

        self.assertEqual(analysis['species_confidence'], 0.0)

    @patch('src.classifier.query_gemini')
    def test_classify_breed_rejects_non_livestock_image(self, mock_query):
        mock_query.return_value = {
            'is_cattle_or_buffalo': False, 'subject': 'sports car',
            'animal_type': 'None', 'species_confidence': 0.97,
            'breed': 'unknown', 'breed_confidence': 0.0
        }

        result = classify_breed({'body_length': 250}, 'fake.jpg')
        self.assertIn('No cattle or buffalo detected', result)
        self.assertIn('sports car', result)

    @patch('src.classifier.query_gemini')
    def test_classify_breed_returns_ai_breed(self, mock_query):
        mock_query.return_value = {
            'is_cattle_or_buffalo': True, 'subject': 'murrah buffalo',
            'animal_type': 'Buffalo', 'species_confidence': 0.99,
            'breed': 'murrah', 'breed_confidence': 0.86
        }

        result = classify_breed({'body_length': 250}, 'fake.jpg')
        self.assertIn('Murrah', result)
        self.assertIn('AI: 86.0% confident', result)

    @patch('src.classifier.query_gemini')
    def test_classify_breed_requires_species_verification(self, mock_query):
        mock_query.return_value = None

        result = classify_breed({'body_length': 250}, 'fake.jpg')
        self.assertIn('AI service unavailable', result)

    @patch('src.classifier.query_gemini')
    def test_classify_breed_offline_estimate_when_ai_unavailable(self, mock_query):
        mock_query.return_value = None
        measurements = {
            'body_length': 900,
            'height_at_withers': 500,
            'chest_width': 450,
            'rump_angle': 40,
            'aspect_ratio': 1.6,
            'compactness': 2000,
            'avg_brightness': 145
        }

        result = classify_breed(measurements, 'fake.jpg')
        self.assertIn('Estimated offline', result)


class TestGeminiClient(unittest.TestCase):

    @staticmethod
    def _response(status, payload=None):
        import json
        from unittest.mock import MagicMock
        resp = MagicMock()
        resp.status_code = status
        resp.json.return_value = payload or {}
        resp.text = json.dumps(payload or {})
        return resp

    @staticmethod
    def _ok_payload():
        import json
        answer = {
            'is_cattle_or_buffalo': True, 'subject': 'cow', 'animal_type': 'Cattle',
            'species_confidence': 0.9, 'breed': 'gir', 'breed_confidence': 0.7
        }
        return {'candidates': [{'content': {'parts': [{'text': json.dumps(answer)}]}}]}

    def setUp(self):
        import cv2
        import numpy as np
        self.image_path = 'gemini_test_image.jpg'
        cv2.imwrite(self.image_path, np.full((50, 80, 3), 128, dtype=np.uint8))

    def tearDown(self):
        if os.path.exists(self.image_path):
            os.remove(self.image_path)

    @patch.dict(os.environ, {'GEMINI_API_KEY': ''}, clear=False)
    @patch('src.classifier.requests.post')
    def test_missing_key_skips_network_call(self, mock_post):
        self.assertIsNone(query_gemini(self.image_path))
        mock_post.assert_not_called()

    @patch.dict(os.environ, {'GEMINI_API_KEY': 'test-key', 'GEMINI_MODEL': 'model-a'})
    @patch('src.classifier.requests.post')
    def test_successful_call_parses_json(self, mock_post):
        mock_post.return_value = self._response(200, self._ok_payload())

        result = query_gemini(self.image_path)

        self.assertEqual(result['breed'], 'gir')
        _, kwargs = mock_post.call_args
        self.assertEqual(kwargs['headers']['x-goog-api-key'], 'test-key')
        self.assertIn('model-a:generateContent', mock_post.call_args[0][0])

    @patch.dict(os.environ, {'GEMINI_API_KEY': 'test-key', 'GEMINI_MODEL': 'model-a,model-b'})
    @patch('src.classifier.requests.post')
    def test_rate_limit_falls_through_to_next_model(self, mock_post):
        mock_post.side_effect = [self._response(429), self._response(200, self._ok_payload())]

        result = query_gemini(self.image_path)

        self.assertEqual(result['breed'], 'gir')
        self.assertIn('model-b:generateContent', mock_post.call_args[0][0])

    @patch.dict(os.environ, {'GEMINI_API_KEY': 'bad-key', 'GEMINI_MODEL': 'model-a,model-b'})
    @patch('src.classifier.requests.post')
    def test_invalid_key_does_not_try_other_models(self, mock_post):
        mock_post.return_value = self._response(400, {'error': {'message': 'API key not valid'}})

        self.assertIsNone(query_gemini(self.image_path))
        self.assertEqual(mock_post.call_count, 1)

    @patch.dict(os.environ, {'GEMINI_API_KEY': 'test-key', 'GEMINI_MODEL': 'model-a'})
    @patch('src.classifier.requests.post')
    def test_non_json_output_returns_none(self, mock_post):
        mock_post.return_value = self._response(
            200, {'candidates': [{'content': {'parts': [{'text': 'not json'}]}}]})

        self.assertIsNone(query_gemini(self.image_path))


if __name__ == '__main__':
    unittest.main()