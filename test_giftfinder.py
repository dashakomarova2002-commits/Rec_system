import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from database import connect_db, init_db
from recommender import GiftRecommender


class GiftTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = init_db(Path(tmp.name) / "gifts.db")
        with connect_db(self.path) as c:
            c.execute("INSERT INTO Recipients(user_id,name,gender,age,interests) VALUES(1,'[ТЕСТ] Мой','U',25,'')")
        self.model = GiftRecommender(self.path)

    def test_seed(self):
        init_db(self.path)
        self.assertEqual(len(GiftRecommender(self.path).gifts), 70)

    def test_cold_start(self):
        rows = self.model.hybrid_recommend(1, 1, 3000)
        self.assertFalse(rows.empty)
        self.assertTrue(rows.price.le(3000).all())
        self.assertTrue(rows.final_score.between(.30, .35).all())

    def test_empty_filter(self):
        self.assertTrue(self.model.get_catalog(1, search="чай").empty)

    def test_explicit_priority(self):
        m = self.model
        m.add_favorite(1, 1, 2)
        self.assertEqual(m.get_preference_matrix().loc[1, 2], .5)
        for action, score in [('like', 1), ('dislike', -1)]:
            m.save_feedback(1, 1, 2, action)
            self.assertEqual(m.get_preference_matrix().loc[1, 2], score)
        self.assertNotIn(2, self.model.hybrid_recommend(1, 1, 10000, 100).gift_id.values)

    def test_demo_cleanup(self):
        m = self.model
        a, b, c = m.create_demo_profiles()
        self.assertAlmostEqual(m.get_similarity_matrix_full().loc[a, b], 3**.5/2, places=5)
        self.assertGreater(m.get_distance_matrix().loc[a, c], .5)
        self.assertEqual(m.remove_demo_profiles(), 3)
        self.assertFalse(m.hybrid_recommend(1, 1, 5000).empty)

    @patch("urllib.request.urlopen")
    def test_search(self, fetch):
        data = {"shopping_results": [{"price": "1 500 ₽"}, {"price": "$10"}, {"price": "нет"}]}
        fetch.return_value.__enter__.return_value.read.return_value = json.dumps(data).encode()
        found = self.model.search_online_products("пример", "fake")
        self.assertEqual([x["price"] for x in found], [1500])


if __name__ == "__main__":
    unittest.main()
