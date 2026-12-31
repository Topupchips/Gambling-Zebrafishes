"""Checks for the blackjack rules. Run: python -m unittest"""

import random
import unittest

from blackjack_game import Card, Shoe, dealer_should_hit, hand_value, is_blackjack, settle


def hand(*ranks):
    return [Card(rank, "S") for rank in ranks]


class HandTests(unittest.TestCase):
    def test_aces_count_high_only_when_they_fit(self):
        self.assertEqual(hand_value(hand("A", "6")), (17, True))
        self.assertEqual(hand_value(hand("A", "6", "K")), (17, False))
        self.assertEqual(hand_value(hand("A", "A", "9")), (21, True))

    def test_blackjack_needs_two_cards(self):
        self.assertTrue(is_blackjack(hand("A", "K")))
        self.assertFalse(is_blackjack(hand("7", "7", "7")))

    def test_dealer_stands_on_all_17s(self):
        self.assertTrue(dealer_should_hit(hand("10", "6")))
        self.assertFalse(dealer_should_hit(hand("10", "7")))
        self.assertFalse(dealer_should_hit(hand("A", "6")))


class SettleTests(unittest.TestCase):
    def test_outcomes(self):
        cases = [
            (hand("A", "K"), hand("10", "9"), ("blackjack", 30)),
            (hand("A", "K"), hand("A", "Q"), ("push", 0)),
            (hand("10", "9"), hand("A", "Q"), ("dealer_blackjack", -20)),
            (hand("10", "9", "5"), hand("10", "6", "9"), ("bust", -20)),
            (hand("10", "2"), hand("10", "6", "9"), ("dealer_bust", 20)),
            (hand("10", "9"), hand("10", "8"), ("win", 20)),
            (hand("10", "7"), hand("10", "8"), ("lose", -20)),
            (hand("10", "8"), hand("10", "8"), ("push", 0)),
        ]
        for fish, dealer, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(settle(fish, dealer, 20), expected)


class ShoeTests(unittest.TestCase):
    def test_six_decks_and_repeatable_shuffle(self):
        first, second = Shoe(rng=random.Random(7)), Shoe(rng=random.Random(7))
        self.assertEqual(len(first.cards), 312)
        self.assertEqual(first.cards, second.cards)


if __name__ == "__main__":
    unittest.main()
