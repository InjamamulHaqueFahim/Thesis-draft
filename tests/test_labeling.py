"""Tests for the v4.0 labeling rules. Examples are made up, not real comments."""

from __future__ import annotations

import unittest

from optimization.labeling import ABOUT_SOMEONE_ELSE, LABEL_REVEALING, label_text, model_text, normalize, split_sentences

REST = " I always leave things until the last minute and then panic all night."


class StatementTests(unittest.TestCase):
    def assert_label(self, statement: str, expected: int | None):
        result = label_text(statement + REST)
        self.assertEqual(None if result is None else result["label"], expected, statement)

    def test_clear_adhd_statements(self):
        for text in (
            "I have ADHD.",
            "I have ADHD and I love cooking.",
            "Honestly, I've got ADHD too.",
            "I have severe ADD.",
            "I have inattentive ADHD, so this helps.",
            "i have add and i lose everything.",
        ):
            self.assert_label(text, 1)

    def test_clear_control_statements(self):
        for text in (
            "I don't have ADHD.",
            "I don\u2019t have ADHD, but my husband does.",
            "Full disclosure, I do not have ADHD.",
            "I'm not ADHD but I relate to this.",
            "I'm the non-ADHD partner.",
            "Neurotypical wife here.",
            "My wife has ADHD and I don't.",
            "I don't have it, but my son does.",
            "I dont have add, just saying.",
        ):
            self.assert_label(text, 0)

    def test_doubt_reported_speech_and_questions_are_not_labels(self):
        for text in (
            "My doctor says I don't have ADHD.",
            "Maybe I don't have ADHD after all.",
            "If I don't have ADHD then what is wrong?",
            "I don't have ADHD, well I think I do.",
            "I don't have ADHD yet, still being tested.",
            "I think I have ADHD.",
            "Do I have ADHD?",
            "People assume I have ADHD.",
            "I don't just have ADHD.",
            "My wife and I both have ADHD, she has insomnia and I don't.",
            "A person without ADHD would finish this.",
            "ADHDer with a non-ADHD wife here.",
            "I don't have ADHD, but ADD.",
            "I don't have ADHD or, at least, none that was found.",
            'She said "I have ADHD" to everyone.',
        ):
            self.assert_label(text, None)

    def test_conflicting_or_unsure_writers_are_left_out(self):
        self.assert_label("I don't have ADHD. My ADHD is a mess.", None)
        self.assert_label("I have ADHD. I am undiagnosed.", None)

    def test_add_as_a_verb_is_not_a_statement(self):
        self.assert_label("I have add to that point.", None)
        self.assert_label("I don't have add ons installed.", None)


class ModelTextTests(unittest.TestCase):
    RAW = (
        "I have ADHD. I forget my keys every day. My medication helps a lot. My husband hates it. He says so often.\n"
        "I love loud music! I got tested in May. I want to add more hobbies."
    )

    def test_label_sentences_and_other_people_are_removed_whole(self):
        text, total, removed = model_text(self.RAW)
        self.assertEqual(text, "I forget my keys every day. I love loud music! I want to add more hobbies.")
        self.assertEqual((total, removed), (8, 5))
        self.assertIsNone(LABEL_REVEALING.search(text))
        self.assertIsNone(ABOUT_SOMEONE_ELSE.search(text))

    def test_kept_sentences_are_never_edited(self):
        original = split_sentences(normalize(self.RAW))
        for sentence in split_sentences(model_text(self.RAW)[0]):
            self.assertIn(sentence, original)

    def test_quoted_text_from_others_is_dropped(self):
        self.assertIsNone(label_text("&gt; I have ADHD.\n\nInteresting point, thanks for sharing it here."))


if __name__ == "__main__":
    unittest.main()
