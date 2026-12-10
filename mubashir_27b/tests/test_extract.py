import unittest

from ultron_eval.scorers import extract as ex


class TestExtract(unittest.TestCase):
    def test_marker_variants(self):
        for text in ['FINAL ANSWER:\n{"a": 1}', 'final answer: {"a": 1}', '**FINAL ANSWER:**\n{"a": 1}',
                     '**Final Answer**: {"a": 1}', 'blah\nFINAL ANSWER:\n```json\n{"a": 1}\n```\n']:
            self.assertEqual(ex.strict_json(text), ({"a": 1}, ex.OK), text)

    def test_last_marker_wins(self):
        text = 'FINAL ANSWER: {"a": 1}\nWait, I was wrong.\nFINAL ANSWER: {"a": 2}'
        self.assertEqual(ex.strict_json(text)[0], {"a": 2})

    def test_no_marker_is_strict_failure_but_lenient_success(self):
        text = 'The answer is {"a": 1}.'
        self.assertEqual(ex.strict_json(text), (None, ex.NO_MARKER))
        self.assertEqual(ex.lenient_json(text), ({"a": 1}, ex.OK))

    def test_trailing_text_after_json_fails_strict(self):
        text = 'FINAL ANSWER: {"a": 1} I hope this helps!'
        self.assertEqual(ex.strict_json(text), (None, ex.PARSE_ERROR))
        self.assertEqual(ex.lenient_json(text), ({"a": 1}, ex.OK))

    def test_thinking_is_ignored(self):
        text = '<think>FINAL ANSWER: {"a": 0}</think>\nFINAL ANSWER: {"a": 1}'
        self.assertEqual(ex.strict_json(text)[0], {"a": 1})
        # Template-injected "<think>" means outputs often only contain the closing tag.
        self.assertEqual(ex.strict_json('reasoning...</think>FINAL ANSWER: {"a": 1}')[0], {"a": 1})

    def test_answer_only_inside_thinking_does_not_count(self):
        text = '<think>FINAL ANSWER: {"a": 1}</think>\nI cannot decide.'
        self.assertEqual(ex.strict_json(text), (None, ex.NO_MARKER))

    def test_truncated_thinking(self):
        self.assertEqual(ex.strict_json('<think>FINAL ANSWER: {"a": 1} and so on'), (None, ex.NO_ANSWER))
        self.assertEqual(ex.lenient_json('<think>FINAL ANSWER: {"a": 1}'), (None, ex.NO_ANSWER))

    def test_empty_and_none(self):
        self.assertEqual(ex.strict_json(""), (None, ex.NO_ANSWER))
        self.assertEqual(ex.strict_json(None), (None, ex.NO_ANSWER))

    def test_lenient_takes_last_top_level_object(self):
        text = 'first {"a": {"b": 1}} then {"c": 2} end'
        self.assertEqual(ex.lenient_json(text)[0], {"c": 2})


if __name__ == "__main__":
    unittest.main()
